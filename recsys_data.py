import os
from pathlib import Path

import duckdb


DATA = Path("data")
ARTIFACTS = Path("artifacts")
PREPARED = ARTIFACTS / "data"
RECOMMENDATIONS = ARTIFACTS / "recommendations"
WORK = ARTIFACTS / "work"


def connection():
    WORK.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(config={
        "memory_limit": "2200MB",
        "temp_directory": str(WORK / "duckdb"),
        "threads": 2,
        "preserve_insertion_order": False,
    })


def write_parquet(db, query, path, parameters=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.part")
    db.sql(query, params=list(parameters)).write_parquet(
        str(temporary), compression="zstd", row_group_size=122880,
    )
    temporary.replace(path)


def raw_views(db):
    for view, filename in (
        ("tracks", "tracks.parquet"),
        ("catalog", "catalog_names.parquet"),
        ("interactions", "interactions.parquet"),
    ):
        db.read_parquet(str(DATA / filename)).create_view(view)


def audit_data(db):
    schema = db.sql("""
        SELECT 'tracks' AS dataset, column_name, column_type FROM (DESCRIBE tracks)
        UNION ALL SELECT 'catalog', column_name, column_type FROM (DESCRIBE catalog)
        UNION ALL SELECT 'interactions', column_name, column_type FROM (DESCRIBE interactions)
    """).df()
    catalog_types = db.sql("""
        SELECT type, count(*) AS entries, count(DISTINCT id) AS unique_ids
        FROM catalog GROUP BY type ORDER BY type
    """).df()
    invalid = db.sql("""
        SELECT count(*) AS tracks,
            count(*) FILTER (WHERE track_id IS NULL) AS null_ids,
            count(track_id) - count(DISTINCT track_id) AS repeated_ids,
            count(*) FILTER (WHERE track_id NOT BETWEEN 0 AND 2147483647) AS out_of_range
        FROM tracks
    """).df()
    event_summary = db.sql("""
        SELECT count(*) AS events, min(started_at) AS first_event, max(started_at) AS last_event,
            count(*) FILTER (WHERE user_id IS NULL OR track_id IS NULL
                 OR started_at IS NULL OR user_id < 0 OR track_id < 0) AS invalid
        FROM interactions
    """).df()
    if invalid.iloc[0][["null_ids", "repeated_ids", "out_of_range"]].sum():
        raise ValueError(f"Недопустимые идентификаторы треков: {invalid.to_dict('records')}")
    return schema, catalog_types, invalid, event_summary


def prepare_items(db):
    db.execute("""
        CREATE TEMP TABLE catalog_index AS
        SELECT regexp_replace(lower(type), 's$', '') AS kind, id, min(name) AS name
        FROM catalog WHERE id IS NOT NULL AND name IS NOT NULL GROUP BY ALL
    """)
    diagnostics = []
    for field in ("albums", "artists", "genres"):
        kind = field[:-1]
        db.execute(f"""
            CREATE TEMP TABLE clean_{field} AS
            SELECT t.track_id,
                   coalesce(list(DISTINCT m.id ORDER BY m.id) FILTER (WHERE m.id IS NOT NULL),
                            []::BIGINT[]) AS ids,
                   count(*) FILTER (WHERE ref.id IS NOT NULL AND m.id IS NULL) AS unknown,
                   count(*) FILTER (WHERE ref.id IS NOT NULL) AS supplied
            FROM tracks t LEFT JOIN LATERAL UNNEST(t.{field}) ref(id) ON true
            LEFT JOIN catalog_index m ON m.kind = '{kind}' AND m.id = ref.id
            GROUP BY t.track_id
        """)
        diagnostics.append(f"""
            SELECT '{field}' AS field, count(*) FILTER (WHERE supplied = 0) AS tracks_without_ids,
                   count(*) FILTER (WHERE unknown > 0) AS tracks_with_unknown_ids,
                   sum(unknown)::BIGINT AS unknown_ids,
                   count(*) FILTER (WHERE len(ids) = 0) AS tracks_without_known_ids
            FROM clean_{field}
        """)
    write_parquet(db, """
        SELECT t.track_id::INTEGER AS track_id, coalesce(n.name, 'Трек ' || t.track_id) AS name,
               a.ids AS albums, b.ids AS artists, g.ids AS genres
        FROM tracks t
        JOIN clean_albums a USING (track_id)
        JOIN clean_artists b USING (track_id)
        JOIN clean_genres g USING (track_id)
        LEFT JOIN catalog_index n ON n.kind = 'track' AND n.id = t.track_id
        ORDER BY track_id
    """, PREPARED / "items.parquet")
    return db.sql(" UNION ALL ".join(diagnostics)).df()


def prepare_events(db):
    db.read_parquet(str(PREPARED / "items.parquet")).create_view("items")
    write_parquet(db, """
        SELECT e.user_id, e.track_id, e.track_seq, e.started_at
        FROM interactions e SEMI JOIN items t USING (track_id)
        WHERE e.user_id >= 0 AND e.started_at IS NOT NULL
    """, PREPARED / "events.parquet")
    db.read_parquet(str(PREPARED / "events.parquet")).create_view("events")
    return db.sql("""
        SELECT count(*) AS events, min(started_at) AS first_event, max(started_at) AS last_event
        FROM events
    """).df()


def explore(db):
    db.execute("""
        CREATE TEMP TABLE plays_by_track AS
        SELECT track_id, count(*) AS plays FROM events GROUP BY track_id
    """)
    distribution = db.sql("""
        WITH n AS (
            SELECT user_id, count(*) AS plays, count(DISTINCT track_id) AS different_tracks
            FROM events GROUP BY user_id
        ),
        bucketed AS (
            SELECT 2 ^ floor(log2(different_tracks)) AS lower_bound, plays, different_tracks FROM n
        )
        SELECT lower_bound::BIGINT AS min_distinct_tracks,
               (2 * lower_bound - 1)::BIGINT AS max_distinct_tracks,
               count(*) AS users, sum(plays)::BIGINT AS plays
        FROM bucketed GROUP BY lower_bound ORDER BY lower_bound
    """).df()
    tracks = db.sql("""
        SELECT p.track_id, i.name, p.plays FROM plays_by_track p JOIN items i USING (track_id)
        ORDER BY p.plays DESC, p.track_id LIMIT 10
    """).df()
    genres = db.sql("""
        SELECT ref.genre_id, c.name, sum(p.plays)::BIGINT AS plays
        FROM items i JOIN plays_by_track p USING (track_id)
        CROSS JOIN LATERAL UNNEST(i.genres) ref(genre_id)
        JOIN catalog_index c ON c.kind = 'genre' AND c.id = ref.genre_id
        GROUP BY ref.genre_id, c.name ORDER BY plays DESC, ref.genre_id LIMIT 10
    """).df()
    unplayed = db.sql("""
        SELECT count(*) AS unplayed_count FROM items ANTI JOIN plays_by_track USING (track_id)
    """).df()
    unplayed_examples = db.sql("""
        SELECT i.track_id, i.name FROM items i ANTI JOIN plays_by_track USING (track_id)
        ORDER BY i.track_id LIMIT 10
    """).df()
    return distribution, tracks, genres, unplayed, unplayed_examples


def s3_target():
    import boto3

    bucket = os.environ.get("RECSYS_S3_BUCKET") or os.environ.get("S3_BUCKET")
    if not bucket:
        raise RuntimeError("Укажите имя персонального бакета в RECSYS_S3_BUCKET.")
    endpoint = os.environ.get("RECSYS_S3_ENDPOINT") or os.environ.get("MLFLOW_S3_ENDPOINT_URL")
    client = boto3.client("s3", endpoint_url=endpoint or "https://storage.yandexcloud.net")
    return client, bucket


def publish(paths):
    from boto3.s3.transfer import TransferConfig

    client, bucket = s3_target()
    records = []
    for path in paths:
        key = f"recsys/{path.parent.name}/{path.name}"
        client.upload_file(str(path), bucket, key, Config=TransferConfig(max_concurrency=3))
        size = client.head_object(Bucket=bucket, Key=key)["ContentLength"]
        if size != path.stat().st_size:
            raise IOError(f"Размер объекта {key} отличается от локального файла")
        records.append({"object": key, "bytes": size})
    return records


def download_recommendations():
    client, bucket = s3_target()
    RECOMMENDATIONS.mkdir(parents=True, exist_ok=True)
    for filename in ("top_popular.parquet", "similar.parquet", "recommendations.parquet"):
        key = f"recsys/recommendations/{filename}"
        destination = RECOMMENDATIONS / filename
        temporary = destination.with_suffix(".parquet.part")
        client.download_file(bucket, key, str(temporary))
        temporary.replace(destination)
        print(destination)
