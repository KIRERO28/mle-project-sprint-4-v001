import gc
import math
import time
from dataclasses import dataclass

import faiss
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker, Pool
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from recsys_data import PREPARED, RECOMMENDATIONS, WORK, connection, write_parquet


TRAIN_END = "2022-12-16"
RANKER_START = "2022-12-09"
TOP_K = 30
SIMILAR_K = 20
EVALUATION_K = 10
FEATURES = ["als_score", "als_position", "log_track_plays", "last_track_similarity"]


def event_view(db):
    db.read_parquet(str(PREPARED / "events.parquet")).create_view("events")


def split_summary():
    with connection() as db:
        event_view(db)
        return db.sql(f"""
            SELECT CASE WHEN started_at < TIMESTAMP '{RANKER_START}' THEN 'als_inner_train'
                        WHEN started_at < TIMESTAMP '{TRAIN_END}' THEN 'ranker_labels'
                        ELSE 'test' END AS period,
                   count(*) AS events, count(DISTINCT user_id) AS users,
                   min(started_at) AS first_event, max(started_at) AS last_event
            FROM events GROUP BY period ORDER BY first_event
        """).df()


@dataclass
class ALSData:
    users: np.ndarray
    tracks: np.ndarray
    plays: np.ndarray
    last_track: np.ndarray
    history: csr_matrix
    user_factors: np.ndarray
    item_factors: np.ndarray


def _activity_matrix(path, users, items):
    parquet = pq.ParquetFile(path)
    nnz = parquet.metadata.num_rows
    indices = np.empty(nnz, dtype=np.int32)
    weights = np.empty(nnz, dtype=np.float32)
    counts = np.zeros(users, dtype=np.int32)
    offset = 0
    boundary = (-1, -1)
    for batch in parquet.iter_batches(batch_size=524288):
        user, item, plays = (column.to_numpy(zero_copy_only=False) for column in batch.columns)
        disorder = (user[1:] < user[:-1]) | ((user[1:] == user[:-1]) & (item[1:] <= item[:-1]))
        if (user[0], item[0]) <= boundary or disorder.any():
            raise ValueError(f"Пары в {path} должны быть отсортированы по пользователю и треку.")
        boundary = (user[-1], item[-1])
        end = offset + len(user)
        indices[offset:end] = item
        weights[offset:end] = 1 + 15 * np.log1p(plays.astype(np.float32))
        groups, group_counts = np.unique(user, return_counts=True)
        counts[groups] += group_counts
        offset = end
    indptr = np.empty(users + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    if offset != nnz or indptr[-1] != nnz:
        raise ValueError("Матрица взаимодействий не совпадает с исходными парами.")
    return csr_matrix((weights, indices, indptr), shape=(users, items))


def fit_als(cutoff, name):
    WORK.mkdir(parents=True, exist_ok=True)
    matrix_path = WORK / f"{name}_pairs.parquet"
    dimensions = WORK / f"{name}_dimensions.npz"
    factors = WORK / f"{name}_factors.npz"
    if not (matrix_path.exists() and dimensions.exists()):
        with connection() as db:
            event_view(db)
            db.execute(f"""
                CREATE TEMP VIEW training AS
                SELECT user_id, track_id, started_at, track_seq FROM events
                WHERE started_at < TIMESTAMP '{cutoff}'
            """)
            db.execute("""
                CREATE TEMP TABLE users AS
                SELECT user_id, (row_number() OVER (ORDER BY user_id) - 1)::INTEGER AS ui,
                    arg_max(track_id, struct_pack(t := started_at, s := track_seq, i := track_id))
                        AS last_track
                FROM training GROUP BY user_id
            """)
            db.execute("""
                CREATE TEMP TABLE tracks AS
                SELECT track_id, (row_number() OVER (ORDER BY track_id) - 1)::INTEGER AS vi,
                    count(*) AS plays FROM training GROUP BY track_id
            """)
            users, last_track = db.sql("SELECT user_id, last_track FROM users ORDER BY ui").fetchnumpy().values()
            tracks, plays = db.sql("SELECT track_id, plays FROM tracks ORDER BY vi").fetchnumpy().values()
            db.execute("SET preserve_insertion_order = true")
            write_parquet(db, """
                SELECT u.ui, t.vi, pairs.plays
                FROM (
                    SELECT user_id, track_id, count(*)::INTEGER AS plays
                    FROM training GROUP BY user_id, track_id
                ) AS pairs
                JOIN users u USING (user_id)
                JOIN tracks t USING (track_id)
                ORDER BY u.ui, t.vi
            """, matrix_path)
        temporary = dimensions.with_name(f"{name}_dimensions.part.npz")
        np.savez(temporary, users=users, tracks=tracks, plays=plays,
                 last_track=np.searchsorted(tracks, last_track))
        temporary.replace(dimensions)
    with np.load(dimensions) as data:
        users, tracks, plays, last_track = (data[key] for key in ("users", "tracks", "plays", "last_track"))
    history = _activity_matrix(matrix_path, len(users), len(tracks))
    print(f"{name}: {len(users):,} пользователей, {len(tracks):,} треков, {history.nnz:,} пар",
          flush=True)
    if not factors.exists():
        started = time.monotonic()
        model = AlternatingLeastSquares(
            factors=24, regularization=0.1, iterations=8, random_state=42, num_threads=2,
        )
        with threadpool_limits(limits=1, user_api="blas"):
            model.fit(history, show_progress=False)
        temporary = factors.with_name(f"{name}_factors.part.npz")
        np.savez(temporary, users=model.user_factors, items=model.item_factors)
        temporary.replace(factors)
        print(f"ALS {name}: {(time.monotonic() - started) / 60:.1f} мин", flush=True)
    with np.load(factors) as learned:
        return ALSData(users, tracks, plays, last_track, history, learned["users"], learned["items"])


def _index(vectors, normalized=False):
    faiss.omp_set_num_threads(2)
    if normalized:
        vectors = vectors.copy()
        faiss.normalize_L2(vectors)
    n, dimension = vectors.shape
    if n < 4096:
        index = faiss.IndexFlatIP(dimension)
    else:
        cells = min(1024, round(math.sqrt(n)))
        index = faiss.IndexIVFFlat(
            faiss.IndexFlatIP(dimension), dimension, cells, faiss.METRIC_INNER_PRODUCT,
        )
        rng = np.random.default_rng(42)
        training_ids = rng.choice(n, min(n, 50 * cells), replace=False)
        index.train(vectors[training_ids])
        index.nprobe = min(cells, 12)
    index.add(vectors)
    return index, vectors


def _candidates(data, index, user_indices, limit):
    width = min(len(data.tracks), max(160, limit * 4))
    scores, ids = index.search(data.user_factors[user_indices], width)
    popular = np.lexsort((data.tracks, -data.plays))[:500] if len(data.tracks) < 500 else None
    for row, ui in enumerate(user_indices):
        seen = data.history.indices[data.history.indptr[ui]:data.history.indptr[ui + 1]]
        valid = (ids[row] >= 0) & ~np.isin(ids[row], seen)
        candidates, values = ids[row, valid][:limit], scores[row, valid][:limit]
        if len(candidates) < limit and len(data.tracks) - len(seen) > len(candidates):
            if popular is None:
                most_played = np.argpartition(data.plays, -500)[-500:]
                popular = most_played[np.lexsort((data.tracks[most_played], -data.plays[most_played]))]
            remaining = popular[~np.isin(popular, seen) & ~np.isin(popular, candidates)]
            extra = remaining[:limit - len(candidates)]
            candidates = np.concatenate((candidates, extra))
            values = np.concatenate((values, data.item_factors[extra] @ data.user_factors[ui]))
        if len(candidates):
            order = np.lexsort((data.tracks[candidates], -values))
            yield ui, candidates[order], values[order]


def _features(data, ui, ids, scores):
    items = data.item_factors[ids]
    last = data.item_factors[data.last_track[ui]]
    norms = np.linalg.norm(items, axis=1) * np.linalg.norm(last)
    cosine = np.divide(items @ last, norms, out=np.zeros(len(ids), dtype=np.float32), where=norms > 0)
    return np.column_stack((scores, np.arange(1, len(ids) + 1, dtype=np.float32),
                            np.log1p(data.plays[ids]).astype(np.float32), cosine))


def fit_ranker(data):
    with connection() as db:
        event_view(db)
        selected = db.sql(f"""
            SELECT DISTINCT user_id FROM events
            WHERE started_at >= TIMESTAMP '{RANKER_START}'
              AND started_at < TIMESTAMP '{TRAIN_END}'
              AND hash(user_id) % 40 = 0
            ORDER BY user_id
        """).fetchnumpy()["user_id"]
        db.register("selected_users", pa.table({"user_id": selected}))
        labels = db.sql(f"""
            SELECT user_id, list(DISTINCT track_id) AS relevant
            FROM events SEMI JOIN selected_users USING (user_id)
            WHERE started_at >= TIMESTAMP '{RANKER_START}' AND started_at < TIMESTAMP '{TRAIN_END}'
            GROUP BY user_id ORDER BY user_id
        """).fetchall()
    targets = dict(labels)
    user_indices = np.flatnonzero(np.isin(data.users, selected))
    index, _ = _index(data.item_factors)
    chunks, groups, outcomes = [], [], []
    for batch in np.array_split(user_indices, max(1, math.ceil(len(user_indices) / 1024))):
        for ui, ids, scores in _candidates(data, index, batch, TOP_K):
            target = np.isin(data.tracks[ids], targets[data.users[ui]]).astype(np.int8)
            if target.any() and not target.all():
                chunks.append(_features(data, ui, ids, scores))
                outcomes.append(target)
                groups.append(np.full(len(ids), ui, dtype=np.int32))
    if not chunks:
        raise ValueError("Нет обучающих групп с положительными и отрицательными кандидатами.")
    model = CatBoostRanker(
        loss_function="PairLogit", iterations=100, depth=5, random_seed=42,
        thread_count=2, verbose=False, allow_writing_files=False,
    )
    train = Pool(np.concatenate(chunks), label=np.concatenate(outcomes),
                 group_id=np.concatenate(groups), feature_names=FEATURES)
    model.fit(train)
    return model, {"sampled_warm_users": len(user_indices), "training_groups": len(groups),
                   "candidates": train.num_row(), "positives": int(np.concatenate(outcomes).sum())}


def train_ranker():
    data = fit_als(RANKER_START, "inner")
    model, stats = fit_ranker(data)
    del data
    gc.collect()
    return model, stats


def write_popular(data):
    top = np.lexsort((data.tracks, -data.plays))[:500]
    path = RECOMMENDATIONS / "top_popular.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"track_id": data.tracks[top], "plays": data.plays[top],
                      "rank": np.arange(1, len(top) + 1, dtype=np.int16)})
    pq.write_table(table, path, compression="zstd")
    return table.to_pandas().head(10)


def _rec_table(keys, tracks, ranks, scores, key):
    return pa.table({
        key: np.asarray(keys, dtype=np.int32),
        "track_id": np.asarray(tracks, dtype=np.int32),
        "rank": np.asarray(ranks, dtype=np.int16),
        "score": np.asarray(scores, dtype=np.float32),
    })


def write_personal(data, ranker):
    index, _ = _index(data.item_factors)
    paths = [RECOMMENDATIONS / name for name in ("personal_als.parquet", "recommendations.parquet")]
    temporary = [path.with_suffix(".parquet.part") for path in paths]
    schema = _rec_table([], [], [], [], "user_id").schema
    with pq.ParquetWriter(temporary[0], schema, compression="zstd") as als, \
            pq.ParquetWriter(temporary[1], schema, compression="zstd") as final:
        personal_chunks, final_chunks = [], []
        for start in range(0, len(data.users), 1024):
            batch = np.arange(start, min(start + 1024, len(data.users)), dtype=np.int32)
            rows = list(_candidates(data, index, batch, TOP_K))
            if not rows:
                continue
            features = np.concatenate([_features(data, ui, ids, scores) for ui, ids, scores in rows])
            predictions = ranker.predict(features, thread_count=2)
            offset = 0
            for ui, ids, scores in rows:
                tracks = data.tracks[ids]
                ranks = np.arange(1, len(ids) + 1, dtype=np.int16)
                users = np.full(len(ids), data.users[ui], dtype=np.int32)
                predicted = predictions[offset:offset + len(ids)]
                order = np.lexsort((tracks, -predicted))
                personal_chunks.append((users, tracks, ranks, scores))
                final_chunks.append((users, tracks[order], ranks, predicted[order]))
                offset += len(ids)
            if len(personal_chunks) >= 4096 or start + 1024 >= len(data.users):
                for writer, chunks in ((als, personal_chunks), (final, final_chunks)):
                    columns = [np.concatenate(column) for column in zip(*chunks)]
                    writer.write_table(_rec_table(*columns, "user_id"))
                    chunks.clear()
            if start % 102400 == 0:
                print(f"Персональные рекомендации: {start:,} / {len(data.users):,}", flush=True)
        if personal_chunks:
            for writer, chunks in ((als, personal_chunks), (final, final_chunks)):
                columns = [np.concatenate(column) for column in zip(*chunks)]
                writer.write_table(_rec_table(*columns, "user_id"))
    for source, target in zip(temporary, paths):
        source.replace(target)
    return {path.name: pq.ParquetFile(path).metadata.num_rows for path in paths}


def write_similar(data):
    index, vectors = _index(data.item_factors, normalized=True)
    path = RECOMMENDATIONS / "similar.parquet"
    temporary = path.with_suffix(".parquet.part")
    schema = _rec_table([], [], [], [], "source_track_id").schema
    with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
        for start in range(0, len(vectors), 4096):
            stop = min(start + 4096, len(vectors))
            scores, ids = index.search(vectors[start:stop], min(len(vectors), SIMILAR_K + 1))
            keys, tracks, ranks, values = [], [], [], []
            for row, item in enumerate(range(start, stop)):
                keep = (ids[row] >= 0) & (ids[row] != item)
                neighbors, score = ids[row, keep][:SIMILAR_K], scores[row, keep][:SIMILAR_K]
                keys.extend([data.tracks[item]] * len(neighbors))
                tracks.extend(data.tracks[neighbors])
                ranks.extend(range(1, len(neighbors) + 1))
                values.extend(score)
            writer.write_table(_rec_table(keys, tracks, ranks, values, "source_track_id"))
            if start % 102400 == 0:
                print(f"Похожие треки: {start:,} / {len(vectors):,}", flush=True)
    temporary.replace(path)
    return pq.ParquetFile(path).metadata.num_rows


def evaluate():
    k = EVALUATION_K
    with connection() as db:
        event_view(db)
        db.read_parquet(str(PREPARED / "items.parquet")).create_view("items")
        db.read_parquet(str(RECOMMENDATIONS / "top_popular.parquet")).create_view("popular")
        db.execute(f"""
            CREATE TEMP TABLE test_pairs AS
            SELECT DISTINCT user_id, track_id FROM events WHERE started_at >= TIMESTAMP '{TRAIN_END}'
        """)
        db.execute(f"""
            CREATE TEMP TABLE seen_test_pairs AS
            SELECT DISTINCT t.user_id, t.track_id
            FROM events e JOIN test_pairs t USING (user_id, track_id)
            WHERE e.started_at < TIMESTAMP '{TRAIN_END}'
        """)
        db.execute("""
            CREATE TEMP TABLE relevant AS
            SELECT * FROM test_pairs ANTI JOIN seen_test_pairs USING (user_id, track_id)
        """)
        db.execute("DROP TABLE seen_test_pairs")
        db.execute("DROP TABLE test_pairs")
        db.execute("""
            CREATE TEMP TABLE subjects AS
            SELECT user_id, count(*) AS relevant_count FROM relevant GROUP BY user_id
        """)
        subject_count, target_count = db.sql(
            "SELECT count(*), sum(relevant_count) FROM subjects"
        ).fetchone()
        if not subject_count:
            raise ValueError("В тестовом периоде нет новых треков для оценки.")
        db.execute(f"""
            CREATE TEMP TABLE popularity AS
            SELECT track_id, count(*) AS plays FROM events
            WHERE started_at < TIMESTAMP '{TRAIN_END}' GROUP BY track_id
        """)
        catalog_size = db.sql("SELECT count(*) FROM items").fetchone()[0]
        denominator = catalog_size + db.sql("SELECT sum(plays) FROM popularity").fetchone()[0]
        db.execute(f"""
            CREATE TEMP VIEW novelty AS
            SELECT i.track_id, -log2((coalesce(p.plays, 0) + 1.0) / {denominator}) AS bits
            FROM items i LEFT JOIN popularity p USING (track_id)
        """)
        db.execute(f"CREATE TEMP VIEW global_top AS SELECT * FROM popular WHERE rank <= {k}")
        baseline = db.sql(f"""
            WITH hit_counts AS (
                SELECT r.user_id, count(*) AS hits FROM relevant r
                JOIN global_top USING (track_id) GROUP BY r.user_id
            )
            SELECT avg(coalesce(hits, 0) / relevant_count) AS recall,
                   avg(coalesce(hits, 0) / {k}) AS precision
            FROM subjects LEFT JOIN hit_counts USING (user_id)
        """).fetchone()
        diversity = db.sql(f"""
            SELECT count(*)::DOUBLE / {catalog_size} AS coverage, avg(bits) AS novelty
            FROM global_top JOIN novelty USING (track_id)
        """).fetchone()
        results = [("top_popular", *baseline, *diversity)]

        for model in ("personal_als", "recommendations"):
            db.read_parquet(str(RECOMMENDATIONS / f"{model}.parquet")).create_view(model)
            db.execute(f"""
                CREATE OR REPLACE TEMP TABLE personal_top AS
                SELECT p.user_id, p.track_id, p.rank
                FROM {model} p SEMI JOIN subjects USING (user_id) WHERE p.rank <= {k}
            """)
            db.execute("""
                CREATE OR REPLACE TEMP TABLE fallback_users AS
                SELECT s.user_id FROM subjects s LEFT JOIN personal_top p USING (user_id)
                GROUP BY s.user_id HAVING count(p.track_id) < ?
            """, [k])
            db.execute(f"""
                CREATE OR REPLACE TEMP TABLE evaluated AS
                WITH combined AS (
                    SELECT user_id, track_id, rank FROM personal_top
                    UNION ALL
                    SELECT f.user_id, g.track_id, {k} + g.rank
                    FROM fallback_users f CROSS JOIN global_top g
                    ANTI JOIN personal_top p ON p.user_id = f.user_id AND p.track_id = g.track_id
                )
                SELECT user_id, track_id FROM combined
                QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY rank) <= {k}
            """)
            precision_recall = db.sql(f"""
                WITH hit_counts AS (
                    SELECT e.user_id, count(*) AS hits
                    FROM evaluated e JOIN relevant USING (user_id, track_id) GROUP BY e.user_id
                )
                SELECT avg(coalesce(hits, 0) / relevant_count) AS recall,
                       avg(coalesce(hits, 0) / {k}) AS precision
                FROM subjects LEFT JOIN hit_counts USING (user_id)
            """).fetchone()
            diversity = db.sql(f"""
                SELECT count(DISTINCT e.track_id)::DOUBLE / {catalog_size} AS coverage,
                       avg(n.bits) AS novelty
                FROM evaluated e JOIN novelty n USING (track_id)
            """).fetchone()
            results.append((model, *precision_recall, *diversity))
        metrics = pd.DataFrame(results, columns=["model", "recall", "precision", "coverage", "novelty"])
        return metrics.set_index("model"), {"k": k, "users": subject_count, "relevant_pairs": target_count}
