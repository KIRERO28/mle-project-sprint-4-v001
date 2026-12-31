import argparse
import os
from pathlib import Path

import duckdb
import requests


def check_service(url: str, directory: Path) -> None:
    limit = 10
    with duckdb.connect() as db:
        personal_path = str(directory / "recommendations.parquet")
        popular_path = str(directory / "top_popular.parquet")
        similar_path = str(directory / "similar.parquet")
        known, largest = db.execute(
            "SELECT min(user_id), max(user_id) FROM read_parquet(?)", [personal_path]
        ).fetchone()
        popular = db.execute(
            "SELECT track_id FROM read_parquet(?) ORDER BY rank LIMIT ?", [popular_path, limit]
        ).fetchnumpy()["track_id"].tolist()
        personal = db.execute(
            """
            SELECT track_id FROM read_parquet(?)
            WHERE user_id = ? ORDER BY rank LIMIT ?
            """,
            [personal_path, known, limit],
        ).fetchnumpy()["track_id"].tolist()
        seed = db.execute(
            """
            SELECT source_track_id FROM read_parquet(?)
            WHERE source_track_id IN (SELECT UNNEST(?)) AND rank = 1
            LIMIT 1
            """,
            [similar_path, personal],
        ).fetchone()[0]
        neighbors = {
            row[0] for row in db.execute(
                "SELECT track_id FROM read_parquet(?) WHERE source_track_id = ?",
                [similar_path, seed],
            ).fetchall()
        }

    def get(user_id: int) -> list[dict]:
        response = requests.get(
            f"{url}/recommendations", params={"user_id": user_id, "limit": limit}, timeout=30
        )
        response.raise_for_status()
        result = response.json()
        assert result["user_id"] == user_id
        recommendations = result["recommendations"]
        tracks = [row["track_id"] for row in recommendations]
        assert len(tracks) == len(set(tracks)) == limit
        return recommendations

    fallback = get(largest + 1)
    assert [row["track_id"] for row in fallback] == popular
    assert {row["source"] for row in fallback} == {"popular"}
    print("OK: без персональных рекомендаций выдан топ популярных.")

    offline = get(known)
    assert [row["track_id"] for row in offline] == personal
    assert {row["source"] for row in offline} == {"personal"}
    print("OK: без онлайн-истории сохранён порядок персонального ранжирования.")

    response = requests.post(
        f"{url}/events", json={"user_id": known, "track_id": seed}, timeout=30
    )
    response.raise_for_status()
    assert response.status_code == 201
    blended = get(known)
    assert {"online", "personal"} <= {row["source"] for row in blended}
    assert seed not in {row["track_id"] for row in blended}
    assert all(row["track_id"] in neighbors for row in blended if row["source"] == "online")
    assert all(row["track_id"] in personal for row in blended if row["source"] == "personal")
    print("OK: онлайн-история меняет выдачу, персональные и похожие треки смешаны.")
    print("Все три сценария пройдены.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверка запущенного сервиса по HTTP.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path(os.environ.get("RECSYS_RECOMMENDATIONS_DIR", "artifacts/recommendations")),
    )
    args = parser.parse_args()
    check_service(args.url.rstrip("/"), args.directory)
