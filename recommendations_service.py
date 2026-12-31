import os
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from itertools import chain
from pathlib import Path
from threading import Lock

import duckdb
from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, Field


MAX_HISTORY = 50
ONLINE_SEEDS = 3


class Event(BaseModel):
    user_id: int = Field(ge=0)
    track_id: int = Field(ge=0)


class Recommendation(BaseModel):
    track_id: int
    source: str


class RecommendationResult(BaseModel):
    user_id: int
    recommendations: list[Recommendation]


class RecommendationStore:
    def __init__(self, directory: Path):
        self.personal = directory / "recommendations.parquet"
        self.similar = directory / "similar.parquet"
        self.popular = directory / "top_popular.parquet"
        for path in (self.personal, self.similar, self.popular):
            if not path.is_file():
                raise FileNotFoundError(f"Файл рекомендаций не найден: {path}")
        self.db = duckdb.connect(config={"threads": 1})
        self.popular_tracks = tuple(
            row[0]
            for row in self.db.execute(
                "SELECT track_id FROM read_parquet(?) ORDER BY rank",
                [str(self.popular)],
            ).fetchall()
        )
        self.history = defaultdict(lambda: deque(maxlen=MAX_HISTORY))
        self.history_lock = Lock()

    def record(self, event: Event) -> None:
        with self.history_lock:
            self.history[event.user_id].append(event.track_id)

    def recommend(self, user_id: int, limit: int) -> list[Recommendation]:
        with self.history_lock:
            history = tuple(self.history.get(user_id, ()))
        seeds = list(dict.fromkeys(reversed(history)))[:ONLINE_SEEDS]
        with self.db.cursor() as cursor:
            personal = cursor.execute(
                """
                SELECT track_id FROM read_parquet(?)
                WHERE user_id = ? ORDER BY rank
                """,
                [str(self.personal), user_id],
            ).fetchall()
            online_scores: dict[int, float] = defaultdict(float)
            if seeds:
                weights = {track_id: 1 / (1 + index) for index, track_id in enumerate(seeds)}
                for seed, track_id, rank in cursor.execute(
                    """
                    SELECT source_track_id, track_id, rank FROM read_parquet(?)
                    WHERE source_track_id IN (SELECT UNNEST(?))
                    """,
                    [str(self.similar), seeds],
                ).fetchall():
                    online_scores[track_id] += weights[seed] / (10 + rank)

        online = iter(
            sorted(online_scores, key=lambda track_id: (-online_scores[track_id], track_id))
        )
        offline = iter(chain(
            ((track_id, "personal") for (track_id,) in personal),
            ((track_id, "popular") for track_id in self.popular_tracks),
        ))
        seen = set(history)
        result = []
        while len(result) < limit:
            prefer_online = len(result) % 3 == 0
            online_items = ((track_id, "online") for track_id in online)
            choices = chain(online_items, offline) if prefer_online else chain(offline, online_items)
            for track_id, source in choices:
                if track_id not in seen:
                    seen.add(track_id)
                    result.append(Recommendation(track_id=track_id, source=source))
                    break
            else:
                break
        return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    directory = Path(os.environ.get("RECSYS_RECOMMENDATIONS_DIR", "artifacts/recommendations"))
    app.state.store = RecommendationStore(directory)
    try:
        yield
    finally:
        app.state.store.db.close()


app = FastAPI(title="Сервис рекомендаций музыки", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/events", status_code=201)
def post_event(event: Event, request: Request) -> dict[str, str]:
    request.app.state.store.record(event)
    return {"status": "recorded"}


@app.get("/recommendations", response_model=RecommendationResult)
def get_recommendations(
    request: Request,
    user_id: int = Query(ge=0),
    limit: int = Query(default=10, ge=1, le=50),
) -> RecommendationResult:
    return RecommendationResult(
        user_id=user_id,
        recommendations=request.app.state.store.recommend(user_id, limit),
    )
