"""Judge Playground API.

    uvicorn webapp.backend.api:app --port 8765          (from the repository root)

Serves the built frontend (webapp/frontend/dist) at / when it exists; in development the Vite dev
server proxies /api here instead.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import datasets as ds
from . import jobs
from .pipeline import JUDGES, availability


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Index each dataset's sampling window in the background, so the first page load is quick.
    # Only metadata ids are read.
    def warm() -> None:
        for d in ds.list_datasets():
            if d.available:
                ds.dataset_stats(d.name)

    task = asyncio.create_task(asyncio.to_thread(warm))
    yield
    task.cancel()


app = FastAPI(title="Judge Playground", lifespan=lifespan)


class JobRequest(BaseModel):
    judge: str
    dataset: str
    seed: int | None = Field(default=None, ge=1, le=2**31 - 1)
    use_cache: bool = False


@app.get("/api/judges")
def list_judges() -> list[dict]:
    out = []
    for j in JUDGES.values():
        ok, missing = availability(j)
        out.append({"key": j.key, "label": j.label, "model": j.model_hint, "note": j.note,
                    "available": ok, "missing": missing,
                    "pipelines": [{"key": p.key, "label": p.label, "variant": p.variant}
                                  for p in j.pipelines]})
    return out


@app.get("/api/datasets")
def list_datasets() -> list[dict]:
    out = []
    for d in ds.list_datasets():
        out.append({"name": d.name, "available": d.available, "note": d.note,
                    "windowed": d.windowed, "window": ds.WINDOW if d.windowed else None,
                    **(ds.dataset_stats(d.name) if d.available else {})})
    return out


@app.post("/api/jobs")
async def create_job(req: JobRequest) -> dict:
    judge = JUDGES.get(req.judge)
    if judge is None:
        raise HTTPException(404, f"unknown judge {req.judge}")
    ok, missing = availability(judge)
    if not ok:
        raise HTTPException(400, f"{judge.label} is not configured: missing {', '.join(missing)}")
    try:
        d = ds.get_dataset(req.dataset)
    except KeyError:
        raise HTTPException(404, f"unknown dataset {req.dataset}") from None
    if not d.available:
        raise HTTPException(400, f"dataset {d.name} is not available: {d.note}")
    job = jobs.create_job(req.judge, req.dataset, req.seed, req.use_cache)
    return job.summary()


def _job(job_id: str) -> jobs.Job:
    job = jobs.JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    return [j.summary() for j in sorted(jobs.JOBS.values(), key=lambda j: -j.created)]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return jobs.result(_job(job_id))


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    """Server-sent events: sampled, pipeline, progress, finished (the stream ends after it)."""
    job = _job(job_id)

    async def stream() -> AsyncIterator[str]:
        sent = 0
        while True:
            while sent < len(job.events):
                event = job.events[sent]
                sent += 1
                yield f"event: {event['kind']}\ndata: {json.dumps(event)}\n\n"
                if event["kind"] == "finished":
                    return
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}/eval/{pipeline_key}")
def download_eval(job_id: str, pipeline_key: str) -> FileResponse:
    path = jobs.eval_file(_job(job_id), pipeline_key)
    if path is None:
        raise HTTPException(404, "no leaderboard for this pipeline")
    return FileResponse(path, media_type="text/plain",
                        filename=f"{job_id}-{pipeline_key}-{path.name}")


_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="frontend")
