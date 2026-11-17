"""A playground job: draw the sample, run the judge's pipelines, collect what they wrote.

Job folder (webapp/.runs/<id>/, gitignored):
    input/responses/sample.jsonl   the 10 sampled responses, verbatim
    input/topics.jsonl             their topics, verbatim, in topics-file order
    <pipeline>/                    the --out-dir of `auto-judge run` (eval.txt, config.yml, ...)
    <pipeline>/trace/              the judge's opt-in trace (request + raw answer per response)
    <pipeline>/run.log             the run's stderr
    job.json                       job metadata

The leaderboard returned is the judge's own *.eval.txt, row for row; nothing is re-aggregated here.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from autojudge_base import Report, load_report

from . import datasets as ds
from .pipeline import JUDGES, JudgeDef, Pipeline, judge_env, run_pipeline

RUNS_DIR = ds.REPO / "webapp" / ".runs"


def cache_dir() -> Path:
    """The prompt cache shared by every job (CACHE_DIR for the judges)."""
    return RUNS_DIR / "_cache"


def _raw_path(trace_name: str, key: str) -> Path:
    """The raw model answer kept beside a cached answer. The judges' cache holds only parsed
    values, so the playground keeps the raw answer itself, keyed by the same cache key."""
    return cache_dir() / "raw" / trace_name / f"{key}.json"


@dataclass
class PipelineState:
    key: str
    label: str
    variant: str
    status: str = "pending"          # pending | running | done | error
    done: int = 0
    total: int = 0
    error: str | None = None
    started: float | None = None
    finished: float | None = None


@dataclass
class Job:
    id: str
    judge: str
    dataset: str
    seed: int
    use_cache: bool
    created: float
    status: str = "sampling"         # sampling | running | done | error
    error: str | None = None
    window: list[str] = field(default_factory=list)
    pool_size: int = 0
    sampled: list[dict[str, str]] = field(default_factory=list)
    pipelines: list[PipelineState] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list, repr=False)
    changed: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def dir(self) -> Path:
        return RUNS_DIR / self.id

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id, "judge": self.judge, "dataset": self.dataset, "seed": self.seed,
            "use_cache": self.use_cache, "created": self.created, "status": self.status,
            "error": self.error, "window": self.window, "pool_size": self.pool_size,
            "sampled": self.sampled, "pipelines": [asdict(p) for p in self.pipelines],
        }

    def emit(self, kind: str, **data: Any) -> None:
        self.events.append({"seq": len(self.events), "kind": kind, "time": time.time(), **data})
        self.changed.set()


JOBS: dict[str, Job] = {}
_RUNNING = asyncio.Semaphore(2)     # at most two jobs call the model endpoints at once


def create_job(judge_key: str, dataset: str, seed: int | None, use_cache: bool) -> Job:
    judge = JUDGES[judge_key]
    ds.get_dataset(dataset)           # KeyError for an unknown dataset
    job_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    seed = seed if seed is not None else secrets.randbelow(99_999) + 1   # short enough to note down
    job = Job(job_id, judge_key, dataset, seed, use_cache, time.time(),
              pipelines=[PipelineState(p.key, p.label, p.variant) for p in judge.pipelines])
    JOBS[job_id] = job
    asyncio.get_running_loop().create_task(_run(job, judge))
    return job


async def _run(job: Job, judge: JudgeDef) -> None:
    try:
        sample = await asyncio.to_thread(ds.draw, job.dataset, job.seed)
        job.window, job.pool_size = sample.window, sample.pool_size
        job.sampled = [{"run_id": e.run_id, "topic_id": e.topic_id} for e in sample.entries]
        if not sample.entries:
            raise RuntimeError("no responses in the sampling window")
        responses_dir, topics_file = await asyncio.to_thread(
            ds.write_inputs, sample, job.dir / "input")
        job.status = "running"
        job.emit("sampled", sampled=job.sampled, window=job.window, pool_size=job.pool_size)
        _save(job)

        async with _RUNNING:
            env = await judge_env(judge, cache_dir() if job.use_cache else None)
            await asyncio.gather(*(
                _run_one(job, judge, p, state, responses_dir, topics_file, env)
                for p, state in zip(judge.pipelines, job.pipelines)))
        failed = [p for p in job.pipelines if p.status == "error"]
        job.status = "error" if len(failed) == len(job.pipelines) else "done"
        if failed:
            job.error = "; ".join(f"{p.key}: {p.error}" for p in failed)
    except Exception as exc:          # surfaced to the UI; type only outside kiddie
        job.status = "error"
        job.error = str(exc) if job.dataset in ds.UNRESTRICTED or isinstance(exc, RuntimeError) \
            else type(exc).__name__
    job.emit("finished", status=job.status, error=job.error)
    _save(job)


async def _run_one(job: Job, judge: JudgeDef, pipeline: Pipeline, state: PipelineState,
                   responses_dir: Path, topics_file: Path, env: dict[str, str]) -> None:
    state.status, state.started, state.total = "running", time.time(), len(job.sampled)
    job.emit("pipeline", key=state.key, status=state.status, done=0, total=state.total)

    async def progress(done: int, total: int) -> None:
        state.done, state.total = done, total
        job.emit("progress", key=state.key, done=done, total=total)

    try:
        await run_pipeline(judge, pipeline, responses_dir, topics_file, job.dir / pipeline.key,
                           env, progress, verbose_errors=job.dataset in ds.UNRESTRICTED)
        state.status = "done"
        state.done = state.total
        if job.use_cache:
            await asyncio.to_thread(_keep_raw, job, judge.trace_name, pipeline.key)
    except RuntimeError as exc:
        state.status, state.error = "error", str(exc)
    state.finished = time.time()
    job.emit("pipeline", key=state.key, status=state.status, done=state.done, total=state.total,
             error=state.error)


def _keep_raw(job: Job, trace_name: str, pipeline_key: str) -> None:
    """Store each fresh raw answer under its cache key, so a later cache hit can still show it."""
    for record in _read_trace(job, pipeline_key):
        if record.get("raw") is not None and record.get("cache_key"):
            path = _raw_path(trace_name, record["cache_key"])
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record["raw"]), encoding="utf-8")


def _save(job: Job) -> None:
    job.dir.mkdir(parents=True, exist_ok=True)
    (job.dir / "job.json").write_text(json.dumps(job.summary(), indent=2), encoding="utf-8")


# ---- results ----------------------------------------------------------------------------------


def eval_file(job: Job, pipeline_key: str) -> Path | None:
    files = sorted((job.dir / pipeline_key).glob("*.eval.txt"))
    return files[0] if files else None


def _leaderboard(path: Path) -> dict[str, Any]:
    """The judge's *.eval.txt (ir_measures: run topic measure value) and its measures.yml."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 4:
            rows.append({"run_id": parts[0], "topic_id": parts[1], "measure": parts[2],
                         "value": float(parts[3])})
    measures = []
    spec = path.with_suffix(".measures.yml")
    if spec.is_file():
        measures = (yaml.safe_load(spec.read_text(encoding="utf-8")) or {}).get("measures", [])
    return {"file": path.name, "rows": rows, "measures": measures}


def _trace(job: Job, pipeline_key: str) -> list[dict[str, Any]]:
    """The judge's trace, with the kept raw answer filled in for answers served from the cache."""
    records = _read_trace(job, pipeline_key)
    trace_name = JUDGES[job.judge].trace_name
    for record in records:
        if record.get("raw") is None and record.get("cache_hit") and record.get("cache_key"):
            path = _raw_path(trace_name, record["cache_key"])
            if path.is_file():
                record["raw"] = json.loads(path.read_text(encoding="utf-8"))
                record["raw_from_cache"] = True
    return records


def _read_trace(job: Job, pipeline_key: str) -> list[dict[str, Any]]:
    files = sorted((job.dir / pipeline_key / "trace").glob("*.trace.jsonl"))
    if not files:
        return []
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _sentences(report: Report) -> list[dict[str, Any]]:
    out = []
    for s in report.responses or []:
        citations = getattr(s, "citations", None) or []
        out.append({"text": getattr(s, "text", "") or "",
                    "citations": [c if isinstance(c, (str, int)) else str(c) for c in citations]})
    return out


def result(job: Job) -> dict[str, Any]:
    """Everything the UI shows for a finished (or running) job."""
    data = job.summary()
    data["judge_info"] = {"label": JUDGES[job.judge].label, "note": JUDGES[job.judge].note}
    sample_file = job.dir / "input" / "responses" / "sample.jsonl"
    topics_file = job.dir / "input" / "topics.jsonl"
    topics: dict[str, dict[str, Any]] = {}
    if topics_file.is_file():
        for line in topics_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                tid = str(t.get("request_id") or t.get("topic_id"))
                topics[tid] = {"title": t.get("title"), "background": t.get("background"),
                               "problem_statement": t.get("problem_statement")}
    samples = []
    if sample_file.is_file():
        for report in load_report(sample_file):
            run_id, topic_id = report.metadata.run_id, report.metadata.topic_id
            samples.append({"run_id": run_id, "topic_id": topic_id,
                            "topic": topics.get(topic_id, {}), "sentences": _sentences(report)})
    data["samples"] = samples

    pipelines = {}
    for p in job.pipelines:
        path = eval_file(job, p.key)
        pipelines[p.key] = {
            "leaderboard": _leaderboard(path) if path else None,
            "trace": _trace(job, p.key),
        }
    data["results"] = pipelines
    return data
