"""Datasets the playground can sample from, and the seeded sample itself.

Dataset paths come from the repository's datasets.yml through run_all_datasets.load_datasets, so the
app sees exactly the datasets (and the same responses/topics) as the batch runner.

Sampling window: on every dataset except kiddie, responses are drawn only from the topics on the
first WINDOW lines of the topics file, in the file's own order (the data-handling policy's window).

What is drawn: one random window topic, and that topic's responses from SAMPLE_SIZE random runs.
Every sampled run then has an answer for every topic the judge is given, so the judge's leaderboard
needs no 0.0 fillers for missing (run, topic) pairs. The topic is chosen among those answered by at
least SAMPLE_SIZE runs; when no topic is (kiddie has 4 runs), any answered topic is used with all
of its runs, and the sample is shorter.
The sampler reads only each response line's metadata ids; it never prints or logs response content.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from functools import lru_cache
from glob import glob
from pathlib import Path
from typing import Any

import yaml
from autojudge_base import Request

import run_all_datasets

REPO = Path(__file__).resolve().parents[2]
DATASETS_YML = REPO / "datasets.yml"
WINDOW = 10            # topics-file lines whose topics may be sampled (policy window)
SAMPLE_SIZE = 10
UNRESTRICTED = {"kiddie"}   # synthetic data: every topic may be sampled

# load_datasets resolves fetched releases against this module global; anchor it at the repo so the
# server works from any working directory.
run_all_datasets.LOCAL_DATA = REPO / "local-data"


@dataclass
class DatasetInfo:
    name: str
    available: bool
    responses: Path | None = None
    topics: Path | None = None
    windowed: bool = True
    note: str | None = None


@dataclass
class Topic:
    request_id: str
    line: str                      # the topics-file line, verbatim
    title: str | None = None
    background: str | None = None
    problem_statement: str | None = None


@dataclass
class PoolEntry:
    run_id: str
    topic_id: str
    file: Path
    line_no: int


@dataclass
class Sample:
    seed: int
    dataset: str
    window: list[str]                      # topic ids samples could come from, in file order
    pool_size: int                         # (run, topic) responses inside the window
    topic: str | None = None               # the one topic every sampled response answers
    topic_title: str | None = None         # its title, when the topics file gives one
    short: bool = False                    # fewer than SAMPLE_SIZE runs answered any topic
    entries: list[PoolEntry] = field(default_factory=list)


def _rooted(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO / path).resolve()


@lru_cache(maxsize=1)
def list_datasets() -> tuple[DatasetInfo, ...]:
    """Every dataset named in datasets.yml; the ones not fetched yet are listed as unavailable."""
    loaded = {d.name: d for d in run_all_datasets.load_datasets(DATASETS_YML)}
    names = [e["name"] for e in (yaml.safe_load(DATASETS_YML.read_text()) or {}).get("datasets", [])]
    out = []
    for name in names:
        d = loaded.get(name)
        if d is None:
            out.append(DatasetInfo(name, available=False,
                                   note=f"not fetched (./fetch_datasets.py --dataset {name})"))
            continue
        responses, topics = _rooted(d.responses), _rooted(d.topics)
        if not responses.is_dir() or not topics.is_file():
            out.append(DatasetInfo(name, available=False, note="responses or topics file missing"))
            continue
        out.append(DatasetInfo(name, True, responses, topics, windowed=name not in UNRESTRICTED))
    return tuple(out)


def get_dataset(name: str) -> DatasetInfo:
    for d in list_datasets():
        if d.name == name:
            return d
    raise KeyError(name)


def response_files(responses: Path) -> list[Path]:
    """The files `auto-judge run --rag-responses` reads (autojudge_base.io.load_runs_failsave)."""
    root = responses.absolute()
    globs = sorted(glob(f"{root}/*") + glob(f"{root}/*/*") + glob(f"{root}/*/*/*"))
    return [Path(g) for g in globs if Path(g).is_file()]


def window_topics(d: DatasetInfo) -> list[Topic]:
    """The topics samples may come from, in file order, each with its first topics-file line.
    Windowed datasets: the topics on the first WINDOW lines. kiddie: every topic."""
    assert d.topics is not None
    topics: dict[str, Topic] = {}
    with d.topics.open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            if d.windowed and n >= WINDOW:
                break
            if not line.strip():
                continue
            req = Request.model_validate(json.loads(line))
            if req.request_id not in topics:
                topics[req.request_id] = Topic(req.request_id, line.rstrip("\n"), req.title,
                                               req.background, req.problem_statement)
    return list(topics.values())


@lru_cache(maxsize=16)
def _pool(name: str) -> tuple[PoolEntry, ...]:
    d = get_dataset(name)
    assert d.responses is not None
    window = {t.request_id for t in window_topics(d)}
    pool = []
    for path in response_files(d.responses):
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f):
                if not line.strip():
                    continue
                meta = json.loads(line).get("metadata", {})
                topic_id = str(meta.get("topic_id"))
                if topic_id in window:
                    pool.append(PoolEntry(str(meta.get("run_id")), topic_id, path, n))
    pool.sort(key=lambda e: (e.run_id, e.topic_id, str(e.file), e.line_no))
    return tuple(pool)


def _by_topic(name: str) -> dict[str, list[PoolEntry]]:
    """Window topic -> one response per run that answered it (the first, in pool order), with the
    topics in topics-file order."""
    d = get_dataset(name)
    by_topic: dict[str, dict[str, PoolEntry]] = {t.request_id: {} for t in window_topics(d)}
    for e in _pool(name):
        by_topic[e.topic_id].setdefault(e.run_id, e)
    return {t: list(runs.values()) for t, runs in by_topic.items()}


def dataset_stats(name: str, k: int = SAMPLE_SIZE) -> dict[str, Any]:
    d = get_dataset(name)
    if not d.available:
        return {}
    pool = _pool(name)
    by_topic = _by_topic(name)
    return {"window_topics": len(window_topics(d)), "runs": len({e.run_id for e in pool}),
            "pool_size": len(pool),
            "full_topics": sum(1 for runs in by_topic.values() if len(runs) >= k)}


def draw(name: str, seed: int | None = None, k: int = SAMPLE_SIZE) -> Sample:
    """One random window topic and its responses from k random runs (see the module docstring),
    reproducible from the returned seed."""
    d = get_dataset(name)
    if not d.available:
        raise ValueError(f"dataset {name} is not available: {d.note}")
    if seed is None:
        seed = random.SystemRandom().randrange(1, 2**31)
    rng = random.Random(seed)
    by_topic = _by_topic(name)
    full = [t for t, runs in by_topic.items() if len(runs) >= k]
    answered = [t for t, runs in by_topic.items() if runs]
    window = [t.request_id for t in window_topics(d)]
    pool_size = len(_pool(name))
    if not answered:
        return Sample(seed, name, window, pool_size)
    topic = rng.choice(full or answered)
    runs = by_topic[topic]
    entries = rng.sample(runs, k) if full else list(runs)
    entries.sort(key=lambda e: e.run_id)
    title = next((t.title for t in window_topics(d) if t.request_id == topic), None)
    return Sample(seed, name, window, pool_size, topic, (title or "").strip() or None,
                  short=not full, entries=entries)


def write_inputs(sample: Sample, input_dir: Path) -> tuple[Path, Path]:
    """The sampled responses (verbatim lines) and their topics (verbatim, in topics-file order),
    laid out for `auto-judge run --rag-responses <dir> --rag-topics <file>`."""
    d = get_dataset(sample.dataset)
    responses_dir = input_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    wanted: dict[Path, set[int]] = {}
    for e in sample.entries:
        wanted.setdefault(e.file, set()).add(e.line_no)
    lines: dict[tuple[Path, int], str] = {}
    for path, numbers in wanted.items():
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f):
                if n in numbers:
                    lines[(path, n)] = line.rstrip("\n")
    responses_file = responses_dir / "sample.jsonl"
    responses_file.write_text(
        "".join(lines[(e.file, e.line_no)] + "\n" for e in sample.entries), encoding="utf-8")

    sampled_topics = {e.topic_id for e in sample.entries}
    topics_file = input_dir / "topics.jsonl"
    topics_file.write_text("".join(t.line + "\n" for t in window_topics(d)
                                   if t.request_id in sampled_topics), encoding="utf-8")
    return responses_dir, topics_file
