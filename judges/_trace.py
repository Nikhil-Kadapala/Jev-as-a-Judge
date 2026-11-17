"""Opt-in per-response trace of a judge's model calls, and the raw answers kept in the cache.

Enabled by the `trace_dir` judge setting (off by default). When on, the judge writes one JSON line
per scored response to `<trace_dir>/<name>.trace.jsonl`: the request it sent, the model's full
response, the parsed values it cached, and any failure. Tracing never changes what is sent, scored
or cached; it only records it.

Raw answers are also kept in the prompt cache, whether or not tracing is on: beside each cached
answer `<key>.json` (the parsed values the judge scores) the judge writes `<key>.raw.json` (the
model's full response). Cache keys and the parsed file are unchanged, so existing caches still
replay; a cache hit then traces its raw answer when the sidecar exists.

A trace holds the response text and the model's answers, so it is restricted evaluation data
wherever the responses are. Turn it on only for data you are allowed to inspect.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def dump(obj: Any) -> Any:
    """A JSON-ready copy of an SDK object (pydantic models dump themselves; the rest pass through)."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def raw_path(cache_path: Path) -> Path:
    """`<key>.raw.json` beside the cached `<key>.json`."""
    return cache_path.with_suffix(".raw.json")


def write_raw(cache_path: Optional[Path], raw: Any) -> None:
    if cache_path is not None and raw is not None:
        path = raw_path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")


def read_raw(cache_path: Optional[Path]) -> Any:
    """The kept raw answer for a cached one, or None (no cache, or cached before raw was kept)."""
    if cache_path is None:
        return None
    path = raw_path(cache_path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


class Trace:
    """Collects one record per job while the model calls run, then writes them in job order."""

    def __init__(self) -> None:
        self.raw: Dict[int, Any] = {}          # job index -> full model response
        self.cache_hit: Dict[int, bool] = {}   # job index -> answered from the prompt cache
        self.failure: Dict[int, str] = {}      # job index -> failure kind (never the message)

    def write(self, trace_dir: str, name: str, records: List[Dict[str, Any]]) -> Path:
        path = Path(trace_dir) / f"{name}.trace.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return path


def record(run_id: str, topic_id: str, *, cache_key: Optional[str] = None,
           cache_hit: Optional[bool] = None, request: Any = None, raw: Any = None,
           parsed: Any = None, failure: Optional[str] = None,
           note: Optional[str] = None) -> Dict[str, Any]:
    return {"run_id": run_id, "topic_id": topic_id, "cache_key": cache_key,
            "cache_hit": cache_hit, "request": request, "raw": raw, "parsed": parsed,
            "failure": failure, "note": note}
