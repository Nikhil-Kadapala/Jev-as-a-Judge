"""Opt-in per-response trace of a judge's model calls.

Enabled by the `trace_dir` judge setting (off by default). When on, the judge writes one JSON line
per scored response to `<trace_dir>/<name>.trace.jsonl`: the request it sent, the model's full
response, the parsed values it cached, and any failure. Tracing never changes what is sent, scored
or cached; it only records it.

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
