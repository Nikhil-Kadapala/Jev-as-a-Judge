#!/usr/bin/env python3
"""
JevJudge: leaderboard-only judge that scores each response with TypeSafe's Jev.

Scores how relevant and useful a response is to its request (see rubric.py). Jev is called
through the TypeSafe SDK. Credentials come from TypeSafe's own variables, so the key is never
hardcoded: TYPESAFE_API_KEY is preferred, with the injected OPENAI_API_KEY only as a fallback, and the
endpoint is never taken from OPENAI_BASE_URL (that points at an OpenAI-style service, not Jev). The SDK
resolves the endpoint itself: TYPESAFE_BASE_URL if set, else https://api.typesafe.ai.
"""

import asyncio
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from autojudge_base import (
    Leaderboard,
    LeaderboardBuilder,
    LeaderboardSpec,
    LlmConfigProtocol,
    MeasureSpec,
    NuggetBanks,
    NuggetBanksProtocol,
    Qrels,
    Report,
    Request,
)
from tqdm import tqdm
from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy
from typesafe_sdk.constants import API_KEY_ENV, DEFAULT_MODEL, DEFAULT_MODEL_ENV

from .._trace import Trace, read_raw, write_raw
from .._trace import dump as _trace_dump
from .._trace import record as trace_record
from .rubric import (
    Nugget,
    build_nugget_questions,
    build_questions,
    build_state,
    combine,
    empty_measures,
    request_needs,
)

JEV_SPEC = LeaderboardSpec(measures=(
    MeasureSpec("JEV_RELEVANCE", description="How directly the response answers what the request "
                "asks for, from Jev's 4-level relevance score scaled to 0.0-1.0 (higher is better)"),
    MeasureSpec("JEV_USEFULNESS", description="How much specific, substantive information the "
                "response gives, from Jev's 4-level usefulness score scaled to 0.0-1.0 (higher is better)"),
    MeasureSpec("JEV_COVERAGE", description="Mean Jev probability that the response addresses each "
                "coverage item, 0.0-1.0 (higher is better). An item is a sentence of the request, "
                "or a nugget from the supplied nugget bank when the setting coverage_from is nuggets"),
    MeasureSpec("JEV_OVERALL", description="Weighted mean of relevance, usefulness and coverage "
                "(weights are the judge settings w_relevance, w_usefulness, w_coverage), 0.0-1.0; "
                "empty responses score 0.0 (higher is better)"),
))

# A job is (cache key, state, questions); its result is the raw answers rubric.combine consumes.
_Job = Tuple[str, Dict[str, Any], Dict[str, Any]]


class JevJudge:
    """
    Implements LeaderboardJudgeProtocol. Configure in workflow.yml:
        judge_class: "judges.jev_judge.jev_judge:JevJudge"
    """

    # Tells the runner how to load --nugget-banks (used when coverage_from is "nuggets")
    nugget_banks_type = NuggetBanks

    def judge(
        self,
        rag_responses: Iterable[Report],
        rag_topics: Sequence[Request],
        llm_config: LlmConfigProtocol,
        nugget_banks: Optional[NuggetBanksProtocol] = None,
        qrels: Optional[Qrels] = None,
        # Standard output path settings (auto-filled by judge_runner)
        filebase: str = "default",
        outdir: Path = Path("."),
        w_relevance: float = 0.4,
        w_usefulness: float = 0.3,
        w_coverage: float = 0.3,
        max_needs: int = 8,
        coverage_from: str = "needs",
        max_nuggets: int = 80,
        max_concurrency: int = 32,
        max_response_chars: int = 60000,
        trace_dir: Optional[str] = None,   # opt-in: write each request + raw answer (see _trace.py)
        **kwargs: Any,
    ) -> Leaderboard:
        weights = {"relevance": w_relevance, "usefulness": w_usefulness, "coverage": w_coverage}
        if min(weights.values()) < 0 or sum(weights.values()) <= 0:
            raise ValueError(f"judge weights must be non-negative and not all zero, got {weights}")
        if coverage_from not in ("needs", "nuggets"):
            raise ValueError(f"coverage_from must be 'needs' or 'nuggets', got {coverage_from!r}")
        if coverage_from == "nuggets" and nugget_banks is None:
            raise ValueError("coverage_from is 'nuggets' but no nugget banks were supplied "
                             "(pass --nugget-banks FILE and enable judge_uses_nuggets)")

        # Topic files can list a request twice (e.g. one per collection); the first wins.
        topics: Dict[str, Request] = {}
        for topic in rag_topics:
            topics.setdefault(topic.request_id, topic)
        expected_topic_ids: List[str] = list(topics)

        # Sort so states (and cache keys) are identical across runs
        reports = sorted(rag_responses, key=lambda r: (r.metadata.run_id, r.metadata.topic_id))

        builder = LeaderboardBuilder(JEV_SPEC)
        jobs: List[_Job] = []
        job_for: List[Tuple[str, str, int]] = []   # (run_id, topic_id, index into jobs)
        scored: Set[Tuple[str, str]] = set()
        run_ids: Set[str] = set()
        skipped = 0
        without_bank: Set[str] = set()
        empty: List[Tuple[str, str]] = []
        for report in reports:
            run_id, topic_id = report.metadata.run_id, report.metadata.topic_id
            topic = topics.get(topic_id)
            if topic is None:
                skipped += 1
                continue
            run_ids.add(run_id)
            scored.add((run_id, topic_id))
            text = " ".join(s.text for s in report.responses if s.text).strip()
            if not text:
                # Empty report: bottom grade, never drop the topic
                builder.add(run_id=run_id, topic_id=topic_id, values=empty_measures())
                empty.append((run_id, topic_id))
                continue
            needs = request_needs(topic.problem_statement, topic.title, topic.background, max_needs)
            state = build_state(topic.title, topic.background, topic.problem_statement,
                                text[:max_response_chars])
            nuggets = _topic_nuggets(nugget_banks, topic_id, max_nuggets) \
                if coverage_from == "nuggets" else []
            if coverage_from == "nuggets" and not nuggets:
                without_bank.add(topic_id)   # no usable bank: fall back to the request's sentences
            questions = build_nugget_questions(nuggets) if nuggets else build_questions(needs)
            key = _cache_key(_model(llm_config), state, questions)
            job_for.append((run_id, topic_id, len(jobs)))
            jobs.append((key, state, questions))
        if skipped:
            print(f"[JevJudge] skipped {skipped} report(s) whose topic is not in the topics file",
                  file=sys.stderr)

        if without_bank:
            print(f"[JevJudge] {len(without_bank)} topic(s) had no nuggets; coverage for them uses "
                  "the request's sentences", file=sys.stderr)

        # A run that submitted nothing for a topic is scored like an empty report, so skipping a
        # topic cannot lift its mean
        missing = [(r, t) for r in sorted(run_ids) for t in expected_topic_ids
                   if (r, t) not in scored]
        for run_id, topic_id in missing:
            builder.add(run_id=run_id, topic_id=topic_id, values=empty_measures())
        if missing:
            print(f"[JevJudge] scored {len(missing)} missing run/topic report(s) as empty",
                  file=sys.stderr)

        trace = Trace() if trace_dir else None
        results: List[Dict[str, Any]] = []
        try:
            results = asyncio.run(_ask_jev(jobs, llm_config, max_concurrency, trace)) if jobs else []
        finally:
            if trace is not None and trace_dir:
                trace.write(trace_dir, "jev", _trace_records(jobs, job_for, empty, results, trace))
        for run_id, topic_id, i in job_for:
            builder.add(run_id=run_id, topic_id=topic_id, values=combine(results[i], weights))

        return builder.build(expected_topic_ids=expected_topic_ids, on_missing="fix_aggregate")


def _trace_records(jobs: Sequence[_Job], job_for: Sequence[Tuple[str, str, int]],
                   empty: Sequence[Tuple[str, str]], results: Sequence[Dict[str, Any]],
                   trace: Trace) -> List[Dict[str, Any]]:
    """One trace record per scored report, in job order, then the empty reports (no call made)."""
    records = []
    for run_id, topic_id, i in job_for:
        key, state, questions = jobs[i]
        request = {"state": state, "questions": {k: _trace_dump(q) for k, q in questions.items()}}
        records.append(trace_record(
            run_id, topic_id, cache_key=key, cache_hit=trace.cache_hit.get(i), request=request,
            raw=trace.raw.get(i), parsed=results[i] if i < len(results) else None,
            failure=trace.failure.get(i)))
    records += [trace_record(r, t, note="empty response: scored 0.0 without a call")
                for r, t in empty]
    return records


def _api_key(llm_config: LlmConfigProtocol) -> Optional[str]:
    """Jev's own key first; the injected OPENAI_API_KEY only when TYPESAFE_API_KEY is not set. None
    lets the SDK raise its own "no API key" error."""
    return os.environ.get(API_KEY_ENV, "").strip() or llm_config.api_key or None


# llm_config.model falls back to this OpenAI model name when OPENAI_MODEL is unset; Jev rejects it
_OPENAI_DEFAULT_MODEL = "gpt-4o-mini"


def _model(llm_config: LlmConfigProtocol) -> str:
    """OPENAI_MODEL when it names a Jev model; otherwise TYPESAFE_DEFAULT_MODEL, else the SDK's
    default. Unset or the OpenAI default means the submission environment never chose a Jev model."""
    model = (llm_config.model or "").strip()
    if model and model != _OPENAI_DEFAULT_MODEL:
        return model
    return os.environ.get(DEFAULT_MODEL_ENV, "").strip() or DEFAULT_MODEL


def _topic_nuggets(nugget_banks: Optional[NuggetBanksProtocol], topic_id: str,
                   max_nuggets: int) -> List[Nugget]:
    """A topic's nuggets as (text, accepted answers, is_claim), in a fixed order so the questions,
    and so the cache keys, are identical across runs."""
    bank = getattr(nugget_banks, "banks", {}).get(topic_id) if nugget_banks is not None else None
    if bank is None:
        return []
    items: List[Nugget] = []
    for key in sorted(bank.nugget_bank):
        nugget = bank.nugget_bank[key]
        claim = getattr(nugget, "claim", None)
        question = getattr(nugget, "question", None)
        if claim:
            items.append((claim, (), True))
        elif question:
            items.append((question, _answer_texts(getattr(nugget, "answers", None)), False))
    return items[:max_nuggets]


def _answer_texts(answers: Any) -> List[str]:
    values = answers.values() if isinstance(answers, dict) else (answers or [])
    return [a.answer for a in values if getattr(a, "answer", None)]


def _cache_key(model: Optional[str], state: Mapping[str, Any], questions: Mapping[str, Any]) -> str:
    """Keyed on the model and the question content, never the endpoint, so a cache seeded against
    one endpoint replays against another."""
    qs = {k: q.model_dump(mode="json") if hasattr(q, "model_dump") else repr(q)
          for k, q in questions.items()}
    blob = json.dumps({"model": model, "state": state, "questions": qs},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_path(llm_config: LlmConfigProtocol, key: str) -> Optional[Path]:
    return Path(llm_config.cache_dir) / "jev" / f"{key}.json" if llm_config.cache_dir else None


async def _ask_jev(jobs: Sequence[_Job], llm_config: LlmConfigProtocol,
                   max_concurrency: int, trace: Optional[Trace] = None) -> List[Dict[str, Any]]:
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    pending: List[int] = []
    for i, (key, _, _) in enumerate(jobs):
        path = _cache_path(llm_config, key)
        if path is not None and path.exists():
            results[i] = json.loads(path.read_text(encoding="utf-8"))
            if trace is not None:
                trace.cache_hit[i] = True
                trace.raw[i] = read_raw(path)
        else:
            pending.append(i)
            if trace is not None:
                trace.cache_hit[i] = False

    failures: Dict[int, str] = {}
    if pending:
        progress = tqdm(total=len(pending), desc="Jev", unit="resp")
        async with AsyncTypeSafeClient(
            api_key=_api_key(llm_config),
            model=_model(llm_config),
            # no base_url: the SDK uses TYPESAFE_BASE_URL or its default, never OPENAI_BASE_URL
            retry=RetryPolicy(max_retries=5, timeout=60.0),
        ) as client:

            async def one(i: int, semaphore: asyncio.Semaphore, track: bool) -> None:
                key, state, questions = jobs[i]
                try:
                    async with semaphore:
                        response = await client.system_one(state, questions)
                    full = _trace_dump(response)
                    if trace is not None:
                        trace.raw[i] = full
                    raw = {
                        "relevance": response.scores["relevance"].score,
                        "usefulness": response.scores["usefulness"].score,
                        "needs": [response.nouls[q].noul for q in questions if q.startswith("need_")],
                    }
                except Exception as exc:
                    failures[i] = _describe(exc)
                    return
                finally:
                    if track:
                        progress.update(1)
                failures.pop(i, None)
                results[i] = raw
                path = _cache_path(llm_config, key)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(raw), encoding="utf-8")
                    write_raw(path, full)

            await asyncio.gather(*(one(i, asyncio.Semaphore(max_concurrency), True) for i in pending))
            progress.close()
            if failures:
                # One more pass at low concurrency: a burst of requests can trip transient errors
                # that the SDK's own retries did not outlast.
                retry_semaphore = asyncio.Semaphore(4)
                await asyncio.gather(*(one(i, retry_semaphore, False) for i in list(failures)))

    if trace is not None:
        trace.failure.update(failures)
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(jobs)} Jev calls failed ({dict(Counter(failures.values()))}). "
            "Answers already received are cached; fix the cause and re-run to resume."
        )
    return [r for r in results if r is not None]


def _describe(exc: Exception) -> str:
    """Exception type and HTTP status only: the message can echo the request being judged."""
    status = getattr(exc, "status", None)
    return f"{type(exc).__name__} (HTTP {status})" if status else type(exc).__name__
