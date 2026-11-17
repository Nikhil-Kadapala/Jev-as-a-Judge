#!/usr/bin/env python3
"""
GptJudge: leaderboard-only judge that grades each response with a GPT model.

Built for OpenAI-compatible chat-completions endpoints, in particular Google Vertex AI Model Garden's
managed `openai/gpt-oss-120b-maas`. The client is built from the injected `llm_config`
(OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_API_KEY), so the endpoint and key are never hardcoded.
See README.md for the Vertex AI values.

Each response gets one call that returns two 0-3 grades (relevance, usefulness); the leaderboard
holds both, scaled to 0.0-1.0, and their weighted mean.
"""

import asyncio
import hashlib
import json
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
    NuggetBanksProtocol,
    Qrels,
    Report,
    Request,
)
from openai import AsyncOpenAI
from tqdm import tqdm

from .._trace import Trace, read_raw, write_raw
from .._trace import dump as _trace_dump
from .._trace import record as trace_record

GPT_SPEC = LeaderboardSpec(measures=(
    MeasureSpec("GPT_RELEVANCE", description="How directly the response answers what the request "
                "asks for, from the judge's 0-3 grade scaled to 0.0-1.0 (higher is better)"),
    MeasureSpec("GPT_USEFULNESS", description="How much specific, substantive information the "
                "response gives, from the judge's 0-3 grade scaled to 0.0-1.0 (higher is better)"),
    MeasureSpec("GPT_OVERALL", description="Weighted mean of relevance and usefulness (weights are "
                "the judge settings w_relevance, w_usefulness), 0.0-1.0; empty or missing responses "
                "score 0.0 (higher is better)"),
))

MAX_GRADE = 3

SYSTEM_PROMPT = """You are a strict evaluator of answers to information requests.

You grade one response on two dimensions, each with an integer from 0 to 3:

relevance - how directly the response answers what the request asks for
  0 = off topic or does not address the request
  1 = touches the topic but mostly misses what was asked
  2 = addresses the request but leaves clear parts unanswered or drifts
  3 = directly and fully addresses what the request asks for

usefulness - how much specific, substantive information the response gives
  0 = no useful information
  1 = vague or generic statements only
  2 = some specific, substantive information
  3 = rich, specific, well-organised information a reader could act on

Judge only the response text against the request. Do not reward length for its own sake.
Reply with a single JSON object and nothing else: {"relevance": <0-3>, "usefulness": <0-3>}"""


def build_messages(topic: Request, response_text: str) -> List[Dict[str, str]]:
    """The chat messages for one response. Request fields that are empty are left out."""
    parts = [("Title", topic.title), ("Background", topic.background),
             ("Problem statement", topic.problem_statement)]
    request = "\n".join(f"{label}: {value.strip()}" for label, value in parts
                        if value and value.strip())
    user = f"## Request\n{request}\n\n## Response\n{response_text}\n\nGrade the response."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_grades(text: Optional[str]) -> Optional[Dict[str, int]]:
    """The two grades from a model answer, or None. Takes the first JSON object that carries both
    keys, so surrounding prose or a code fence does not matter; grades outside 0-3 are rejected."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        grades: Dict[str, int] = {}
        for key in ("relevance", "usefulness"):
            value = obj.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or value != int(value) or not 0 <= value <= MAX_GRADE:
                break
            grades[key] = int(value)
        else:
            return grades
    return None


def combine(grades: Mapping[str, int], w_relevance: float, w_usefulness: float) -> Dict[str, float]:
    """Leaderboard values for one response from its raw grades."""
    relevance = grades["relevance"] / MAX_GRADE
    usefulness = grades["usefulness"] / MAX_GRADE
    overall = (w_relevance * relevance + w_usefulness * usefulness) / (w_relevance + w_usefulness)
    return {"GPT_RELEVANCE": relevance, "GPT_USEFULNESS": usefulness, "GPT_OVERALL": overall}


def empty_measures() -> Dict[str, float]:
    """Bottom grade, for empty or missing reports."""
    return {"GPT_RELEVANCE": 0.0, "GPT_USEFULNESS": 0.0, "GPT_OVERALL": 0.0}


def cache_key(model: Optional[str], messages: Sequence[Mapping[str, str]],
              params: Mapping[str, Any]) -> str:
    """Keyed on the model, the prompt and the sampling parameters, never the endpoint, so a cache
    seeded against one endpoint replays against another."""
    blob = json.dumps({"model": model, "messages": list(messages), "params": dict(params)},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_path(llm_config: LlmConfigProtocol, key: str) -> Optional[Path]:
    return Path(llm_config.cache_dir) / "gpt_judge" / f"{key}.json" if llm_config.cache_dir else None


# A job is (cache key, chat messages); its result is the parsed grades.
_Job = Tuple[str, List[Dict[str, str]]]


class GptJudge:
    """
    Implements LeaderboardJudgeProtocol. Configure in workflow.yml:
        judge_class: "judges.gpt_judge.gpt_judge:GptJudge"
    """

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
        w_relevance: float = 0.6,
        w_usefulness: float = 0.4,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        reasoning_effort: Optional[str] = None,
        json_mode: bool = False,
        max_concurrency: int = 16,
        max_retries: int = 5,
        timeout_s: float = 120.0,
        max_response_chars: int = 60000,
        max_failure_fraction: float = 0.05,
        trace_dir: Optional[str] = None,   # opt-in: write each request + raw answer (see _trace.py)
        **kwargs: Any,
    ) -> Leaderboard:
        weights = {"w_relevance": w_relevance, "w_usefulness": w_usefulness}
        if min(weights.values()) < 0 or sum(weights.values()) <= 0:
            raise ValueError(f"judge weights must be non-negative and not all zero, got {weights}")
        if not 0.0 <= max_failure_fraction <= 1.0:
            raise ValueError(f"max_failure_fraction must be in [0, 1], got {max_failure_fraction}")

        # Topic files can list a request twice (e.g. one per collection); the first wins.
        topics: Dict[str, Request] = {}
        for topic in rag_topics:
            topics.setdefault(topic.request_id, topic)
        expected_topic_ids: List[str] = list(topics)

        # `max_tokens` is part of the key because a reasoning model spends it on thinking too
        params: Dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens,
                                  "reasoning_effort": reasoning_effort, "json_mode": json_mode}

        # Sort so prompts (and cache keys) are identical across runs
        reports = sorted(rag_responses, key=lambda r: (r.metadata.run_id, r.metadata.topic_id))

        builder = LeaderboardBuilder(GPT_SPEC)
        jobs: List[_Job] = []
        job_for: List[Tuple[str, str, int]] = []   # (run_id, topic_id, index into jobs)
        scored: Set[Tuple[str, str]] = set()
        run_ids: Set[str] = set()
        skipped = 0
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
            messages = build_messages(topic, text[:max_response_chars])
            job_for.append((run_id, topic_id, len(jobs)))
            jobs.append((cache_key(llm_config.model, messages, params), messages))
        if skipped:
            print(f"[GptJudge] skipped {skipped} report(s) whose topic is not in the topics file",
                  file=sys.stderr)

        # A run that submitted nothing for a topic is scored like an empty report, so skipping a
        # topic cannot lift its mean
        missing = [(r, t) for r in sorted(run_ids) for t in expected_topic_ids
                   if (r, t) not in scored]
        for run_id, topic_id in missing:
            builder.add(run_id=run_id, topic_id=topic_id, values=empty_measures())
        if missing:
            print(f"[GptJudge] scored {len(missing)} missing run/topic report(s) as empty",
                  file=sys.stderr)

        trace = Trace() if trace_dir else None
        results, failed = asyncio.run(_ask_gpt(
            jobs, llm_config, params, max_concurrency, max_retries, timeout_s, trace,
        )) if jobs else ([], {})
        if trace is not None and trace_dir:
            trace.failure.update(failed)
            trace.write(trace_dir, "gpt_judge",
                        _trace_records(jobs, job_for, empty, results, trace, llm_config.model,
                                       params))
        _check_failures(failed, len(jobs), max_failure_fraction)
        failed_reports = []
        for run_id, topic_id, i in job_for:
            grades = results[i]
            if grades is None:
                # Scored like an empty report, so a failed call cannot lift a run's mean
                failed_reports.append((run_id, topic_id, failed[i]))
                builder.add(run_id=run_id, topic_id=topic_id, values=empty_measures())
            else:
                builder.add(run_id=run_id, topic_id=topic_id,
                            values=combine(grades, w_relevance, w_usefulness))
        if failed_reports:
            # Ids and failure kinds only: model output and error messages can echo the prompt
            print(f"[GptJudge] {len(failed_reports)} of {len(jobs)} response(s) got no valid grades "
                  f"after a retry and were scored 0.0 (run, topic, reason):", file=sys.stderr)
            for run_id, topic_id, reason in failed_reports:
                print(f"[GptJudge]   {run_id}\t{topic_id}\t{reason}", file=sys.stderr)

        return builder.build(expected_topic_ids=expected_topic_ids, on_missing="fix_aggregate")


def _trace_records(jobs: Sequence[_Job], job_for: Sequence[Tuple[str, str, int]],
                   empty: Sequence[Tuple[str, str]], results: Sequence[Optional[Dict[str, int]]],
                   trace: Trace, model: Optional[str], params: Mapping[str, Any]
                   ) -> List[Dict[str, Any]]:
    """One trace record per scored report, in job order, then the empty reports (no call made)."""
    records = []
    for run_id, topic_id, i in job_for:
        key, messages = jobs[i]
        records.append(trace_record(
            run_id, topic_id, cache_key=key, cache_hit=trace.cache_hit.get(i),
            request={"model": model, "messages": messages, "params": dict(params)},
            raw=trace.raw.get(i), parsed=results[i], failure=trace.failure.get(i)))
    records += [trace_record(r, t, note="empty response: scored 0.0 without a call")
                for r, t in empty]
    return records


# Failure kinds that mean the whole run is misconfigured, not that one answer was bad
_FATAL = {"AuthenticationError", "PermissionDeniedError"}


async def _ask_gpt(jobs: Sequence[_Job], llm_config: LlmConfigProtocol, params: Mapping[str, Any],
                   max_concurrency: int, max_retries: int, timeout_s: float,
                   trace: Optional[Trace] = None) -> Tuple[List[Optional[Dict[str, int]]], Dict[int, str]]:
    """Grades per job (None where the call failed) and the failure reason per failed job index.
    An answer without valid grades is asked once more before it counts as failed."""
    results: List[Optional[Dict[str, int]]] = [None] * len(jobs)
    pending: List[int] = []
    for i, (key, _) in enumerate(jobs):
        path = _cache_path(llm_config, key)
        hit = path is not None and path.exists()
        if hit:
            results[i] = json.loads(path.read_text(encoding="utf-8"))
        else:
            pending.append(i)
        if trace is not None:
            trace.cache_hit[i] = hit
            if hit:
                trace.raw[i] = read_raw(path)

    failed: Dict[int, str] = {}
    if pending:
        semaphore = asyncio.Semaphore(max_concurrency)
        progress = tqdm(total=len(pending), desc="GPT judge", unit="resp")
        # Built explicitly from the injected config. The SDK appends /chat/completions to the base
        # URL, which is what Vertex AI's .../endpoints/openapi expects; the key may be empty for
        # unsecured local endpoints, but the SDK insists on a non-empty one.
        async with AsyncOpenAI(
            base_url=llm_config.base_url,
            api_key=llm_config.api_key or "-",
            max_retries=max_retries,
            timeout=timeout_s,
        ) as client:

            async def one(i: int, track: bool) -> None:
                key, messages = jobs[i]
                request: Dict[str, Any] = {"model": llm_config.model, "messages": messages,
                                           "temperature": params["temperature"],
                                           "max_tokens": params["max_tokens"]}
                if params["reasoning_effort"]:
                    request["reasoning_effort"] = params["reasoning_effort"]
                if params["json_mode"]:
                    request["response_format"] = {"type": "json_object"}
                try:
                    async with semaphore:
                        completion = await client.chat.completions.create(**request)
                    full = _trace_dump(completion)
                    if trace is not None:
                        trace.raw[i] = full
                    choice = completion.choices[0]
                    # content is None when a reasoning model spends all of max_tokens thinking
                    grades = parse_grades(choice.message.content)
                    if grades is None:
                        # finish_reason says why ("length": out of tokens) without echoing the answer
                        failed[i] = f"UnparseableAnswer(finish_reason={choice.finish_reason})"
                        return
                except Exception as exc:  # report the type only: messages can echo the prompt
                    failed[i] = type(exc).__name__
                    return
                finally:
                    if track:
                        progress.update(1)
                failed.pop(i, None)
                results[i] = grades
                path = _cache_path(llm_config, key)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(grades), encoding="utf-8")
                    write_raw(path, full)

            await asyncio.gather(*(one(i, True) for i in pending))
            # One more try for answers that came back but had no valid grades. Auth and network
            # errors were already retried by the SDK or will not change.
            again = [i for i, reason in failed.items() if reason.startswith("UnparseableAnswer")]
            if again and not (set(failed.values()) & _FATAL):
                await asyncio.gather(*(one(i, False) for i in again))
        progress.close()
    return results, failed


def _check_failures(failed: Mapping[int, str], total: int, max_fraction: float) -> None:
    """Stop the run when the failures say something is wrong with the setup, not one answer."""
    if not failed:
        return
    kinds = Counter(reason.split("(")[0] for reason in failed.values())
    hint = ""
    if kinds.keys() & _FATAL:
        hint = (" Authentication failed: Vertex AI access tokens expire after 1 hour, so "
                "refresh OPENAI_API_KEY.")
    elif kinds.get("UnparseableAnswer"):
        hint = (" Some answers had no valid grades: a reasoning model may have run out of "
                "max_tokens while thinking (raise it), or try json_mode.")
    if kinds.keys() & _FATAL or len(failed) > max_fraction * total:
        raise RuntimeError(
            f"{len(failed)} of {total} GPT calls failed ({dict(kinds)}), more than the "
            f"{max_fraction:.0%} allowed (max_failure_fraction).{hint} "
            "Answers already received are cached; fix the endpoint/key and re-run to resume."
        )
