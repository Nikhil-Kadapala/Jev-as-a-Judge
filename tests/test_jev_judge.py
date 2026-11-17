"""Tests for the JevJudge rubric and its Jev integration.

The integration tests run `auto-judge run` against a local stub of Jev's POST /v1/systemone, so
they need no TypeSafe credentials.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from judges.jev_judge.rubric import (
    RELEVANCE_LEVELS,
    build_nugget_questions,
    build_questions,
    build_state,
    combine,
    empty_measures,
    request_needs,
    split_needs,
)

REPO = Path(__file__).parent.parent
WORKFLOW = REPO / "judges" / "jev_judge" / "workflow.yml"
KIDDIE_RESPONSES = REPO / "data" / "kiddie" / "runs" / "repgen"
KIDDIE_TOPICS = REPO / "data" / "kiddie" / "topics" / "kiddie-topics.jsonl"

WEIGHTS = {"relevance": 0.4, "usefulness": 0.3, "coverage": 0.3}


# ---- rubric (pure) ----------------------------------------------------------------------------

def test_split_needs_sentences_and_cap():
    text = "I want to understand X. I'm also curious about Y? Could you explain Z."
    assert split_needs(text, 8) == ["I want to understand X.", "I'm also curious about Y?",
                                    "Could you explain Z."]
    assert split_needs(text, 2) == ["I want to understand X.", "I'm also curious about Y?"]


def test_request_needs_falls_back_to_title_then_background():
    assert request_needs("", "A title", "A background.", 8) == ["A title"]
    assert request_needs(None, "", "A background.", 8) == ["A background."]
    assert request_needs(None, None, None, 8) == []


def test_build_state_omits_empty_request_fields():
    state = build_state("", "", "What is X?", "X is Y.")
    assert state == {"request": {"problem_statement": "What is X?"}, "response": "X is Y."}


def test_build_questions_ids_and_types():
    qs = build_questions(["need a", "need b"])
    assert list(qs) == ["relevance", "usefulness", "need_0", "need_1"]
    assert qs["relevance"].type == "score" and qs["need_0"].type == "noul"


def test_combine_normalises_and_weights():
    top = len(RELEVANCE_LEVELS) - 1
    m = combine({"relevance": top, "usefulness": 0, "needs": [1.0, 0.0]}, WEIGHTS)
    assert m["JEV_RELEVANCE"] == 1.0 and m["JEV_USEFULNESS"] == 0.0 and m["JEV_COVERAGE"] == 0.5
    assert m["JEV_OVERALL"] == pytest.approx(0.4 * 1.0 + 0.3 * 0.0 + 0.3 * 0.5)


def test_combine_weights_are_normalised_and_zero_weight_ignores_dimension():
    raw = {"relevance": 3, "usefulness": 0, "needs": [1.0]}
    m = combine(raw, {"relevance": 1.0, "usefulness": 0.0, "coverage": 1.0})
    assert m["JEV_OVERALL"] == pytest.approx(1.0)


def test_empty_measures_are_bottom_grade():
    assert set(empty_measures().values()) == {0.0}


# ---- integration against a stub Jev endpoint --------------------------------------------------

def _request_body(handler) -> dict:
    """The JSON body of a request. The TypeSafe SDK zstd-compresses bodies whenever zstd is available
    (always on Python 3.14+, where it is in the standard library), as Jev's own server accepts."""
    raw = handler.rfile.read(int(handler.headers.get("Content-Length", 0)))
    if handler.headers.get("Content-Encoding") == "zstd":
        try:
            from compression.zstd import decompress
        except ImportError:
            from backports.zstd import decompress
        raw = decompress(raw)
    return json.loads(raw)


class _StubJev:
    """POST /v1/systemone: answers every Score with its top level and every Noul with 0.75."""

    def __init__(self, fail: bool = False, flaky: bool = False):
        self.hits = 0
        self.seen = set()
        self.need_counts = []
        self.nugget_fields = 0
        self.paths = set()
        self.models = set()
        self.auth = set()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = _request_body(self)
                outer.hits += 1
                outer.paths.add(self.path)
                outer.models.add(body.get("model"))
                outer.auth.add(self.headers.get("Authorization"))
                needs = [q for k, q in body["questions"].items() if k.startswith("need_")]
                outer.need_counts.append(len(needs))
                outer.nugget_fields += sum(1 for q in needs if isinstance(q["instructions"], dict)
                                           and "nugget_question" in q["instructions"])
                if flaky and json.dumps(body, sort_keys=True) not in outer.seen:
                    # first attempt at each distinct request fails with a status the SDK does not retry
                    outer.seen.add(json.dumps(body, sort_keys=True))
                    self.send_response(422)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if fail:
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                answers = {}
                for qid, q in body["questions"].items():
                    if q["type"] == "score":
                        n = len(q["criteria"])
                        answers[qid] = {
                            "type": "score", "score": float(n - 1), "confidence": 1.0,
                            "legend": {str(i): f"level {i}" for i in range(n)},
                            "probabilities": {str(i): 1.0 if i == n - 1 else 0.0 for i in range(n)},
                        }
                    else:
                        answers[qid] = {"type": "noul", "noul": 0.75}
                payload = json.dumps({"model": "jev-1.13.0", "answers": answers,
                                      "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def shutdown(self):
        self.server.shutdown()


def _env(stub: _StubJev, **extra):
    """Jev is reached through TYPESAFE_*; OPENAI_* is set to values that must never be used."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("TYPESAFE_API_KEY", "TYPESAFE_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL")}
    env.update(TYPESAFE_BASE_URL=f"http://127.0.0.1:{stub.port}", TYPESAFE_API_KEY="jev-key",
               OPENAI_BASE_URL="http://127.0.0.1:9/v1", OPENAI_MODEL="jev-test")
    env.update(extra)
    return env


def _run(stub: _StubJev, tmp_path: Path, *extra: str, **extra_env):
    env = _env(stub, CACHE_DIR=str(tmp_path / "cache"), **extra_env)
    return subprocess.run(
        [sys.executable, "-m", "autojudge_base.cli", "run", "--workflow", str(WORKFLOW),
         "--rag-responses", str(KIDDIE_RESPONSES), "--rag-topics", str(KIDDIE_TOPICS),
         "--limit-topics", "2", "--out-dir", str(tmp_path / "out"), *extra],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
    )


def _leaderboard(tmp_path: Path):
    files = list((tmp_path / "out").glob("*.eval.txt"))
    assert len(files) == 1, files
    rows = [line.split() for line in files[0].read_text().splitlines() if line.strip()]
    return {(r[0], r[1], r[2]): float(r[3]) for r in rows}   # (run, topic, measure) -> value


def test_end_to_end_against_stub_jev_then_cache_replay(tmp_path):
    stub = _StubJev()
    try:
        proc = _run(stub, tmp_path)
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert stub.paths == {"/v1/systemone"} and stub.models == {"jev-test"}
        scores = _leaderboard(tmp_path)
        overall = {k: v for k, v in scores.items() if k[2] == "JEV_OVERALL" and k[1] != "all"}
        assert len(overall) == 4 * 2                       # 4 kiddie runs x 2 topics
        # stub: relevance and usefulness at the top level, coverage 0.75
        assert set(round(v, 6) for v in overall.values()) == {round(0.4 + 0.3 + 0.3 * 0.75, 6)}

        first_hits = stub.hits
        assert first_hits > 0
        (tmp_path / "out").rename(tmp_path / "out1")
        assert _run(stub, tmp_path).returncode == 0
        assert stub.hits == first_hits, "second run should replay entirely from the cache"
    finally:
        stub.shutdown()


def test_topic_a_run_skipped_is_scored_as_empty(tmp_path):
    first_report = json.loads((KIDDIE_RESPONSES / "run1.jsonl").read_text().splitlines()[0])
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "partial.jsonl").write_text(json.dumps(first_report) + "\n", encoding="utf-8")
    answered = first_report["metadata"]["topic_id"]
    run_id = first_report["metadata"]["run_id"]

    stub = _StubJev()
    env = _env(stub)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "autojudge_base.cli", "run", "--workflow", str(WORKFLOW),
             "--rag-responses", str(runs), "--rag-topics", str(KIDDIE_TOPICS),
             "--limit-topics", "2", "--out-dir", str(tmp_path / "out")],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
        )
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "scored 1 missing run/topic report(s) as empty" in proc.stderr

    overall = {k[1]: v for k, v in _leaderboard(tmp_path).items()
               if k[0] == run_id and k[2] == "JEV_OVERALL" and k[1] != "all"}
    assert len(overall) == 2, "the skipped topic must still have a row"
    assert overall.pop(answered) > 0.5
    assert list(overall.values()) == [0.0]


def test_transient_failures_are_retried_in_a_second_pass(tmp_path):
    stub = _StubJev(flaky=True)
    try:
        proc = _run(stub, tmp_path)
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    overall = {k: v for k, v in _leaderboard(tmp_path).items() if k[2] == "JEV_OVERALL" and k[1] != "all"}
    assert len(overall) == 4 * 2


def test_failed_jev_calls_fail_the_run_loudly(tmp_path):
    stub = _StubJev(fail=True)
    try:
        proc = _run(stub, tmp_path)
    finally:
        stub.shutdown()
    assert proc.returncode != 0
    assert "Jev calls failed" in proc.stderr
    assert "HTTP 401" in proc.stderr, "the failure message should name the HTTP status"
    assert not list((tmp_path / "out").glob("*.eval.txt")), "no leaderboard from a failed run"


def test_typesafe_api_key_is_preferred_over_openai_api_key(tmp_path):
    stub = _StubJev()
    try:
        proc = _run(stub, tmp_path, OPENAI_API_KEY="openai-key")
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert stub.auth == {"Bearer jev-key"}


def test_openai_api_key_is_only_a_fallback(tmp_path):
    stub = _StubJev()
    env = _env(stub, CACHE_DIR=str(tmp_path / "cache"), OPENAI_API_KEY="openai-key")
    del env["TYPESAFE_API_KEY"]
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "autojudge_base.cli", "run", "--workflow", str(WORKFLOW),
             "--rag-responses", str(KIDDIE_RESPONSES), "--rag-topics", str(KIDDIE_TOPICS),
             "--limit-topics", "1", "--out-dir", str(tmp_path / "out")],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
        )
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert stub.auth == {"Bearer openai-key"}


def test_openai_base_url_is_never_used(tmp_path):
    """_env points OPENAI_BASE_URL at a dead port; the run only passes if it is ignored."""
    stub = _StubJev()
    try:
        proc = _run(stub, tmp_path)
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert stub.hits > 0


@pytest.mark.parametrize("openai_model", [None, "gpt-4o-mini"])
def test_model_defaults_to_jev_latest_unless_a_jev_model_is_named(tmp_path, openai_model):
    """Jev rejects OpenAI model names; unset or the OpenAI default OPENAI_MODEL must become jev-latest."""
    stub = _StubJev()
    env = _env(stub, CACHE_DIR=str(tmp_path / "cache"))
    env.pop("TYPESAFE_DEFAULT_MODEL", None)
    del env["OPENAI_MODEL"]
    if openai_model:
        env["OPENAI_MODEL"] = openai_model
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "autojudge_base.cli", "run", "--workflow", str(WORKFLOW),
             "--rag-responses", str(KIDDIE_RESPONSES), "--rag-topics", str(KIDDIE_TOPICS),
             "--limit-topics", "1", "--out-dir", str(tmp_path / "out")],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
        )
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert stub.models == {"jev-latest"}


# ---- nugget-bank coverage -----------------------------------------------------------------------

def test_build_nugget_questions_keeps_need_ids_and_uses_answers():
    qs = build_nugget_questions([("Q one?", ["A1", "A2"], False), ("A claim.", (), True),
                                 ("Q bare?", (), False)])
    assert list(qs) == ["relevance", "usefulness", "need_0", "need_1", "need_2"]
    assert qs["need_0"].instructions["accepted_answers"] == ["A1", "A2"]
    assert "nugget_claim" in qs["need_1"].instructions
    assert "accepted_answers" not in qs["need_2"].instructions


def _kiddie_topic_ids():
    return [json.loads(line)["request_id"] for line in KIDDIE_TOPICS.read_text().splitlines()]


def _write_bank(path: Path, topic_ids, per_topic: int):
    from autojudge_base.nugget_data import Answer, NuggetBank, NuggetBanks, NuggetQuestion, write_nugget_banks
    banks = []
    for tid in topic_ids:
        bank = NuggetBank(query_id=tid, title_query=tid)
        bank.add_nuggets([
            NuggetQuestion.from_lazy(query_id=tid, question=f"Question {i} for {tid}?",
                                     gold_answers=[f"answer {i}"])
            for i in range(per_topic)
        ])
        banks.append(bank)
    write_nugget_banks(NuggetBanks.from_banks_list(banks), path)


def _run_nuggets(stub, tmp_path: Path, bank: Path, extra=()):
    env = _env(stub, CACHE_DIR=str(tmp_path / "cache"))
    return subprocess.run(
        [sys.executable, "-m", "autojudge_base.cli", "run", "--workflow", str(WORKFLOW),
         "--variant", "nuggets", "--nugget-banks", str(bank),
         "--rag-responses", str(KIDDIE_RESPONSES), "--rag-topics", str(KIDDIE_TOPICS),
         "--limit-topics", "2", "--out-dir", str(tmp_path / "out"), *extra],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
    )


def test_nuggets_variant_asks_one_question_per_nugget(tmp_path):
    first_two = _kiddie_topic_ids()[:2]
    bank = tmp_path / "bank.nuggets.jsonl"
    _write_bank(bank, first_two, per_topic=5)
    stub = _StubJev()
    try:
        proc = _run_nuggets(stub, tmp_path, bank)
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert set(stub.need_counts) == {5}, "every request should carry exactly the bank's 5 nuggets"
    assert stub.nugget_fields == 5 * len(stub.need_counts)
    overall = {k: v for k, v in _leaderboard(tmp_path).items() if k[2] == "JEV_OVERALL" and k[1] != "all"}
    assert len(overall) == 4 * 2


def test_nuggets_variant_falls_back_for_a_topic_without_a_bank(tmp_path):
    first_two = _kiddie_topic_ids()[:2]
    bank = tmp_path / "bank.nuggets.jsonl"
    _write_bank(bank, first_two[:1], per_topic=4)          # the second topic has no bank
    stub = _StubJev()
    try:
        proc = _run_nuggets(stub, tmp_path, bank)
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert 4 in stub.need_counts, "the topic with a bank is scored from its nuggets"
    assert any(c != 4 for c in stub.need_counts), "the topic without one uses the request's sentences"
    assert "1 topic(s) had no nuggets" in proc.stderr


def test_nuggets_setting_without_a_bank_fails_clearly(tmp_path):
    stub = _StubJev()
    env = _env(stub, CACHE_DIR=str(tmp_path / "cache"))
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "autojudge_base.cli", "run", "--workflow", str(WORKFLOW),
             "-J", "coverage_from=nuggets", "--rag-responses", str(KIDDIE_RESPONSES),
             "--rag-topics", str(KIDDIE_TOPICS), "--limit-topics", "1",
             "--out-dir", str(tmp_path / "out")],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
        )
    finally:
        stub.shutdown()
    assert proc.returncode != 0
    assert "no nugget banks were supplied" in proc.stderr
    assert stub.hits == 0


# ---- opt-in trace (trace_dir) -----------------------------------------------------------------


def _trace_lines(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_trace_is_off_by_default_and_does_not_change_scores_or_cache_keys(tmp_path):
    stub = _StubJev()
    try:
        assert _run(stub, tmp_path / "plain").returncode == 0
        plain_keys = {p.name for p in (tmp_path / "plain" / "cache").rglob("*.json")
                      if not p.name.endswith(".raw.json")}
        trace_dir = tmp_path / "trace"
        proc = _run(stub, tmp_path / "traced", "-J", f"trace_dir={trace_dir}")
        assert proc.returncode == 0, proc.stderr[-2000:]
    finally:
        stub.shutdown()
    assert not list((tmp_path / "plain").rglob("*.trace.jsonl"))
    assert _leaderboard(tmp_path / "plain") == _leaderboard(tmp_path / "traced")
    assert {p.name for p in (tmp_path / "traced" / "cache").rglob("*.json")
            if not p.name.endswith(".raw.json")} == plain_keys

    records = _trace_lines(trace_dir / "jev.trace.jsonl")
    assert len(records) == 4 * 2                       # one per kiddie run x topic
    called = [r for r in records if r["note"] is None]
    assert called and all(r["cache_hit"] is False and r["failure"] is None for r in called)
    assert {r["cache_key"] + ".json" for r in called} <= plain_keys
    first = called[0]
    assert set(first["request"]) == {"state", "questions"}
    assert set(first["raw"]["answers"]) == set(first["request"]["questions"])
    assert first["parsed"]["needs"] == [0.75] * len(first["parsed"]["needs"])


def test_the_cache_keeps_raw_answers_and_a_cache_hit_traces_them(tmp_path):
    stub = _StubJev()
    try:
        assert _run(stub, tmp_path).returncode == 0          # tracing off: raw is still cached
        hits = stub.hits
        cache = tmp_path / "cache" / "jev"
        parsed = sorted(p for p in cache.glob("*.json") if not p.name.endswith(".raw.json"))
        assert parsed and all(p.with_suffix(".raw.json").is_file() for p in parsed)
        (tmp_path / "out").rename(tmp_path / "out1")
        assert _run(stub, tmp_path, "-J", f"trace_dir={tmp_path / 'trace'}").returncode == 0
        assert stub.hits == hits
    finally:
        stub.shutdown()
    called = [r for r in _trace_lines(tmp_path / "trace" / "jev.trace.jsonl") if r["note"] is None]
    assert called and all(r["cache_hit"] is True and r["parsed"] for r in called)
    for r in called:
        assert r["raw"] == json.loads((cache / f"{r['cache_key']}.raw.json").read_text())
        assert set(r["raw"]["answers"]) == set(r["request"]["questions"])


def test_a_cache_without_raw_answers_still_replays(tmp_path):
    stub = _StubJev()
    try:
        assert _run(stub, tmp_path).returncode == 0
        hits = stub.hits
        for p in (tmp_path / "cache").rglob("*.raw.json"):   # a cache from before raw was kept
            p.unlink()
        before = _leaderboard(tmp_path)
        (tmp_path / "out").rename(tmp_path / "out1")
        assert _run(stub, tmp_path, "-J", f"trace_dir={tmp_path / 'trace'}").returncode == 0
        assert stub.hits == hits
    finally:
        stub.shutdown()
    assert _leaderboard(tmp_path) == before
    called = [r for r in _trace_lines(tmp_path / "trace" / "jev.trace.jsonl") if r["note"] is None]
    assert called and all(r["cache_hit"] and r["raw"] is None for r in called)
