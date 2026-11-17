"""Tests for the GptJudge grading logic and its OpenAI-compatible (Vertex AI) integration.

The integration tests run `auto-judge run` against a local stub shaped like Vertex AI's OpenAI
endpoint, which only answers at <base>/chat/completions with <base> ending in /endpoints/openapi,
so they need no Google credentials.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from judges.gpt_judge.gpt_judge import (
    GPT_SPEC,
    build_messages,
    cache_key,
    combine,
    empty_measures,
    parse_grades,
)

REPO = Path(__file__).parent.parent
WORKFLOW = REPO / "judges" / "gpt_judge" / "workflow.yml"
KIDDIE_RESPONSES = REPO / "data" / "kiddie" / "runs" / "repgen"
KIDDIE_TOPICS = REPO / "data" / "kiddie" / "topics" / "kiddie-topics.jsonl"

VERTEX_PATH = "/v1/projects/test-project/locations/global/endpoints/openapi"
MODEL = "openai/gpt-oss-120b-maas"


# ---- pure helpers -----------------------------------------------------------------------------

def test_parse_grades_plain_json():
    assert parse_grades('{"relevance": 3, "usefulness": 1}') == {"relevance": 3, "usefulness": 1}


def test_parse_grades_tolerates_prose_and_code_fences():
    text = 'Here is my grade:\n```json\n{"relevance": 2, "usefulness": 2}\n```\nThanks.'
    assert parse_grades(text) == {"relevance": 2, "usefulness": 2}


def test_parse_grades_skips_objects_without_both_keys():
    text = '{"note": "x"} then {"relevance": 1, "usefulness": 0}'
    assert parse_grades(text) == {"relevance": 1, "usefulness": 0}


@pytest.mark.parametrize("text", [
    None, "", "no json here", "1",
    '{"relevance": 4, "usefulness": 1}',      # out of range
    '{"relevance": -1, "usefulness": 1}',
    '{"relevance": 1.5, "usefulness": 1}',    # not an integer
    '{"relevance": "high", "usefulness": 1}',
    '{"relevance": true, "usefulness": 1}',   # bool is not a grade
    '{"relevance": 2}',                       # missing key
    '{"relevance": 2, "usefulness"',          # truncated
])
def test_parse_grades_rejects_bad_answers(text):
    assert parse_grades(text) is None


def test_combine_scales_and_weights():
    values = combine({"relevance": 3, "usefulness": 0}, 0.6, 0.4)
    assert values == {"GPT_RELEVANCE": 1.0, "GPT_USEFULNESS": 0.0, "GPT_OVERALL": pytest.approx(0.6)}


def test_combine_normalises_weights_that_do_not_sum_to_one():
    assert combine({"relevance": 3, "usefulness": 3}, 5.0, 5.0)["GPT_OVERALL"] == 1.0
    assert combine({"relevance": 3, "usefulness": 0}, 1.0, 0.0)["GPT_OVERALL"] == 1.0


def test_measures_are_declared_and_described():
    assert {m.name for m in GPT_SPEC.measures} == set(empty_measures())
    assert all(m.description for m in GPT_SPEC.measures)


def test_build_messages_omits_empty_request_fields():
    topic = SimpleNamespace(title="A title", background=None, problem_statement="  ")
    messages = build_messages(topic, "the answer")
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "Title: A title" in user and "the answer" in user
    assert "Background" not in user and "Problem statement" not in user


def test_cache_key_depends_on_model_prompt_and_params_only():
    messages = [{"role": "user", "content": "hi"}]
    params = {"temperature": 0.0, "max_tokens": 10}
    key = cache_key("m", messages, params)
    assert key == cache_key("m", list(messages), dict(params))
    assert key != cache_key("other", messages, params)
    assert key != cache_key("m", [{"role": "user", "content": "bye"}], params)
    assert key != cache_key("m", messages, {**params, "max_tokens": 11})


# ---- integration against a Vertex-shaped stub endpoint ----------------------------------------

class _StubVertex:
    """Answers POST <VERTEX_PATH>/chat/completions with `answer`; anything else is a 404.

    `flaky` makes the first prompt it sees answer with no content (a reasoning model out of tokens):
    "once" fails only its first request, "always" fails it on every attempt."""

    def __init__(self, answer, flaky=None):
        self.answer = answer
        self.flaky = flaky
        self.first_prompt = None
        self.first_failed = False
        self.hits = 0
        self.models = set()
        self.auth_headers = set()
        self.bodies = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path != f"{VERTEX_PATH}/chat/completions":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                request = json.loads(body)
                outer.hits += 1
                outer.models.add(request.get("model"))
                outer.auth_headers.add(self.headers.get("Authorization"))
                outer.bodies.append(request)
                prompt = json.dumps(request.get("messages"))
                if outer.first_prompt is None:
                    outer.first_prompt = prompt
                bad = outer.flaky and prompt == outer.first_prompt and (
                    outer.flaky == "always" or not outer.first_failed)
                if bad:
                    outer.first_failed = True
                payload = json.dumps({
                    "id": "stub", "object": "chat.completion", "created": 0,
                    "model": request.get("model"),
                    "choices": [{"index": 0, "finish_reason": "length" if bad else "stop",
                                 "message": {"role": "assistant",
                                             "content": None if bad else outer.answer}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}{VERTEX_PATH}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def shutdown(self):
        self.server.shutdown()


def _run(stub, tmp_path, *extra, cache=True):
    env = dict(os.environ, OPENAI_BASE_URL=stub.base_url, OPENAI_API_KEY="ya29.test-token",
               OPENAI_MODEL=MODEL)
    if cache:
        env["CACHE_DIR"] = str(tmp_path / "cache")
    else:
        env.pop("CACHE_DIR", None)
    return subprocess.run(
        [sys.executable, "-m", "autojudge_base.cli", "run",
         "--workflow", str(WORKFLOW),
         "--rag-responses", str(KIDDIE_RESPONSES),
         "--rag-topics", str(KIDDIE_TOPICS),
         "--limit-topics", "1",
         "--out-dir", str(tmp_path / "out"), *extra],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=300,
    )


def _eval_rows(tmp_path):
    (eval_file,) = (tmp_path / "out").glob("*.eval.txt")
    return [line.split() for line in eval_file.read_text().splitlines() if line.strip()]


def test_run_hits_vertex_chat_completions_url_with_bearer_token(tmp_path):
    stub = _StubVertex('{"relevance": 3, "usefulness": 2}')
    try:
        proc = _run(stub, tmp_path)
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert stub.hits > 0
    assert stub.models == {MODEL}
    assert stub.auth_headers == {"Bearer ya29.test-token"}
    rows = _eval_rows(tmp_path)
    per_topic = {m: float(v) for _, topic, m, v in rows if topic != "all"}
    assert per_topic["GPT_RELEVANCE"] == 1.0
    assert per_topic["GPT_USEFULNESS"] == pytest.approx(2 / 3)
    assert per_topic["GPT_OVERALL"] == pytest.approx(0.6 * 1.0 + 0.4 * 2 / 3)


def test_optional_request_parameters_are_sent_only_when_set(tmp_path):
    stub = _StubVertex('{"relevance": 1, "usefulness": 1}')
    try:
        assert _run(stub, tmp_path / "a", cache=False).returncode == 0
        plain = stub.bodies[0]
        stub.bodies.clear()
        assert _run(stub, tmp_path / "b", "-J", "reasoning_effort=high", "-J", "json_mode=true",
                    cache=False).returncode == 0
        tuned = stub.bodies[0]
    finally:
        stub.shutdown()
    assert "reasoning_effort" not in plain and "response_format" not in plain
    assert tuned["reasoning_effort"] == "high"
    assert tuned["response_format"] == {"type": "json_object"}


def test_second_run_is_served_from_the_cache(tmp_path):
    stub = _StubVertex('{"relevance": 2, "usefulness": 2}')
    try:
        assert _run(stub, tmp_path).returncode == 0
        first = stub.hits
        assert first > 0
        assert _run(stub, tmp_path).returncode == 0
    finally:
        stub.shutdown()
    assert stub.hits == first


def test_unparseable_answers_fail_loudly_without_echoing_them(tmp_path):
    secret = "SECRET-MODEL-OUTPUT"
    stub = _StubVertex(f"I refuse to grade. {secret}")
    try:
        proc = _run(stub, tmp_path)
    finally:
        stub.shutdown()
    assert proc.returncode != 0
    assert "UnparseableAnswer" in proc.stderr + proc.stdout
    assert secret not in proc.stderr + proc.stdout


def test_a_one_off_unparseable_answer_is_retried_and_the_run_completes(tmp_path):
    stub = _StubVertex('{"relevance": 3, "usefulness": 3}', flaky="once")
    try:
        proc = _run(stub, tmp_path)
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "no valid grades" not in proc.stderr
    rows = [(t, float(v)) for _, t, m, v in _eval_rows(tmp_path) if m == "GPT_OVERALL"]
    assert rows and all(v == 1.0 for _, v in rows)


def test_a_persistently_unparseable_answer_is_scored_zero_and_reported(tmp_path):
    secret = "SECRET-MODEL-OUTPUT"
    stub = _StubVertex(f'{{"relevance": 3, "usefulness": 3, "note": "{secret}"}}', flaky="always")
    try:
        proc = _run(stub, tmp_path, "-J", "max_failure_fraction=0.5")
    finally:
        stub.shutdown()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "1 of" in proc.stderr and "UnparseableAnswer(finish_reason=length)" in proc.stderr
    assert secret not in proc.stderr + proc.stdout
    per_response = [float(v) for _, t, m, v in _eval_rows(tmp_path)
                    if m == "GPT_OVERALL" and t != "all"]
    assert 0.0 in per_response and 1.0 in per_response


def test_zero_failure_fraction_restores_fail_fast(tmp_path):
    stub = _StubVertex('{"relevance": 3, "usefulness": 3}', flaky="always")
    try:
        proc = _run(stub, tmp_path, "-J", "max_failure_fraction=0")
    finally:
        stub.shutdown()
    assert proc.returncode != 0
    assert "UnparseableAnswer" in proc.stderr + proc.stdout


# ---- opt-in trace (trace_dir) -----------------------------------------------------------------


def test_trace_records_request_and_raw_completion_without_changing_scores(tmp_path):
    stub = _StubVertex('{"relevance": 3, "usefulness": 2}')
    trace_dir = tmp_path / "trace"
    try:
        assert _run(stub, tmp_path / "plain").returncode == 0
        assert _run(stub, tmp_path / "traced", "-J", f"trace_dir={trace_dir}",
                    cache=False).returncode == 0
    finally:
        stub.shutdown()
    assert not list((tmp_path / "plain").rglob("*.trace.jsonl"))
    assert _eval_rows(tmp_path / "plain") == _eval_rows(tmp_path / "traced")
    lines = (trace_dir / "gpt_judge.trace.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    called = [r for r in records if r["note"] is None]
    assert called
    for r in called:
        assert r["request"]["model"] == MODEL
        assert r["request"]["messages"][0]["role"] == "system"
        assert r["raw"]["choices"][0]["message"]["content"] == '{"relevance": 3, "usefulness": 2}'
        assert r["parsed"] == {"relevance": 3, "usefulness": 2}
        assert r["cache_hit"] is False and r["failure"] is None


def test_the_cache_keeps_the_raw_completion_for_later_cache_hits(tmp_path):
    stub = _StubVertex('{"relevance": 1, "usefulness": 2}')
    try:
        assert _run(stub, tmp_path).returncode == 0
        hits = stub.hits
        (tmp_path / "out").rename(tmp_path / "out1")
        assert _run(stub, tmp_path, "-J", f"trace_dir={tmp_path / 'trace'}").returncode == 0
    finally:
        stub.shutdown()
    assert stub.hits == hits
    records = [json.loads(line) for line in
               (tmp_path / "trace" / "gpt_judge.trace.jsonl").read_text().splitlines()]
    called = [r for r in records if r["note"] is None]
    assert called and all(r["cache_hit"] for r in called)
    for r in called:
        assert r["raw"]["choices"][0]["message"]["content"] == '{"relevance": 1, "usefulness": 2}'
        assert (tmp_path / "cache" / "gpt_judge" / f"{r['cache_key']}.raw.json").is_file()
