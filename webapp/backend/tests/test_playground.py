"""Judge Playground backend: window sampling, CLI-identical leaderboards, and the job API.

Uses kiddie (synthetic) and generated data only, and a local stub of Jev, so it needs no
credentials and never touches restricted evaluation data.

    python -m pytest webapp/backend/tests -v
"""

import asyncio
import json
import subprocess
import time
from dataclasses import replace

import pytest

from tests.test_jev_judge import (  # repo test helpers
    _kiddie_topic_ids,
    _StubJev,
    _write_bank,
)
from webapp.backend import datasets as ds
from webapp.backend import jobs, pipeline

REPO = ds.REPO


# ---- sampling ---------------------------------------------------------------------------------


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """A generated 'restricted' dataset: 14 topic lines (t01 listed twice) and 15 runs. Every run
    answers every topic except t02 (answered by only 5 runs) and t05 (by none)."""
    topics = tmp_path / "topics.jsonl"
    ids = ["t01", "t02", "t01"] + [f"t{i:02d}" for i in range(3, 14)]
    topics.write_text("".join(json.dumps({"request_id": t, "title": f"Title {t}"}) + "\n"
                              for t in ids))
    runs = tmp_path / "runs"
    runs.mkdir()
    for n in range(15):
        r = f"r{n:02d}"
        answered = [t for t in sorted(set(ids)) if t != "t05" and (t != "t02" or n < 5)]
        (runs / r).write_text("".join(json.dumps({
            "metadata": {"team_id": "x", "run_id": r, "topic_id": t},
            "responses": [{"text": f"{r} says something about {t}.", "citations": []}],
        }) + "\n" for t in answered))
    info = ds.DatasetInfo("synthetic", True, runs, topics, windowed=True)
    monkeypatch.setattr(ds, "get_dataset", lambda name: info)
    ds._pool.cache_clear()
    yield info
    ds._pool.cache_clear()


def test_window_is_the_first_ten_topic_lines_in_file_order(synthetic):
    window = [t.request_id for t in ds.window_topics(synthetic)]
    # 10 lines, one of them a repeat of t01 -> 9 topics, never t10..t13
    assert window == ["t01", "t02"] + [f"t{i:02d}" for i in range(3, 10)]


def test_a_sample_is_one_window_topic_answered_by_ten_distinct_runs(synthetic):
    a = ds.draw("synthetic", seed=7)
    assert not a.short and a.topic in a.window
    assert a.topic_title == f"Title {a.topic}"
    assert len(a.entries) == ds.SAMPLE_SIZE
    assert {e.topic_id for e in a.entries} == {a.topic}
    assert len({e.run_id for e in a.entries}) == ds.SAMPLE_SIZE
    b = ds.draw("synthetic", seed=7)
    assert (b.topic, [e.run_id for e in b.entries]) == (a.topic, [e.run_id for e in a.entries])


def test_topics_with_fewer_than_ten_runs_are_never_picked(synthetic):
    picked = {ds.draw("synthetic", seed=s).topic for s in range(1, 200)}
    assert picked == {"t01"} | {f"t{i:02d}" for i in (3, 4, 6, 7, 8, 9)}   # not t02, t05
    assert ds.dataset_stats("synthetic")["full_topics"] == 7


def test_inputs_are_verbatim_lines_and_the_one_topic(synthetic, tmp_path):
    sample = ds.draw("synthetic", seed=3)
    responses_dir, topics_file = ds.write_inputs(sample, tmp_path / "input")
    lines = (responses_dir / "sample.jsonl").read_text().splitlines()
    assert len(lines) == ds.SAMPLE_SIZE
    source = {line for f in (synthetic.responses).iterdir() for line in f.read_text().splitlines()}
    assert set(lines) <= source
    topic_ids = [json.loads(line)["request_id"] for line in topics_file.read_text().splitlines()]
    assert topic_ids == [sample.topic]


def test_kiddie_has_no_ten_run_topic_so_every_run_is_judged():
    kiddie = ds.get_dataset("kiddie")
    assert kiddie.available and not kiddie.windowed
    assert ds.dataset_stats("kiddie") == {"window_topics": 5, "runs": 4, "pool_size": 20,
                                          "full_topics": 0}
    sample = ds.draw("kiddie", seed=4)
    assert sample.short and len(sample.entries) == 4
    assert {e.topic_id for e in sample.entries} == {sample.topic}


# ---- pipelines --------------------------------------------------------------------------------


@pytest.fixture
def stub_jev(tmp_path, monkeypatch):
    stub = _StubJev()
    monkeypatch.setenv("TYPESAFE_BASE_URL", f"http://127.0.0.1:{stub.port}")
    monkeypatch.setenv("TYPESAFE_API_KEY", "jev-key")
    monkeypatch.setattr(pipeline, "ENV_FILE", tmp_path / "no.env")
    bank = tmp_path / "bank.nuggets.jsonl"
    _write_bank(bank, _kiddie_topic_ids(), per_topic=3)
    jev = pipeline.JUDGES["jev"]
    pipes = tuple(replace(p, nugget_banks=bank) if p.nugget_banks else p for p in jev.pipelines)
    monkeypatch.setitem(pipeline.JUDGES, "jev", replace(jev, pipelines=pipes))
    monkeypatch.setitem(jobs.JUDGES, "jev", replace(jev, pipelines=pipes))
    monkeypatch.setattr(jobs, "RUNS_DIR", tmp_path / "runs")
    yield stub
    stub.shutdown()


def test_pipeline_leaderboard_is_identical_to_a_plain_cli_run(stub_jev, tmp_path):
    judge = pipeline.JUDGES["jev"]
    sample = ds.draw("kiddie", seed=11)
    responses_dir, topics_file = ds.write_inputs(sample, tmp_path / "input")
    seen = []

    async def progress(done, total):
        seen.append((done, total))

    async def go(p):
        env = await pipeline.judge_env(judge, None)
        await pipeline.run_pipeline(judge, p, responses_dir, topics_file, tmp_path / p.key, env,
                                    progress, verbose_errors=True)

    for p in judge.pipelines:
        asyncio.run(go(p))
        # the same inputs through `auto-judge run`, without the trace
        cmd = pipeline.command(judge, p, responses_dir, topics_file, tmp_path / f"cli-{p.key}")
        cmd = cmd[:cmd.index("-J")] + cmd[cmd.index("-J") + 2:]
        env = asyncio.run(pipeline.judge_env(judge, None))
        proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr[-2000:]
        (app_eval,) = (tmp_path / p.key).glob("*.eval.txt")
        (cli_eval,) = (tmp_path / f"cli-{p.key}").glob("*.eval.txt")
        assert app_eval.name == cli_eval.name == f"{p.variant}.eval.txt"
        assert app_eval.read_text() == cli_eval.read_text()
        trace = (tmp_path / p.key / "trace" / "jev.trace.jsonl").read_text().splitlines()
        assert len(trace) == len(sample.entries)
    assert seen and seen[-1][0] == seen[-1][1]


def test_jev_never_sees_the_gpt_model_or_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "openai/gpt-oss-120b-maas")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    env = asyncio.run(pipeline.judge_env(pipeline.JUDGES["jev"], None))
    assert "OPENAI_MODEL" not in env and "OPENAI_BASE_URL" not in env and "CACHE_DIR" not in env


def test_failure_summary_hides_messages_outside_kiddie():
    tail = ["Traceback (most recent call last):", "RuntimeError: 3 of 10 Jev calls failed"]
    assert pipeline.failure_summary(tail, verbose=False) == "RuntimeError"
    assert "3 of 10" in pipeline.failure_summary(tail, verbose=True)


# ---- API --------------------------------------------------------------------------------------


def test_api_runs_a_jev_job_end_to_end(stub_jev):
    from fastapi.testclient import TestClient

    from webapp.backend.api import app

    with TestClient(app) as client:
        judges = {j["key"]: j for j in client.get("/api/judges").json()}
        assert judges["jev"]["available"]
        assert [p["key"] for p in judges["jev"]["pipelines"]] == ["base", "pooled"]
        assert [p["key"] for p in judges["gpt-oss-120b"]["pipelines"]] == ["base"]
        names = {d["name"]: d for d in client.get("/api/datasets").json()}
        assert names["kiddie"]["available"] and names["kiddie"]["window"] is None

        job = client.post("/api/jobs", json={"judge": "jev", "dataset": "kiddie", "seed": 5}).json()
        events = client.get(f"/api/jobs/{job['id']}/events").text   # streams until "finished"
        assert "event: sampled" in events and "event: finished" in events
        deadline = time.time() + 60
        while (res := client.get(f"/api/jobs/{job['id']}").json())["status"] == "running":
            assert time.time() < deadline
            time.sleep(0.2)

    assert res["status"] == "done", res["error"]
    assert res["seed"] == 5 and res["short"] and len(res["samples"]) == 4   # kiddie: 4 runs
    assert {x["topic_id"] for x in res["samples"]} == {res["topic"]}
    assert res["topic_title"] == res["samples"][0]["topic"]["title"]
    for key in ("base", "pooled"):
        board = res["results"][key]["leaderboard"]
        assert board["file"] == ("base" if key == "base" else "nuggets") + ".eval.txt"
        assert {r["measure"] for r in board["rows"]} >= {"JEV_OVERALL", "JEV_COVERAGE"}
        assert any(r["topic_id"] == "all" for r in board["rows"])
        # one topic, every run answered it: no 0.0 fillers for unsampled pairs
        assert {(r["run_id"], r["topic_id"]) for r in board["rows"] if r["topic_id"] != "all"} \
            == {(x["run_id"], x["topic_id"]) for x in res["samples"]}
        assert len([t for t in res["results"][key]["trace"] if t["raw"]]) == 4
    # pooled asked nugget questions, base asked request-sentence questions
    pooled_q = res["results"]["pooled"]["trace"][0]["request"]["questions"]
    assert any("nugget_question" in json.dumps(q) for q in pooled_q.values())


def test_api_rejects_unknown_and_unconfigured(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from webapp.backend.api import app

    monkeypatch.setattr(pipeline, "ENV_FILE", tmp_path / "no.env")
    for name in ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(app) as client:
        assert client.post("/api/jobs", json={"judge": "nope", "dataset": "kiddie"}).status_code == 404
        r = client.post("/api/jobs", json={"judge": "gpt-oss-120b", "dataset": "kiddie"})
        assert r.status_code == 400 and "OPENAI_BASE_URL" in r.json()["detail"]


def _run_job(client, **body):
    job = client.post("/api/jobs", json=body).json()
    client.get(f"/api/jobs/{job['id']}/events")          # streams until "finished"
    return client.get(f"/api/jobs/{job['id']}").json()


def test_a_repeated_sample_is_served_from_the_cache_with_its_raw_answer(stub_jev):
    from fastapi.testclient import TestClient

    from webapp.backend.api import app

    with TestClient(app) as client:
        first = _run_job(client, judge="jev", dataset="kiddie", seed=9)   # use_cache defaults on
        hits = stub_jev.hits
        second = _run_job(client, judge="jev", dataset="kiddie", seed=9)

    assert first["use_cache"] and first["status"] == "done" and second["status"] == "done"
    assert stub_jev.hits == hits, "the repeat made model calls"
    for key in ("base", "pooled"):
        assert second["results"][key]["leaderboard"]["rows"] == first["results"][key]["leaderboard"]["rows"]
        called = [t for t in second["results"][key]["trace"] if t["note"] is None]
        assert called and all(t["cache_hit"] and t["raw"] for t in called)
        fresh = {t["cache_key"]: t["raw"] for t in first["results"][key]["trace"] if t["raw"]}
        assert all(t["raw"] == fresh[t["cache_key"]] for t in called)


def test_without_the_cache_every_call_is_fresh_and_nothing_is_kept(stub_jev):
    from fastapi.testclient import TestClient

    from webapp.backend.api import app

    with TestClient(app) as client:
        res = _run_job(client, judge="jev", dataset="kiddie", seed=9, use_cache=False)
    assert res["status"] == "done"
    assert all(t["cache_hit"] is False for t in res["results"]["base"]["trace"] if t["note"] is None)
    assert not jobs.cache_dir().exists()
