"""Judges the playground offers, and how one pipeline is run.

Each pipeline is a plain `auto-judge run --workflow <workflow.yml> --variant <v>` subprocess over the
job's sampled responses and topics, so its leaderboard and *.eval.txt are exactly what the CLI (and
TIRA) produce. The only extra is `-J trace_dir=...`, the judges' opt-in trace of each request and
raw model answer; it changes nothing that is sent, scored or cached.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from .datasets import REPO

ENV_FILE = REPO / "webapp" / ".env"
POOLED_BANK = REPO / "pooled.nuggets.jsonl"
VERTEX_HOST = "aiplatform.googleapis.com"


@dataclass(frozen=True)
class Pipeline:
    key: str          # "base" | "pooled"
    label: str
    variant: str      # workflow.yml variant
    nugget_banks: Path | None = None


@dataclass(frozen=True)
class JudgeDef:
    key: str
    label: str
    model_hint: str
    workflow: Path
    trace_name: str             # <trace_dir>/<trace_name>.trace.jsonl
    progress_desc: str          # the judge's tqdm description
    pipelines: tuple[Pipeline, ...]
    note: str | None = None


JUDGES: dict[str, JudgeDef] = {
    "jev": JudgeDef(
        key="jev", label="Jev", model_hint="TypeSafe Jev (jev-latest)",
        workflow=REPO / "judges/jev_judge/workflow.yml", trace_name="jev", progress_desc="Jev",
        pipelines=(
            Pipeline("base", "Base: coverage per request sentence", "base"),
            Pipeline("pooled", "Pooled: coverage per pooled nugget", "nuggets", POOLED_BANK),
        ),
    ),
    "gpt-oss-120b": JudgeDef(
        key="gpt-oss-120b", label="gpt-oss-120b", model_hint="openai/gpt-oss-120b-maas on Vertex AI",
        workflow=REPO / "judges/gpt_judge/workflow.yml", trace_name="gpt_judge",
        progress_desc="GPT judge",
        pipelines=(Pipeline("base", "Base: relevance + usefulness rubric", "base"),),
        note="gpt-oss-120b grades relevance and usefulness only. It has no coverage dimension, "
             "so there is no pooled-nugget pipeline for it.",
    ),
}


def load_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """KEY=VALUE lines from webapp/.env (optional). Values are never logged."""
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        env[key] = value.strip().strip('"').strip("'")
    return env


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(load_env_file())
    env.pop("CACHE_DIR", None)
    env.pop("LLM_CACHE_DIR", None)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def availability(judge: JudgeDef) -> tuple[bool, list[str]]:
    """Whether the judge's credentials are configured, and what is missing (names only)."""
    env = _base_env()
    missing: list[str] = []
    if judge.key == "jev":
        if not env.get("TYPESAFE_API_KEY"):
            missing.append("TYPESAFE_API_KEY")
    else:
        for name in ("OPENAI_BASE_URL", "OPENAI_MODEL"):
            if not env.get(name):
                missing.append(name)
        vertex = VERTEX_HOST in env.get("OPENAI_BASE_URL", "")
        if not env.get("OPENAI_API_KEY") and not (vertex and shutil.which("gcloud")):
            missing.append("OPENAI_API_KEY (or gcloud login, for Vertex AI)")
    for p in judge.pipelines:
        if p.nugget_banks is not None and not p.nugget_banks.is_file():
            missing.append(f"{p.nugget_banks.name} (pooled nugget bank)")
    return not missing, missing


async def judge_env(judge: JudgeDef, cache_dir: Path | None) -> dict[str, str]:
    """The subprocess environment for one judge."""
    env = _base_env()
    if cache_dir is not None:
        env["CACHE_DIR"] = str(cache_dir)
    if judge.key == "jev":
        # Jev reads TYPESAFE_*; a GPT OPENAI_MODEL would otherwise be sent to Jev as its model name
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
            env.pop(name, None)
    elif not env.get("OPENAI_API_KEY") and VERTEX_HOST in env.get("OPENAI_BASE_URL", ""):
        # Vertex AI takes a short-lived OAuth token as the key (judges/gpt_judge/README.md)
        proc = await asyncio.create_subprocess_exec(
            "gcloud", "auth", "print-access-token",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await proc.communicate()
        if proc.returncode != 0 or not out.strip():
            raise RuntimeError("could not get a Vertex AI token from `gcloud auth print-access-token`")
        env["OPENAI_API_KEY"] = out.decode().strip()
    return env


def command(judge: JudgeDef, pipeline: Pipeline, responses_dir: Path, topics_file: Path,
            out_dir: Path) -> list[str]:
    cmd = [sys.executable, "-m", "autojudge_base.cli", "run",
           "--workflow", str(judge.workflow), "--variant", pipeline.variant,
           "--rag-responses", str(responses_dir), "--rag-topics", str(topics_file),
           "--out-dir", str(out_dir), "-J", f"trace_dir={out_dir / 'trace'}"]
    if pipeline.nugget_banks is not None:
        cmd += ["--nugget-banks", str(pipeline.nugget_banks)]
    return cmd


_PROGRESS = re.compile(r"(\d+)/(\d+)")
_EXC_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit))\b(:?)(.*)$")


def failure_summary(log_tail: list[str], verbose: bool) -> str:
    """The last exception line of a failed run. Outside kiddie only its type is shown: a value
    quoted in an exception message can carry restricted response text."""
    for line in reversed(log_tail):
        m = _EXC_LINE.match(line.strip())
        if m:
            return line.strip()[:500] if verbose else m.group(1)
    return "the judge run failed (see run.log in the job folder)"


async def run_pipeline(judge: JudgeDef, pipeline: Pipeline, responses_dir: Path, topics_file: Path,
                       out_dir: Path, env: dict[str, str],
                       on_progress: Callable[[int, int], Awaitable[None]],
                       verbose_errors: bool) -> None:
    """Runs one pipeline to completion; raises RuntimeError with a safe summary when it fails."""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        *command(judge, pipeline, responses_dir, topics_file, out_dir),
        cwd=str(REPO), env=env, stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE)
    assert proc.stderr is not None
    tail: list[str] = []
    buf = ""
    with (out_dir / "run.log").open("w", encoding="utf-8") as log:
        while chunk := await proc.stderr.read(4096):
            text = chunk.decode("utf-8", errors="replace")
            log.write(text)
            buf += text
            *parts, buf = re.split(r"[\r\n]", buf)
            for part in parts:
                if not part.strip():
                    continue
                tail = (tail + [part])[-40:]
                if part.lstrip().startswith(judge.progress_desc + ":"):
                    m = _PROGRESS.search(part.split("|")[-1])
                    if m:
                        await on_progress(int(m.group(1)), int(m.group(2)))
    if buf.strip():
        tail.append(buf)
    if await proc.wait() != 0:
        raise RuntimeError(failure_summary(tail, verbose_errors))
