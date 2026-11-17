# Judge Playground

A local web app for watching the judges work. Pick a judge model and a dataset, choose **Judge**,
and the app draws 10 random responses and runs them through the real judge pipelines. It then shows
the leaderboard, each response with its topic, and for every pipeline the scores, the request sent to
the model and the model's raw answer.

| Judge | Pipelines |
|---|---|
| Jev | `base` (coverage per request sentence) and `pooled` (the `nuggets` variant with `pooled.nuggets.jsonl`) |
| gpt-oss-120b | `base` only. GptJudge has no coverage dimension, so it has no pooled pipeline. |

## What runs

Each pipeline is a plain `auto-judge run --workflow judges/<judge>/workflow.yml --variant <v>` over
the job's sampled responses and their topics. The leaderboard shown is the judge's own `*.eval.txt`,
row for row; the app does no aggregation of its own. A run that has no response for one of the
sampled topics gets 0.0 for it, exactly as in any AutoJudge run. The table labels those rows.

The only addition is `-J trace_dir=...`, an opt-in judge setting (`judges/_trace.py`). It records
each request and raw model answer, and changes nothing that is sent, scored or cached. It is off by
default, so submissions are unaffected.

## Sampling window

On every dataset except `kiddie`, samples come only from the topics on the **first 10 lines of the
dataset's topics file**, in that file's order. That is the data-handling policy's window. kiddie is
synthetic, so every topic can be sampled. The seed is shown, and you can type it back in to replay
the same sample.

## Run it

From the repository root:

```bash
uv pip install -e '.[all,webapp]'
```

```bash
cd webapp/frontend && npm ci && npm run build && cd ../..
```

```bash
uvicorn webapp.backend.api:app --port 8765
```

Open http://localhost:8765. For frontend development, run `npm run dev` in `webapp/frontend`
(port 5173). It proxies `/api` to port 8765.

## Credentials

Set these in your shell or in `webapp/.env` (gitignored; `KEY=value` lines), then restart the
server:

| Judge | Variables |
|---|---|
| Jev | `TYPESAFE_API_KEY` (optionally `TYPESAFE_BASE_URL`) |
| gpt-oss-120b | `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY`. On Vertex AI, `OPENAI_API_KEY` can be left out: the server then runs `gcloud auth print-access-token` for each job. |

Jev runs never see the `OPENAI_*` variables, so a GPT model name is never sent to Jev.

## Job folders

Each job is written to `webapp/.runs/<job id>/` (gitignored). The folder holds `input/` (the
sampled responses and topics, verbatim) and one folder per pipeline with the runner's normal outputs,
`trace/` and `run.log`.

**Reuse cached answers** is on by default. All jobs share one prompt cache in
`webapp/.runs/_cache`, so a response judged before costs no model call. Under `jev/` and
`gpt_judge/`, beside each cached answer `<key>.json`, the judges also keep the model's full response as
`<key>.raw.json`, so a cache hit still shows its raw answer. That is the judges' own cache format, so
`auto-judge run` with `CACHE_DIR` keeps raw answers too. Turn reuse off to force fresh calls; those
are not cached.

Job folders and traces contain response text. Treat them like the dataset they came from.

## Tests

```bash
python -m pytest webapp/backend/tests -v
```

The tests use kiddie, generated data and a local Jev stub, so they need no credentials.
