# GptJudge

A leaderboard-only judge that grades every response with a GPT model behind any OpenAI-compatible
chat-completions endpoint. One call per response returns two 0-3 grades, **relevance** and
**usefulness**; the leaderboard holds both scaled to 0.0-1.0 plus their weighted mean
(`GPT_RELEVANCE`, `GPT_USEFULNESS`, `GPT_OVERALL`). Empty reports and runs that skipped a topic
score 0.0.

The endpoint comes only from `OPENAI_BASE_URL`, `OPENAI_MODEL` and `OPENAI_API_KEY` (via
`llm_config`), so the same code runs against Vertex AI locally and the organizers' endpoint on TIRA.
Answers are cached under `$CACHE_DIR/gpt_judge/`, keyed on model, prompt and sampling parameters
but not the endpoint, so a re-run (or a TIRA re-execution) replays without a live endpoint.

## Vertex AI Model Garden (OpenAI gpt-oss)

The GPT models in Model Garden are OpenAI's open-weight `gpt-oss`, served as a managed API (MaaS)
with Vertex AI's OpenAI-compatible Chat Completions endpoint. Values below are from the Google
Cloud docs, checked 2026-10-14:

| Variable | Value |
| --- | --- |
| `OPENAI_BASE_URL` | `https://aiplatform.googleapis.com/v1/projects/$PROJECT_ID/locations/global/endpoints/openapi` (a regional host works too: `https://$LOCATION-aiplatform.googleapis.com/v1/projects/$PROJECT_ID/locations/$LOCATION/endpoints/openapi`) |
| `OPENAI_MODEL` | `openai/gpt-oss-120b-maas` (the doc's model ID is `gpt-oss-120b-maas`; the endpoint takes it with the `openai/` publisher prefix) |
| `OPENAI_API_KEY` | an OAuth access token: `$(gcloud auth print-access-token)` |

```bash
export OPENAI_BASE_URL="https://aiplatform.googleapis.com/v1/projects/$PROJECT_ID/locations/global/endpoints/openapi"
export OPENAI_MODEL="openai/gpt-oss-120b-maas"
export OPENAI_API_KEY="$(gcloud auth print-access-token)"
export CACHE_DIR=./cache

auto-judge run --workflow judges/gpt_judge/workflow.yml \
    --rag-responses data/kiddie/runs/repgen/ \
    --rag-topics data/kiddie/topics/kiddie-topics.jsonl \
    --out-dir ./output-kiddie/
```

Things to know:

- **Tokens expire after 1 hour.** A long run can hit `AuthenticationError`; the judge then stops and
  names it. Answers already received are cached, so refresh `OPENAI_API_KEY` and re-run to resume.
- **A few unparseable answers do not stop the run.** An answer with no valid grades is asked once
  more; if it still has none it scores 0.0 like an empty report, and stderr lists its run, topic and
  the reason (`UnparseableAnswer(finish_reason=length)` means the model ran out of `max_tokens`).
  The run stops only when more than `max_failure_fraction` (default 5%) of the calls fail, or on an
  authentication error. Set it to 0 to fail on the first failure.
- **gpt-oss reasons before answering**, and the reasoning tokens count against `max_tokens`. If
  you see `UnparseableAnswer`, raise `max_tokens` (default 4096).
- The Vertex model page lists thinking controls as unsupported for this MaaS model, so
  `reasoning_effort` is off by default and sent only when set. `json_mode` (`response_format`) is
  likewise opt-in; Vertex lists structured output as supported.
- Needs the Vertex AI API enabled and a role with `aiplatform.endpoints.predict` on the project.

## Settings

All in `workflow.yml` under `judge_settings` (override one-off with `-J key=value`):
`w_relevance`, `w_usefulness`, `temperature`, `max_tokens`, `reasoning_effort`, `json_mode`,
`max_concurrency`, `max_retries`, `timeout_s`, `max_response_chars`, `max_failure_fraction`. Variants: `base`,
`relevance-only`, `high-effort`.
