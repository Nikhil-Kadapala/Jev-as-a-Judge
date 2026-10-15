# TREMA JEV Judge

A [TREC AutoJudge](https://trec-auto-judge.cs.unh.edu/) judge that scores RAG
system responses against a rubric of **relevance**, **usefulness** and
**coverage**, using TypeSafe's [Jev](https://docs.typesafe.ai/) decision model.
It does not judge faithfulness: the cited documents are not available to the judge.

Jev does not generate text. Each rubric item is posed as a typed question
(`noul`, `score` or `choice`) about a response, and Jev returns calibrated
probabilities. The judge combines those answers in code, with explicit weights,
into the leaderboard measures.

## Approach

| Dimension | What it asks | Jev question |
|-----------|--------------|--------------|
| Relevance | How directly the response answers the request | `score` over four described levels |
| Usefulness | How much specific, substantive information the response gives | `score` over four described levels |
| Coverage | Whether each need in the request (one per sentence) is addressed | one `noul` per need |

The three are combined into `JEV_OVERALL` with weights set in `workflow.yml`. Normalising,
weighting and the handling of empty or missing reports are done in code, not by the model.

Coverage can instead be asked per nugget from a supplied nugget bank (the `nuggets`
variant), which falls back to request sentences for any topic without a bank:

```bash
auto-judge run --workflow judges/jev_judge/workflow.yml --variant nuggets \
    --nugget-banks path/to/track.nuggets.jsonl --rag-responses ... --rag-topics ...
```

The bank file must contain exactly the topics of the dataset being judged; split a pooled
file per track first (the framework's `NuggetBanks.verify` flags banks for unexpected topics).

## Running

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[all]'

# Jev credentials are supplied through the standard endpoint variables
export OPENAI_BASE_URL=...  OPENAI_API_KEY=...  OPENAI_MODEL=...

auto-judge run --workflow judges/jev_judge/workflow.yml \
    --rag-responses data/kiddie/runs/repgen/ \
    --rag-topics data/kiddie/topics/kiddie-topics.jsonl \
    --out-dir ./output-kiddie/
```

`bash run_kiddie.sh` runs the end-to-end smoke test (it uses the `naive` example
judge and needs no LLM). `python run_all_datasets.py --workflow
judges/jev_judge/workflow.yml --dataset <name>` runs one dataset from
`datasets.yml`; `--upload-tira` uploads the leaderboard as a data submission.

## Working with restricted evaluation data

Evaluation datasets are anonymised, and only the first 10 topics of a dataset's
topics file are open to inspection by developers or coding agents. The judge
itself is unrestricted: it reads every run and topic. See the
[data-handling policy](https://github.com/trec-auto-judge/.github/blob/main/profile/howto/data-policy.md).

When the judge crashes on a restricted record, do not open the record. Use
`scrub` (from `autojudge-base`):

```bash
scrub --topic 37 --run plum runs/repgen/plum      # tier 1: structure only
scrub --chars --topic 37 runs/repgen/plum         # tier 2: + lengths, punctuation
```

Tier 1 output may be committed as a fixture; tier 2 output must not be. Every
`scrub` invocation is appended to `scrub-log.jsonl` (counts, not values).

## Documentation

The [TREC AutoJudge Participant HowTo](https://github.com/trec-auto-judge/.github/blob/main/profile/howto/README.md)
is the canonical guide. This repository started from the
[auto-judge starter kit](https://github.com/trec-auto-judge/auto-judge-starter-kit)
and has dropped its example judges (`complete_example`, `naive`, `tinyjudge`).
`judges/gpt_judge/README.md` covers running the GPT judge against Vertex AI Model Garden.

## Project structure

```
trema-jev-judge/
├── pyproject.toml           # Dependencies and package config
├── run_kiddie.sh            # End-to-end smoke test on kiddie
├── run_all_datasets.py      # Batch driver: one run per dataset in datasets.yml
├── fetch_datasets.py        # Download released datasets into ./local-data/
├── datasets.yml             # Dataset registry used by run_all_datasets.py
├── judges/
│   ├── jev_judge/           # Jev relevance/usefulness/coverage judge
│   └── gpt_judge/           # GPT relevance/usefulness judge (any OpenAI-compatible endpoint)
├── data/kiddie/             # Synthetic test dataset
├── local-data/              # Fetched evaluation datasets (gitignored)
└── tests/
```

## License

MIT
