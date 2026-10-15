"""Rubric for JevJudge: how relevant and useful a response is to the request that prompted it.

Jev answers narrow typed questions about a `state`; it does not write text and is unreliable at
arithmetic. So the rubric is a set of single-dimension questions, and everything numeric
(splitting the request into needs, normalising, weighting) happens here, in code.

Per (request, response) pair, one Jev call asks:
  - relevance:  a Score on how directly the response answers what the request asks for
  - usefulness: a Score on how much specific, substantive information the response gives
  - need_<i>:   one Noul per sentence of the request's problem statement ("is this part addressed?")
"""

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from typesafe_sdk import Noul, NoulCriteria, Score

# Levels describe situations, not degrees: Jev sees each level's text and nothing else.
RELEVANCE_LEVELS: Sequence[str] = (
    "`response` is not about what `request` asks for, or it declines to answer",
    "`response` is on a related subject but does not answer what `request` asks; it is mostly "
    "general background or tangents",
    "`response` answers some of what `request` asks, but important parts of the request are "
    "missing or only mentioned briefly",
    "`response` directly answers what `request` asks and stays on the subjects the request names",
)

USEFULNESS_LEVELS: Sequence[str] = (
    "`response` gives no substantive information: it is empty, vague or repetitive filler",
    "`response` gives only generic statements, with no specific facts, names, dates, mechanisms "
    "or examples",
    "`response` gives some specific facts, examples or explanations, mixed with generic statements",
    "`response` is mostly specific, concrete information: facts, names, dates, mechanisms or "
    "examples that the requester could use directly",
)

WEIGHT_KEYS = ("relevance", "usefulness", "coverage")

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def split_needs(text: str, max_needs: int) -> List[str]:
    """Split a problem statement into sentences; each becomes one coverage question."""
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY.split(text.strip()) if s.strip()]
    return sentences[:max_needs]


def request_needs(problem_statement: Optional[str], title: Optional[str],
                  background: Optional[str], max_needs: int) -> List[str]:
    """Needs to check coverage of, falling back to the title or background when the topic has
    no problem statement (the topics files disagree on which fields are filled)."""
    for text in (problem_statement, title, background):
        needs = split_needs(text or "", max_needs)
        if needs:
            return needs
    return []


def build_state(title: Optional[str], background: Optional[str],
                problem_statement: Optional[str], response_text: str) -> Dict[str, Any]:
    """Jev reads named fields best, and the questions refer to them by name in backticks."""
    request = {k: v for k, v in (("title", title), ("background", background),
                                 ("problem_statement", problem_statement)) if v}
    return {"request": request, "response": response_text}


def _score_questions() -> Dict[str, Any]:
    return {
        "relevance": Score(
            instructions="How directly does `response` answer what `request` asks for?",
            criteria=list(RELEVANCE_LEVELS),
        ),
        "usefulness": Score(
            instructions="How much specific, substantive information does `response` give about "
                         "the subjects in `request`?",
            criteria=list(USEFULNESS_LEVELS),
        ),
    }


def build_questions(needs: Sequence[str]) -> Dict[str, Any]:
    questions = _score_questions()
    for i, need in enumerate(needs):
        questions[f"need_{i}"] = Noul(
            instructions={
                "need": need,
                "question": "Does `response` give information that addresses `need`?",
            },
            criteria=NoulCriteria(
                true="`response` states concrete information that addresses `need`",
                false="`response` does not mention `need`, or touches on it only in passing "
                      "without giving information",
            ),
        )
    return questions


# A nugget as the rubric sees it: (question or claim text, accepted answers, is_claim)
Nugget = Tuple[str, Sequence[str], bool]


def nugget_question(text: str, accepted_answers: Sequence[str], is_claim: bool) -> Noul:
    """One yes/no question for one nugget. The answers (or claim) go in named fields that the
    question refers to, so Jev checks the response against the nugget and nothing else."""
    if is_claim:
        return Noul(
            instructions={"nugget_claim": text,
                          "question": "Does `response` state `nugget_claim`?"},
            criteria=NoulCriteria(
                true="`response` states `nugget_claim`, in the same or other words",
                false="`response` does not state `nugget_claim`, or says something different",
            ),
        )
    if accepted_answers:
        return Noul(
            instructions={"nugget_question": text, "accepted_answers": list(accepted_answers),
                          "question": "Does `response` answer `nugget_question` with one of "
                                      "`accepted_answers`?"},
            criteria=NoulCriteria(
                true="`response` gives one of `accepted_answers` as the answer to `nugget_question`",
                false="`response` does not answer `nugget_question`, or gives a different answer",
            ),
        )
    return Noul(
        instructions={"nugget_question": text,
                      "question": "Does `response` answer `nugget_question`?"},
        criteria=NoulCriteria(
            true="`response` gives a concrete answer to `nugget_question`",
            false="`response` does not answer `nugget_question`",
        ),
    )


def build_nugget_questions(nuggets: Sequence[Nugget]) -> Dict[str, Any]:
    """Like build_questions, but coverage is asked per nugget instead of per request sentence.
    Nugget questions keep the `need_<i>` ids, so reading the answers back and `combine` are
    unchanged."""
    questions = _score_questions()
    for i, (text, answers, is_claim) in enumerate(nuggets):
        questions[f"need_{i}"] = nugget_question(text, answers, is_claim)
    return questions


def combine(raw: Mapping[str, Any], weights: Mapping[str, float]) -> Dict[str, float]:
    """Turn raw Jev answers into 0-1 measures. `raw` holds 'relevance' and 'usefulness' scores
    (level positions) and 'needs', the list of Noul probabilities."""
    relevance = _unit(raw["relevance"] / (len(RELEVANCE_LEVELS) - 1))
    usefulness = _unit(raw["usefulness"] / (len(USEFULNESS_LEVELS) - 1))
    needs: Sequence[float] = raw["needs"]
    coverage = _unit(sum(needs) / len(needs)) if needs else 0.0

    parts = {"relevance": relevance, "usefulness": usefulness, "coverage": coverage}
    total = sum(weights[k] for k in WEIGHT_KEYS)
    overall = sum(weights[k] * parts[k] for k in WEIGHT_KEYS) / total
    return {"JEV_RELEVANCE": relevance, "JEV_USEFULNESS": usefulness,
            "JEV_COVERAGE": coverage, "JEV_OVERALL": overall}


def empty_measures() -> Dict[str, float]:
    """An empty report is the bottom grade on every measure."""
    return {"JEV_RELEVANCE": 0.0, "JEV_USEFULNESS": 0.0, "JEV_COVERAGE": 0.0, "JEV_OVERALL": 0.0}


def _unit(x: float) -> float:
    return max(0.0, min(1.0, x))
