"""Measure how well a search function finds the relevant documents."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from knowledge_search.dataset import Question

LIMIT = 10
Search = Callable[[str, int], list[str]]


@dataclass(frozen=True)
class Result:
    question: Question
    recall: float
    reciprocal_rank: float


@dataclass(frozen=True)
class Summary:
    questions: int
    recall: float
    recall_low: float
    recall_high: float
    reciprocal_rank: float


def score(question: Question, found: Sequence[str]) -> Result:
    top = list(found[:LIMIT])
    recall = len(question.relevant_ids & set(top)) / len(question.relevant_ids)
    ranks = (rank for rank, id_ in enumerate(top, start=1) if id_ in question.relevant_ids)
    first = next(ranks, None)
    return Result(question, recall, 1 / first if first else 0.0)


def evaluate(questions: Sequence[Question], search: Search) -> list[Result]:
    return [score(question, search(question.text, LIMIT)) for question in questions]


def summarize(results: Sequence[Result]) -> Summary:
    """Average the scores, with a 95% bootstrap interval for recall."""
    if not results:
        raise ValueError("Cannot summarize an empty set of results.")
    recalls = np.array([result.recall for result in results])
    samples = np.random.default_rng(0).choice(recalls, size=(10_000, len(recalls)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return Summary(
        questions=len(results),
        recall=float(recalls.mean()),
        recall_low=float(low),
        recall_high=float(high),
        reciprocal_rank=float(np.mean([result.reciprocal_rank for result in results])),
    )
