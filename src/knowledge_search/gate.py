"""Decide whether search is still good enough to merge a change."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from knowledge_search.dataset import ACCESS_GROUPS, Question
from knowledge_search.evaluate import LIMIT, evaluate, summarize
from knowledge_search.search import SearchEngine

# About three or four of the 178 questions. Smaller drops are more likely noise than harm.
ALLOWED_DROP = 0.02


@dataclass(frozen=True)
class Verdict:
    recall: float
    required: float
    leaks: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.recall >= self.required and not self.leaks

    def __str__(self) -> str:
        recall_ok = self.recall >= self.required
        lines = [
            f"## Search gate: {'passed' if self.passed else 'blocked'}",
            "",
            "| Check | Result | Required | |",
            "| --- | ---: | ---: | --- |",
            f"| Recall@{LIMIT} | {self.recall:.1%} | at least {self.required:.1%} "
            f"| {'pass' if recall_ok else '**fail**'} |",
            f"| Access leaks | {len(self.leaks)} | 0 | {'**fail**' if self.leaks else 'pass'} |",
        ]
        return "\n".join([*lines, *(f"- {leak}" for leak in self.leaks[:10])])


def find_leaks(
    questions: Sequence[Question],
    search: Callable[[str, list[str]], list[str]],
    group_of: dict[str, str],
) -> list[str]:
    """Ask every question as a member of each single group, and list forbidden results."""
    leaks = []
    for group in ACCESS_GROUPS:
        for question in questions:
            for id_ in search(question.text, [group]):
                if group_of[id_] != group:
                    leaks.append(f"{question.id}: {group} was shown {id_} ({group_of[id_]})")
    return leaks


def read_baseline(path: Path, documents: int) -> float:
    baseline = json.loads(path.read_text())
    if baseline["documents"] != documents:
        raise SystemExit(
            f"The baseline covers {baseline['documents']:,} documents, but {documents:,} are "
            "indexed. Run `knowledge-search index --small` first."
        )
    return baseline["recall"]


def write_baseline(path: Path, documents: int, recall: float) -> None:
    path.write_text(json.dumps({"documents": documents, "recall": round(recall, 4)}) + "\n")


def measure(engine: SearchEngine, questions: Sequence[Question]) -> float:
    results = evaluate(questions, lambda query, limit: engine.combined(query, ACCESS_GROUPS, limit))
    return summarize(results).recall


def check(
    engine: SearchEngine, questions: Sequence[Question], group_of: dict[str, str], baseline: float
) -> Verdict:
    leaks = find_leaks(questions, engine.combined, group_of)
    return Verdict(measure(engine, questions), baseline - ALLOWED_DROP, tuple(leaks))
