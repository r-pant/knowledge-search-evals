"""Measure written answers: are they right, supported by their sources, and declined when due?"""

import asyncio
import csv
import os
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from knowledge_search.answer import Answer
from knowledge_search.dataset import Question
from knowledge_search.model import ChatModel

JUDGE = """Compare the answer with the reference facts. For each numbered fact, decide whether the
answer states it. Different wording is fine, but the meaning must match. Then decide whether the
answer contradicts any fact. Leaving a fact out is not a contradiction."""


class FactCheck(BaseModel):
    stated: list[bool] = Field(description="One entry per fact, in order")
    contradicts: bool


class Assessment(BaseModel):
    question_id: str
    question: str
    answerable: bool
    declined: bool
    answer: str
    facts: list[str] = []
    # Empty unless an answer was given to an answerable question.
    stated: list[bool] = []
    contradicts: bool = False
    support: float | None = None

    @property
    def fact_coverage(self) -> float:
        return sum(self.stated) / len(self.facts) if self.facts else 0.0


class Scores(BaseModel):
    """Every score is a share from 0 to 1, and higher is better."""

    fact_coverage: float
    not_contradicted: float
    supported: float
    correctly_declined: float


SupportScorer = Callable[[Answer], float]


def ragas_support(model_name: str) -> SupportScorer:
    """Score how much of an answer its sources support, with the Ragas faithfulness metric."""
    # Ragas reports usage to its makers unless told not to.
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    timeout = float(os.environ.get("MODEL_TIMEOUT", "60"))

    async def score(answer: Answer) -> float:
        async with AsyncOpenAI(timeout=timeout) as client:
            metric = Faithfulness(llm=llm_factory(model_name, client=client))
            result = await metric.ascore(
                user_input=answer.question,
                response=answer.text,
                retrieved_contexts=[hit.passage for hit in answer.sources],
            )
        return result.value

    return lambda answer: asyncio.run(score(answer))


def assess(
    question: Question, answer: Answer, judge: ChatModel, score_support: SupportScorer
) -> Assessment:
    assessment = Assessment(
        question_id=question.id,
        question=question.text,
        answerable=bool(question.relevant_ids),
        declined=answer.declined,
        answer=answer.text,
        facts=list(question.facts),
    )
    if answer.declined or not assessment.answerable:
        return assessment
    facts = "\n".join(f"{number}. {fact}" for number, fact in enumerate(question.facts, start=1))
    task = f"{JUDGE}\n\nQuestion: {question.text}\n\nFacts:\n{facts}"
    check = judge.ask(f"<answer>\n{answer.text}\n</answer>", task, FactCheck)
    if len(check.stated) != len(question.facts):
        raise ValueError(f"{question.id}: the judge returned the wrong number of verdicts.")
    assessment.stated = check.stated
    assessment.contradicts = check.contradicts
    assessment.support = score_support(answer)
    return assessment


def summarize_answers(assessments: Sequence[Assessment]) -> Scores:
    """A declined answer to an answerable question counts as stating none of the facts."""
    answerable = [a for a in assessments if a.answerable]
    answered = [a for a in answerable if not a.declined]
    unanswerable = [a for a in assessments if not a.answerable]
    if not answered or not unanswerable:
        raise ValueError("Scores need at least one answer and one unanswerable question.")
    supports = [a.support for a in answered if a.support is not None and a.support == a.support]
    return Scores(
        fact_coverage=sum(a.fact_coverage for a in answerable) / len(answerable),
        not_contradicted=sum(not a.contradicts for a in answered) / len(answered),
        supported=sum(supports) / len(supports) if supports else 0.0,
        correctly_declined=sum(a.declined for a in unanswerable) / len(unanswerable),
    )


def pick(questions: Sequence[Question], count: int | None) -> list[Question]:
    """Take a fixed random sample, so repeated runs are comparable."""
    if count is None or count >= len(questions):
        return list(questions)
    return random.Random(0).sample(list(questions), count)


def failures(scores: Scores, required: Scores) -> list[str]:
    actual, minimum = scores.model_dump(), required.model_dump()
    return [
        f"{name} is {actual[name]:.1%}, below the required {minimum[name]:.1%}"
        for name in minimum
        if actual[name] < minimum[name]
    ]


def load(path: Path) -> list[Assessment]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Assessment.model_validate_json(line) for line in lines]


def assess_all(
    questions: Sequence[Question], path: Path, assess_one: Callable[[Question], Assessment]
) -> list[Assessment]:
    """Assess each question, saving as it goes. A stopped run resumes without paying twice."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {assessment.question_id: assessment for assessment in load(path)}
    with path.open("a", encoding="utf-8") as file:
        for number, question in enumerate(questions, start=1):
            if question.id not in done:
                done[question.id] = assess_one(question)
                print(done[question.id].model_dump_json(), file=file, flush=True)
            print(f"\rAssessed {number} of {len(questions)} questions", end="", flush=True)
    print()
    return [done[question.id] for question in questions]


def write_review_sheet(assessments: Sequence[Assessment], path: Path, count: int) -> None:
    """Write facts for a person to check, without showing what the judge decided."""
    rows = [
        (a.question_id, number, a.question, fact, a.answer, "")
        for a in assessments
        for number, fact in enumerate(a.facts if a.stated else [], start=1)
    ]
    random.Random(0).shuffle(rows)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["question_id", "fact_number", "question", "fact", "answer", "stated_y_n"])
        writer.writerows(rows[:count])


def judge_agreement(assessments: Sequence[Assessment], path: Path) -> tuple[int, int]:
    """Return how many of the person's verdicts match the judge's, and how many there are."""
    judged = {a.question_id: a.stated for a in assessments}
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["stated_y_n"].strip()]
    matches = sum(
        judged[row["question_id"]][int(row["fact_number"]) - 1]
        == row["stated_y_n"].strip().lower().startswith("y")
        for row in rows
    )
    return matches, len(rows)
