import csv

import pytest

from knowledge_search.answer import Answer
from knowledge_search.answer_evaluation import (
    Assessment,
    FactCheck,
    Scores,
    assess,
    assess_all,
    failures,
    judge_agreement,
    pick,
    summarize_answers,
    write_review_sheet,
)
from knowledge_search.dataset import Question

QUESTION = Question(
    "q1", "basic", "What are the limits?", frozenset({"d1"}), facts=("10 per file", "50 total")
)
UNANSWERABLE = Question("q2", "info_not_found", "Who won?", frozenset())


class Judge:
    def __init__(self, stated, contradicts=False):
        self.check = FactCheck(stated=stated, contradicts=contradicts)

    def ask(self, sources, task, reply):
        return self.check


def answered(question):
    return Answer(question=question.text, declined=False, text="10 per file [1]")


def declined(question):
    return Answer(question=question.text, declined=True, text="No answer")


def never(answer):
    raise AssertionError("a declined answer must not be scored")


def test_scores_reward_facts_support_and_correct_declines():
    assessments = [
        assess(QUESTION, answered(QUESTION), Judge([True, False]), lambda answer: 0.8),
        assess(UNANSWERABLE, declined(UNANSWERABLE), Judge([]), never),
    ]
    assert summarize_answers(assessments) == Scores(
        fact_coverage=0.5, not_contradicted=1, supported=0.8, correctly_declined=1
    )


def test_declining_an_answerable_question_lowers_fact_coverage():
    assessments = [
        assess(QUESTION, answered(QUESTION), Judge([True, True]), lambda answer: 1),
        assess(QUESTION, declined(QUESTION), Judge([]), never),
        assess(UNANSWERABLE, answered(UNANSWERABLE), Judge([]), never),
    ]
    scores = summarize_answers(assessments)
    assert scores.fact_coverage == 0.5
    assert scores.correctly_declined == 0


def test_a_judge_that_skips_a_fact_is_an_error():
    with pytest.raises(ValueError, match="q1"):
        assess(QUESTION, answered(QUESTION), Judge([True]), lambda answer: 1)


def test_only_scores_below_their_level_block_a_release():
    required = Scores(
        fact_coverage=0.6, not_contradicted=0.9, supported=0.9, correctly_declined=0.8
    )
    scores = required.model_copy(update={"supported": 0.85})
    assert failures(scores, required) == ["supported is 85.0%, below the required 90.0%"]


def test_a_stopped_run_resumes_without_repeating_questions(tmp_path):
    path, asked = tmp_path / "answers.jsonl", []

    def assess_one(question):
        if question.id == "q2" and len(asked) == 1:
            raise ConnectionError
        asked.append(question.id)
        return Assessment(
            question_id=question.id, question="", answerable=True, declined=True, answer=""
        )

    with pytest.raises(ConnectionError):
        assess_all([QUESTION, UNANSWERABLE], path, assess_one)
    asked.append("restart")
    results = assess_all([QUESTION, UNANSWERABLE], path, assess_one)
    assert asked == ["q1", "restart", "q2"]
    assert [result.question_id for result in results] == ["q1", "q2"]


def test_review_sheet_hides_the_verdict_and_measures_agreement(tmp_path):
    assessments = [
        assess(QUESTION, answered(QUESTION), Judge([True, False]), lambda answer: 1),
    ]
    sheet = tmp_path / "review.csv"
    write_review_sheet(assessments, sheet, count=10)
    with sheet.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert {row["fact"] for row in rows} == {"10 per file", "50 total"}
    assert all(row["stated_y_n"] == "" for row in rows)
    assert judge_agreement(assessments, sheet) == (0, 0)

    for row in rows:
        row["stated_y_n"] = "y"
    with sheet.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert judge_agreement(assessments, sheet) == (1, 2)


def test_sample_is_the_same_every_time():
    questions = [Question(str(i), "basic", "", frozenset({"d"})) for i in range(20)]
    assert pick(questions, 5) == pick(questions, 5)
    assert len(pick(questions, 5)) == 5
    assert pick(questions, None) == questions
