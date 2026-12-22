import pytest

from knowledge_search.dataset import Question
from knowledge_search.evaluate import evaluate, score, summarize


def question(*relevant):
    return Question("q1", "basic", "How do I restart a node?", frozenset(relevant))


def test_recall_counts_each_relevant_document():
    result = score(question("a", "b"), ["x", "a", "y"])
    assert result.recall == 0.5
    assert result.reciprocal_rank == 0.5


def test_documents_after_the_tenth_do_not_count():
    result = score(question("late"), [str(i) for i in range(10)] + ["late"])
    assert (result.recall, result.reciprocal_rank) == (0, 0)


def test_evaluation_runs_search_for_each_question():
    summary = summarize(evaluate([question("a")], lambda query, limit: ["a"]))
    assert (summary.questions, summary.recall, summary.reciprocal_rank) == (1, 1, 1)


def test_empty_results_are_an_error():
    with pytest.raises(ValueError):
        summarize([])
