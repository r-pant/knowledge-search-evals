import pytest

from knowledge_search.dataset import Document, Question
from knowledge_search.evaluate import evaluate, score, summarize
from knowledge_search.keyword import KeywordSearch

DOCUMENTS = [
    Document("restart", "confluence", "Restart guide", "Drain the node before restarting it."),
    Document("limits", "github", "Upload limits", "Files may be at most 10 MiB."),
    Document("outage", "jira", "INT-42 login outage", "The login service timed out."),
]


def question(*relevant):
    return Question("q1", "basic", "How do I restart a node?", frozenset(relevant))


def test_search_matches_word_forms_and_ticket_numbers():
    search = KeywordSearch(DOCUMENTS).search
    assert search("restarted nodes")[0] == "restart"
    assert search("INT-42")[0] == "outage"


def test_search_returns_nothing_without_a_shared_word():
    assert KeywordSearch(DOCUMENTS).search("zebra") == []


def test_recall_counts_each_relevant_document():
    result = score(question("a", "b"), ["x", "a", "y"])
    assert result.recall == 0.5
    assert result.reciprocal_rank == 0.5


def test_documents_after_the_tenth_do_not_count():
    result = score(question("late"), [str(i) for i in range(10)] + ["late"])
    assert (result.recall, result.reciprocal_rank) == (0, 0)


def test_evaluation_runs_search_for_each_question():
    results = evaluate([question("restart")], KeywordSearch(DOCUMENTS).search)
    summary = summarize(results)
    assert (summary.questions, summary.recall, summary.reciprocal_rank) == (1, 1, 1)


def test_empty_results_are_an_error():
    with pytest.raises(ValueError):
        summarize([])
