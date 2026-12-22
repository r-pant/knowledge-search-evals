import pytest

from knowledge_search.dataset import ACCESS_GROUPS
from knowledge_search.search import SearchEngine, merge


@pytest.fixture
def engine(connection, embedder):
    return SearchEngine(connection, embedder)


def test_keyword_search_matches_word_forms_and_identifiers(engine):
    assert engine.by_keyword("restarted nodes", ACCESS_GROUPS)[0] == "restart"
    assert engine.by_keyword("INT-42", ACCESS_GROUPS)[0] == "outage"
    assert engine.by_keyword("max_size", ACCESS_GROUPS) == ["limits"]


def test_keyword_search_handles_no_match_and_odd_input(engine):
    for query in ("zebra", "", "'); DROP TABLE documents; --"):
        assert engine.by_keyword(query, ACCESS_GROUPS) == []


@pytest.mark.parametrize("method", ["by_keyword", "by_meaning", "combined"])
def test_results_stay_within_the_users_groups(engine, method):
    find = getattr(engine, method)
    assert "breach" in find("login", ACCESS_GROUPS)
    assert "breach" not in find("login", ["staff", "engineering", "support"])
    assert find("login", []) == []


def test_hits_carry_a_passage_and_respect_groups(engine):
    hits = engine.search("login", ["support"])
    assert [hit.document_id for hit in hits] == ["outage"]
    assert "Login timed out." in hits[0].passage


def test_merge_rewards_agreement_and_follows_weights():
    assert merge([(["a", "b"], 0.5), (["c", "b"], 0.5)], limit=1) == ["b"]
    assert merge([(["a"], 0.9), (["b"], 0.1)], limit=2) == ["a", "b"]
