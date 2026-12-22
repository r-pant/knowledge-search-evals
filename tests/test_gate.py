import pytest
from conftest import DOCUMENTS

from knowledge_search.dataset import Question
from knowledge_search.gate import Verdict, check, find_leaks, read_baseline, write_baseline
from knowledge_search.search import SearchEngine

GROUPS = {document.id: document.access_group for document in DOCUMENTS}
QUESTIONS = [Question("q1", "basic", "login outage", frozenset({"outage"}))]


def test_a_healthy_index_passes(pool, embedder):
    verdict = check(SearchEngine(pool, embedder), QUESTIONS, GROUPS, baseline=1.0)
    assert verdict.passed
    assert "passed" in str(verdict)


def test_a_document_indexed_under_the_wrong_group_is_a_leak(pool, embedder):
    with pool.connection() as connection:
        connection.execute("UPDATE documents SET access_group = 'staff' WHERE id = 'breach'")
    verdict = check(SearchEngine(pool, embedder), QUESTIONS, GROUPS, baseline=1.0)
    assert not verdict.passed
    assert "q1: staff was shown breach (restricted)" in str(verdict)


def test_search_that_ignores_groups_is_a_leak():
    leaks = find_leaks(QUESTIONS, lambda query, groups: ["outage"], GROUPS)
    assert len(leaks) == 3, "every group except support"


def test_small_drops_pass_and_larger_ones_do_not():
    assert Verdict(recall=0.90, required=0.90, leaks=()).passed
    assert not Verdict(recall=0.89, required=0.90, leaks=()).passed


def test_baseline_only_applies_to_the_same_number_of_documents(tmp_path):
    path = tmp_path / "gate.json"
    write_baseline(path, 2_000, 0.91234)
    assert read_baseline(path, 2_000) == 0.9123
    with pytest.raises(SystemExit, match="index --small"):
        read_baseline(path, 19_359)
