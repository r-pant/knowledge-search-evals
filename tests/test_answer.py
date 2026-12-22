import pytest

from knowledge_search.answer import (
    DECLINED,
    MAX_SEARCHES,
    Answerer,
    Claim,
    Draft,
    Judgement,
    Verdicts,
)
from knowledge_search.search import Hit

HITS = [
    Hit("restart", "Restart guide", "confluence", "Drain the node first."),
    Hit("limits", "Upload limits", "github", "The limit is 10 MiB."),
]
ENOUGH = Judgement(enough=True, better_query="")


class FakeEngine:
    def __init__(self, hits=HITS):
        self.hits, self.calls = hits, []

    def search(self, query, groups, limit):
        self.calls.append((query, groups))
        return self.hits


class ScriptedModel:
    """Gives prepared replies in order, and fails the test if the order is wrong."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def ask(self, sources, task, reply):
        scripted = self.replies.pop(0)
        assert isinstance(scripted, reply)
        return scripted


def draft(*claims):
    return Draft(claims=[Claim(text=text, sources=sources) for text, sources in claims])


def test_answer_cites_only_the_sources_it_used():
    model = ScriptedModel(ENOUGH, draft(("The limit is 10 MiB.", [2])), Verdicts(supported=[True]))
    answer = Answerer(FakeEngine(), model).answer("What is the limit?", ["staff"])
    assert not answer.declined
    assert answer.text == "The limit is 10 MiB. [1]"
    assert [hit.document_id for hit in answer.sources] == ["limits"]


def test_missing_evidence_leads_to_one_reworded_search_then_a_decline():
    engine = FakeEngine()
    not_enough = [Judgement(enough=False, better_query=f"try {i}") for i in range(MAX_SEARCHES)]
    answer = Answerer(engine, ScriptedModel(*not_enough)).answer("Why?", ["staff"])
    assert answer.declined and answer.text == DECLINED and answer.sources == []
    assert engine.calls == [("Why?", ["staff"]), ("try 0", ["staff"])]


def test_no_results_means_no_model_call():
    answer = Answerer(FakeEngine(hits=[]), ScriptedModel()).answer("Why?", [])
    assert answer.declined


@pytest.mark.parametrize(
    "claims",
    [
        draft(("Uncited.", [])),
        draft(("Cites a source that does not exist.", [3])),
        draft(("Cites a source that does not exist.", [0])),
        draft(),
    ],
)
def test_bad_citations_are_declined_without_asking_the_model(claims):
    model = ScriptedModel(ENOUGH, claims)
    assert Answerer(FakeEngine(), model).answer("What?", ["staff"]).declined
    assert model.replies == []


@pytest.mark.parametrize("verdicts", [[True, False], [True]])
def test_one_unsupported_or_unchecked_claim_declines_the_whole_answer(verdicts):
    claims = draft(("Drain the node.", [1]), ("The limit is 99 MiB.", [2]))
    model = ScriptedModel(ENOUGH, claims, Verdicts(supported=verdicts))
    assert Answerer(FakeEngine(), model).answer("What?", ["staff"]).declined
