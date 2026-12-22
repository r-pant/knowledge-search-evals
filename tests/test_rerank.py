import json

import httpx
import pytest

from knowledge_search.rerank import RerankServer, reranker_from_environment


def reranker(handler):
    server = RerankServer("http://reranker", "a-model")
    server._client = httpx.Client(
        base_url="http://reranker", transport=httpx.MockTransport(handler)
    )
    return server


def test_scores_come_back_in_the_order_of_the_passages():
    def handler(request):
        assert request.url.path == "/v1/rerank"
        body = json.loads(request.content)
        assert body == {"model": "a-model", "query": "login", "documents": ["low", "high"]}
        results = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]
        return httpx.Response(200, json={"results": results})

    assert reranker(handler).score("login", ["low", "high"]) == [0.1, 0.9]


def test_a_failing_server_raises():
    with pytest.raises(httpx.HTTPStatusError):
        reranker(lambda request: httpx.Response(500)).score("login", ["text"])


def test_reranking_is_off_by_default(monkeypatch):
    monkeypatch.delenv("RERANKER_URL", raising=False)
    assert reranker_from_environment() is None
    monkeypatch.setenv("RERANKER_URL", "http://reranker")
    assert reranker_from_environment() is not None
