import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from knowledge_search.answer import Answer
from knowledge_search.model import ModelError
from knowledge_search.search import SearchEngine
from knowledge_search.service import create_app, groups_for, read_tokens

TOKENS = {"support-token": ["support"], "all-token": ["support", "restricted"]}


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


class FakeAnswerer:
    def __init__(self, error=None):
        self.error = error

    def answer(self, question, groups):
        if self.error:
            raise self.error
        return Answer(question=question, declined=False, text=f"seen as {', '.join(groups)}")


def client(engine=None, answerer=None):
    return TestClient(create_app(engine, TOKENS, answerer), base_url="http://localhost:8000")


@pytest.mark.parametrize("headers", [{}, bearer("wrong"), {"Authorization": "support-token"}])
@pytest.mark.parametrize("path", ["/search", "/ask", "/mcp/"])
def test_unknown_callers_are_refused(path, headers):
    body = {"query": "login", "question": "login"}
    assert client().post(path, json=body, headers=headers).status_code == 401


def test_the_token_decides_what_a_caller_can_find(pool, embedder):
    app = client(SearchEngine(pool, embedder))

    def found(token):
        # Asking for more groups in the request must have no effect.
        body = {"query": "login", "groups": ["restricted"]}
        response = app.post("/search", json=body, headers=bearer(token))
        return {hit["document_id"] for hit in response.json()}

    assert found("support-token") == {"outage"}
    assert found("all-token") == {"outage", "breach"}


def test_ask_answers_and_reports_model_problems():
    body = {"question": "What happened?"}
    response = client(answerer=FakeAnswerer()).post("/ask", json=body, headers=bearer("all-token"))
    assert response.json()["text"] == "seen as support, restricted"
    assert "retrieved" not in response.json()

    broken = client(answerer=FakeAnswerer(ModelError("secret detail")))
    response = broken.post("/ask", json=body, headers=bearer("all-token"))
    assert response.status_code == 502
    assert "secret detail" not in response.text
    assert client().post("/ask", json=body, headers=bearer("all-token")).status_code == 503


def test_agents_can_search_over_mcp_within_their_groups(pool, embedder):
    app = create_app(SearchEngine(pool, embedder), TOKENS)

    async def find():
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=transport, headers=bearer("support-token"), follow_redirects=True
            ) as http,
            Client(streamable_http_client("http://localhost:8000/mcp/", http_client=http)) as mcp,
        ):
            return await mcp.call_tool("search_knowledge", {"query": "login"})

    result = str(asyncio.run(find()))
    assert "INT-42 login outage" in result
    assert "breach" not in result


def test_tokens_with_unknown_groups_are_rejected():
    with pytest.raises(ValueError, match="admins"):
        read_tokens('{"t": ["admins"]}')
    assert groups_for("Bearer t", read_tokens('{"t": ["staff"]}')) == ["staff"]


def test_an_unreachable_reranker_is_reported():
    class BrokenEngine:
        def search(self, query, groups, limit):
            raise httpx.ConnectError("internal address")

    response = client(BrokenEngine()).post(
        "/search", json={"query": "login"}, headers=bearer("all-token")
    )
    assert response.status_code == 502
    assert "internal address" not in response.text
