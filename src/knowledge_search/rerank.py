"""Optionally reorder the best results with a model that reads query and passage together."""

import os
from collections.abc import Sequence
from typing import Protocol

import httpx

# On a CPU, a model of this kind can need up to a minute for one search.
TIMEOUT = 120


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class RerankServer:
    """Any server with a Jina-style /v1/rerank endpoint, such as vLLM or llama.cpp."""

    def __init__(self, url: str, model: str) -> None:
        self._client = httpx.Client(base_url=url, timeout=TIMEOUT)
        self._model = model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one relevance score per passage, in the order given."""
        request = {"model": self._model, "query": query, "documents": list(passages)}
        response = self._client.post("/v1/rerank", json=request).raise_for_status()
        # The server sorts its results by score, so put them back in order.
        scores = {
            result["index"]: result["relevance_score"] for result in response.json()["results"]
        }
        return [scores[index] for index in range(len(passages))]


def reranker_from_environment() -> Reranker | None:
    """Reranking is off unless RERANKER_URL names a server."""
    url = os.environ.get("RERANKER_URL")
    if not url:
        return None
    return RerankServer(url, os.environ.get("RERANKER_MODEL") or "BAAI/bge-reranker-v2-m3")
