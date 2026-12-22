"""Keyword search with BM25: the baseline that later search methods must beat."""

from collections.abc import Sequence

import bm25s
import Stemmer

from knowledge_search.dataset import Document


class KeywordSearch:
    def __init__(self, documents: Sequence[Document]) -> None:
        self._ids = [document.id for document in documents]
        self._stemmer = Stemmer.Stemmer("english")
        self._index = bm25s.BM25()
        self._index.index(
            self._tokenize([f"{document.title}\n{document.text}" for document in documents]),
            show_progress=False,
        )

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self._stemmer, show_progress=False)

    def search(self, query: str, limit: int = 10) -> list[str]:
        """Return matching document IDs, best first. Documents sharing no word are left out."""
        limit = min(limit, len(self._ids))
        found, scores = self._index.retrieve(self._tokenize([query]), k=limit, show_progress=False)
        return [self._ids[i] for i, score in zip(found[0], scores[0], strict=True) if score > 0]
