"""Search by keyword, by meaning, or both, within the groups a user belongs to."""

from collections.abc import Sequence
from dataclasses import dataclass

from psycopg_pool import ConnectionPool

from knowledge_search.embedding import Embedder
from knowledge_search.index import STEMS
from knowledge_search.rerank import Reranker

CANDIDATES = 50
# BM25 settings: the usual defaults, also used by the baseline.
K1 = 1.5
B = 0.75
PASSAGES_PER_DOCUMENT = 3
# Dampens the advantage of the very first ranks when two result lists are merged.
RANK_OFFSET = 60
# Reranking settings, chosen on the tuning half. Going deeper than 20 documents did not help.
RERANKED = 20
RERANKER_WEIGHT = 0.5

KEYWORD = f"""
WITH query AS (
    SELECT lexeme AS stem FROM unnest({STEMS.format("%(query)s")})
), corpus AS (
    SELECT count(*)::float AS documents, avg(length)::float AS average_length FROM documents
), weights AS (
    SELECT stem, ln(1 + (documents - count(*) + 0.5) / (count(*) + 0.5)) AS weight
    FROM query JOIN terms USING (stem) CROSS JOIN corpus
    GROUP BY stem, documents
)
SELECT document_id
FROM terms
JOIN weights USING (stem)
JOIN documents ON documents.id = document_id
CROSS JOIN corpus
WHERE access_group = ANY(%(groups)s)
GROUP BY document_id
ORDER BY sum(
    weight * occurrences
    / (occurrences + {K1} * (1 - {B} + {B} * length / average_length))
) DESC, document_id
LIMIT %(limit)s
"""

# This compares the query with every permitted passage. An approximate index would be faster on
# millions of passages, but could miss results, more so when a filter removes most of them.
MEANING = """
SELECT document_id
FROM passages JOIN documents ON documents.id = document_id
WHERE access_group = ANY(%(groups)s)
GROUP BY document_id
ORDER BY min(embedding <=> %(vector)s), document_id
LIMIT %(limit)s
"""

BEST_PASSAGES = """
SELECT document_id, title, source, string_agg(text, E'\\n[...]\\n' ORDER BY id)
FROM (
    SELECT id, document_id, title, source, text,
        row_number() OVER (PARTITION BY document_id ORDER BY embedding <=> %(vector)s) AS place
    FROM passages JOIN (SELECT id AS document_id, title, source, access_group FROM documents) d
        USING (document_id)
    WHERE document_id = ANY(%(ids)s) AND access_group = ANY(%(groups)s)
) ranked
WHERE place <= %(per_document)s
GROUP BY document_id, title, source
"""

CLOSEST_PASSAGES = """
SELECT document_id, text
FROM (
    SELECT document_id, text,
        row_number() OVER (PARTITION BY document_id ORDER BY embedding <=> %(vector)s) AS place
    FROM passages JOIN documents ON documents.id = document_id
    WHERE document_id = ANY(%(ids)s) AND access_group = ANY(%(groups)s)
) ranked
WHERE place <= %(per_document)s
"""


@dataclass(frozen=True)
class Hit:
    document_id: str
    title: str
    source: str
    # The parts of the document closest to the query, in reading order.
    passage: str


def merge(rankings: Sequence[tuple[Sequence[str], float]], limit: int) -> list[str]:
    """Combine weighted rankings with reciprocal rank fusion.

    Only positions are used, because keyword scores and vector distances are not comparable.
    """
    scores: dict[str, float] = {}
    for ranking, weight in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            scores[id_] = scores.get(id_, 0) + weight / (RANK_OFFSET + rank)
    return sorted(scores, key=lambda id_: (-scores[id_], id_))[:limit]


class SearchEngine:
    def __init__(
        self,
        pool: ConnectionPool,
        embedder: Embedder,
        keyword_weight: float = 0.0,
        reranker: Reranker | None = None,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._keyword_weight = keyword_weight
        self._reranker = reranker

    def _ids(self, sql: str, **parameters: object) -> list[str]:
        with self._pool.connection() as connection:
            return [row[0] for row in connection.execute(sql, parameters)]

    def by_keyword(self, query: str, groups: Sequence[str], limit: int = 10) -> list[str]:
        return self._ids(KEYWORD, query=query, groups=list(groups), limit=limit)

    def by_meaning(self, query: str, groups: Sequence[str], limit: int = 10) -> list[str]:
        vector = self._embedder.embed([query])[0]
        return self._ids(MEANING, vector=vector, groups=list(groups), limit=limit)

    def combined(self, query: str, groups: Sequence[str], limit: int = 10) -> list[str]:
        rankings = [
            (self.by_keyword(query, groups, CANDIDATES), self._keyword_weight),
            (self.by_meaning(query, groups, CANDIDATES), 1 - self._keyword_weight),
        ]
        return merge(rankings, limit)

    def reranked(self, query: str, groups: Sequence[str], limit: int = 10) -> list[str]:
        """Reorder the best combined results. Without a reranker, return them as they are."""
        ids = self.combined(query, groups, max(limit, RERANKED))
        if self._reranker is None or not ids:
            return ids[:limit]
        first, rest = ids[:RERANKED], ids[RERANKED:]
        parameters = {
            "ids": first,
            "vector": self._embedder.embed([query])[0],
            "groups": list(groups),
            "per_document": PASSAGES_PER_DOCUMENT,
        }
        with self._pool.connection() as connection:
            passages = connection.execute(CLOSEST_PASSAGES, parameters).fetchall()
        best: dict[str, float] = {}
        scores = self._reranker.score(query, [text for _, text in passages])
        for (id_, _), score in zip(passages, scores, strict=True):
            best[id_] = max(score, best.get(id_, score))
        by_score = sorted(first, key=lambda id_: -best[id_])
        # The earlier order still counts, which worked better than trusting the reranker alone.
        rankings = [(by_score, RERANKER_WEIGHT), (first, 1 - RERANKER_WEIGHT)]
        return [*merge(rankings, RERANKED), *rest][:limit]

    def search(self, query: str, groups: Sequence[str], limit: int = 10) -> list[Hit]:
        """Return the best documents, each with its passages closest to the query."""
        ids = self.reranked(query, groups, limit)
        vector = self._embedder.embed([query])[0]
        parameters = {
            "ids": ids,
            "vector": vector,
            "groups": list(groups),
            "per_document": PASSAGES_PER_DOCUMENT,
        }
        with self._pool.connection() as connection:
            hits = {row[0]: Hit(*row) for row in connection.execute(BEST_PASSAGES, parameters)}
        return [hits[id_] for id_ in ids]
