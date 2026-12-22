"""Store documents in PostgreSQL, ready for keyword search and search by meaning."""

import hashlib
from collections.abc import Callable, Sequence
from importlib.resources import files

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from knowledge_search.dataset import Document
from knowledge_search.embedding import MODEL, Embedder

PASSAGE_WORDS = 120
OVERLAP_WORDS = 20
DOCUMENTS_PER_COMMIT = 100

# Splitting on everything except letters and digits keeps identifiers searchable. PostgreSQL
# would otherwise treat a name such as `stream.finalized` as a host name.
STEMS = "to_tsvector('english', regexp_replace({}, '[^[:alnum:]]+', ' ', 'g'))"


def connect(url: str) -> ConnectionPool:
    """Open a pool of connections, creating the tables if they are missing."""
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(files("knowledge_search").joinpath("schema.sql").read_text())
    return ConnectionPool(
        url,
        min_size=1,
        max_size=10,
        open=True,
        configure=register_vector,
        kwargs={"autocommit": True},
    )


def split(document: Document) -> list[str]:
    """Cut a document into overlapping passages. Each starts with the title, for context."""
    words = document.text.split()
    step = PASSAGE_WORDS - OVERLAP_WORDS
    starts = range(0, max(len(words) - OVERLAP_WORDS, 1), step)
    return [f"{document.title}\n{' '.join(words[i : i + PASSAGE_WORDS])}" for i in starts]


def fingerprint(document: Document) -> str:
    settings = (MODEL, PASSAGE_WORDS, OVERLAP_WORDS)
    return hashlib.sha256(repr((document, settings)).encode()).hexdigest()


def build_index(
    connection: psycopg.Connection,
    documents: Sequence[Document],
    embedder: Embedder,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> None:
    """Make the index match `documents`. Unchanged documents are skipped, so it can resume."""
    indexed = dict(connection.execute("SELECT id, fingerprint FROM documents").fetchall())
    wanted = {document.id: fingerprint(document) for document in documents}
    outdated = [id_ for id_, value in indexed.items() if wanted.get(id_) != value]
    connection.execute("DELETE FROM documents WHERE id = ANY(%s)", (outdated,))

    new = [document for document in documents if indexed.get(document.id) != wanted[document.id]]
    for start in range(0, len(new), DOCUMENTS_PER_COMMIT):
        batch = new[start : start + DOCUMENTS_PER_COMMIT]
        passages = [(document.id, text) for document in batch for text in split(document)]
        vectors = embedder.embed([text for _, text in passages])
        with connection.transaction(), connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO documents VALUES (%s, %s, %s, %s, 0, %s)",
                [(d.id, d.source, d.title, d.access_group, wanted[d.id]) for d in batch],
            )
            cursor.executemany(
                f"""
                INSERT INTO terms
                SELECT %s, lexeme, cardinality(positions)
                FROM unnest({STEMS.format("%s")})
                """,
                [(d.id, f"{d.title}\n{d.text}") for d in batch],
            )
            cursor.execute(
                """
                UPDATE documents SET length = total
                FROM (
                    SELECT document_id, sum(occurrences) AS total
                    FROM terms WHERE document_id = ANY(%s) GROUP BY document_id
                ) AS counted
                WHERE id = document_id
                """,
                ([d.id for d in batch],),
            )
            with cursor.copy("COPY passages (document_id, text, embedding) FROM STDIN") as copy:
                for (id_, text), vector in zip(passages, vectors, strict=True):
                    copy.write_row((id_, text, vector))
        progress(start + len(batch), len(new))
    connection.execute("ANALYZE documents, terms, passages")
