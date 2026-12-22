import os
import re
import zlib

import numpy as np
import pytest

from knowledge_search.dataset import Document
from knowledge_search.embedding import DIMENSIONS
from knowledge_search.index import build_index, connect


class WordEmbedder:
    """Stands in for the model: texts that share words get similar vectors."""

    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts += texts
        vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % DIMENSIONS] += 1
            vectors[row] /= np.linalg.norm(vectors[row]) or 1
        return vectors


DOCUMENTS = [
    Document("restart", "confluence", "Restart guide", "Drain the node first.", "staff"),
    Document("limits", "github", "Upload limits", "Set stream.max_size to 10.", "engineering"),
    Document("outage", "jira", "INT-42 login outage", "Login timed out.", "support"),
    Document("breach", "confluence", "Login breach review", "Login keys leaked.", "restricted"),
]


@pytest.fixture
def embedder():
    return WordEmbedder()


@pytest.fixture
def pool(embedder):
    """A small index in the test database, which is emptied first."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        if os.environ.get("CI"):
            pytest.fail("TEST_DATABASE_URL must be set in CI")
        pytest.skip("TEST_DATABASE_URL is not set")
    with connect(url) as pool:
        with pool.connection() as connection:
            connection.execute("TRUNCATE documents CASCADE")
            build_index(connection, DOCUMENTS, embedder)
        yield pool


@pytest.fixture
def connection(pool):
    with pool.connection() as connection:
        yield connection
