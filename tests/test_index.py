from dataclasses import replace

from conftest import DOCUMENTS

from knowledge_search.dataset import Document
from knowledge_search.index import OVERLAP_WORDS, PASSAGE_WORDS, build_index, split


def test_passages_overlap_and_cover_every_word():
    words = [f"w{i}" for i in range(PASSAGE_WORDS * 2)]
    passages = split(Document("d", "jira", "Title", " ".join(words), "staff"))
    bodies = [passage.removeprefix("Title\n").split() for passage in passages]
    assert bodies[0][-OVERLAP_WORDS:] == bodies[1][:OVERLAP_WORDS]
    assert {word for body in bodies for word in body} == set(words)
    assert all(passage.startswith("Title\n") for passage in passages)


def test_empty_document_is_still_searchable_by_title():
    assert split(Document("d", "jira", "Title", "", "staff")) == ["Title\n"]


def test_only_changed_documents_are_indexed_again(connection, embedder):
    embedder.texts.clear()
    build_index(connection, DOCUMENTS, embedder)
    assert embedder.texts == []

    changed = replace(DOCUMENTS[0], text="Ask the on-call engineer.")
    build_index(connection, [changed, *DOCUMENTS[1:]], embedder)
    assert embedder.texts == ["Restart guide\nAsk the on-call engineer."]


def test_a_changed_access_group_is_picked_up(connection, embedder):
    build_index(connection, [replace(DOCUMENTS[0], access_group="restricted")], embedder)
    rows = connection.execute("SELECT id, access_group FROM documents").fetchall()
    assert rows == [("restart", "restricted")]
