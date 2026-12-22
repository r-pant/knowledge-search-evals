import json

import pytest

from knowledge_search.dataset import (
    Document,
    Question,
    load_documents,
    load_questions,
    load_unanswerable,
    parse_document,
    small_set,
)


def raw_document(id_, **fields):
    return {
        "dataset_doc_uuid": id_,
        "title_field_name": "title",
        "content_field_names": ["body"],
        "title": "Restart guide",
        "body": "Drain the node first.",
        **fields,
    }


def write(root, source, name, raw):
    folder = root / "generated_data" / "sources" / source / "nested"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(raw))


def test_only_declared_content_is_kept():
    raw = raw_document(
        "d1",
        content_field_names=["body", "comments"],
        comments=["First.", "Second."],
        dataset_noise_document=True,
        original_location="secret/path",
        project="customer-support",
    )
    document = parse_document(raw, "jira")
    assert document.title == "Restart guide"
    assert document.text == "Drain the node first.\nFirst.\nSecond."


def test_files_sharing_an_id_are_joined(tmp_path):
    write(tmp_path, "confluence", "a.json", raw_document("d1"))
    support = raw_document("d1", title="Second", body="Other text.", project="customer-support")
    write(tmp_path, "jira", "b.json", support)
    [document] = load_documents(tmp_path)
    assert "Drain the node first." in document.text
    assert "Second\nOther text." in document.text
    assert document.access_group == "restricted", "the files belong to different groups"


def test_restricted_label_wins_over_the_source():
    raw = raw_document("d1", confidentiality="restricted (security)")
    assert parse_document(raw, "confluence").access_group == "restricted"
    assert parse_document(raw_document("d1"), "confluence").access_group == "staff"
    assert parse_document(raw_document("d1"), "github").access_group == "engineering"


def test_small_set_keeps_relevant_documents_and_is_stable():
    documents = [Document(str(i), "jira", "", "", "staff") for i in range(50)]
    questions = [Question("q", "basic", "", frozenset({"7", "33"}))]
    chosen = small_set(documents, questions, size=10)
    assert len(chosen) == 10
    assert {"7", "33"} <= {document.id for document in chosen}
    assert chosen == small_set(documents[::-1], questions, size=10)[::-1]


def test_missing_data_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="knowledge-search download"):
        load_documents(tmp_path)


def test_questions_needing_other_sources_or_without_answers_are_left_out(tmp_path):
    def question(id_, sources, relevant, category="basic"):
        return {
            "question_id": id_,
            "question_type": category,
            "source_types": sources,
            "question": "How?",
            "expected_doc_ids": relevant,
            "gold_answer": "Like this.",
            "answer_facts": ["It is done like this."],
        }

    rows = [
        question("kept", ["jira", "github"], ["d1", "d2"]),
        question("needs-slack", ["jira", "slack"], ["d1", "d3"]),
        question("no-answer", [], [], "info_not_found"),
    ]
    (tmp_path / "questions.jsonl").write_text("\n".join(map(json.dumps, rows)))
    [kept] = load_questions(tmp_path)
    assert kept.id == "kept"
    assert kept.relevant_ids == {"d1", "d2"}
    assert kept.facts == ("It is done like this.",)
    assert [q.id for q in load_unanswerable(tmp_path)] == ["no-answer"]


def test_nul_characters_are_removed():
    document = parse_document(raw_document("d1", body="ack\0 lost"), "confluence")
    assert document.text == "ack lost"
