"""Download EnterpriseRAG-Bench and load the parts this project uses."""

import hashlib
import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

REPOSITORY = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench"
# Pinned so that scores stay comparable between runs.
REVISION = "d36685e273713975ee20299bbf1ab64165575b3c"
SOURCES = ("confluence", "github", "jira")
ACCESS_GROUPS = ("staff", "engineering", "support", "restricted")


@dataclass(frozen=True)
class Document:
    id: str
    source: str
    title: str
    text: str
    access_group: str


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    text: str
    relevant_ids: frozenset[str]
    reference: str = ""
    facts: tuple[str, ...] = ()

    @property
    def split(self) -> str:
        """Assign each question to a fixed half, so tuning never sees the held-out questions."""
        digest = hashlib.sha256(self.id.encode()).digest()
        return "tuning" if digest[0] % 2 == 0 else "held_out"


def download(target: Path) -> None:
    """Fetch only the files we need at the pinned revision."""

    def git(*args: str) -> str:
        command = ["git", "-C", str(target), *args]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    if not (target / ".git").exists():
        target.mkdir(parents=True, exist_ok=True)
        git("init", "--quiet")
        git("remote", "add", "origin", REPOSITORY)
    paths = [f"/generated_data/sources/{source}/" for source in SOURCES]
    git("sparse-checkout", "set", "--no-cone", "/questions.jsonl", "/LICENSE", *paths)
    git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", REVISION)
    git("checkout", "--quiet", "--detach", REVISION)


def access_group(raw: dict, source: str) -> str:
    """Decide who may see a document.

    Only Confluence pages carry a confidentiality label. The other rules are made up for this
    project, to give search realistic boundaries to respect.
    """
    if str(raw.get("confidentiality", "")).startswith("restricted"):
        return "restricted"
    if source == "github":
        return "engineering"
    if source == "jira" and raw["project"] == "customer-support":
        return "support"
    return "staff"


def parse_document(raw: dict, source: str) -> Document:
    """Keep the title and declared content fields only.

    The files also hold generator metadata, such as a flag marking noise documents. Indexing it
    would give search information that a real system does not have.
    """
    title = str(raw[raw["title_field_name"]])
    parts = []
    for field in raw["content_field_names"]:
        value = raw[field]
        parts.append("\n".join(map(str, value)) if isinstance(value, list) else str(value))
    # PostgreSQL cannot store the NUL characters that a few logs quoted in tickets contain.
    text = "\n".join(parts).replace("\0", "")
    return Document(raw["dataset_doc_uuid"], source, title, text, access_group(raw, source))


def load_documents(root: Path) -> list[Document]:
    """Load every document in a stable order.

    Two IDs are each shared by two files. Those files are joined, because a result can only name
    the ID.
    """
    documents: dict[str, Document] = {}
    for source in SOURCES:
        for path in sorted((root / "generated_data" / "sources" / source).rglob("*.json")):
            document = parse_document(json.loads(path.read_text(encoding="utf-8")), source)
            if earlier := documents.get(document.id):
                text = f"{earlier.text}\n\n{document.title}\n{document.text}"
                same = earlier.access_group == document.access_group
                group = earlier.access_group if same else "restricted"
                document = Document(earlier.id, earlier.source, earlier.title, text, group)
            documents[document.id] = document
    if not documents:
        raise FileNotFoundError(
            f"No documents under {root}. Run `knowledge-search download` first."
        )
    return list(documents.values())


def _read_questions(root: Path) -> Iterator[tuple[Question, set[str]]]:
    for line in (root / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        question = Question(
            id=raw["question_id"],
            category=raw["question_type"],
            text=raw["question"],
            relevant_ids=frozenset(raw["expected_doc_ids"]),
            reference=raw["gold_answer"],
            facts=tuple(raw["answer_facts"]),
        )
        yield question, set(raw["source_types"])


def load_questions(root: Path) -> list[Question]:
    """Return the questions whose every relevant document is in the chosen sources."""
    return [q for q, sources in _read_questions(root) if q.relevant_ids and sources <= set(SOURCES)]


def load_unanswerable(root: Path) -> list[Question]:
    """Return the questions written so that no document answers them."""
    return [q for q, _ in _read_questions(root) if q.category == "info_not_found"]


def small_set(
    documents: list[Document], questions: list[Question], size: int = 2_000
) -> list[Document]:
    """Pick every relevant document plus a fixed sample of the rest, for quick checks.

    Search is easier here than on all documents, so compare scores only within the same set.
    """
    relevant = {id_ for question in questions for id_ in question.relevant_ids}
    others = [document for document in documents if document.id not in relevant]
    others.sort(key=lambda document: hashlib.sha256(document.id.encode()).digest())
    sample = {document.id for document in others[: max(size - len(relevant), 0)]}
    return [document for document in documents if document.id in relevant | sample]
