"""Download EnterpriseRAG-Bench and load the parts this project uses."""

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPOSITORY = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench"
# Pinned so that scores stay comparable between runs.
REVISION = "d36685e273713975ee20299bbf1ab64165575b3c"
SOURCES = ("confluence", "github", "jira")


@dataclass(frozen=True)
class Document:
    id: str
    source: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    text: str
    relevant_ids: frozenset[str]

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
    return Document(raw["dataset_doc_uuid"], source, title, "\n".join(parts))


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
                document = Document(earlier.id, earlier.source, earlier.title, text)
            documents[document.id] = document
    if not documents:
        raise FileNotFoundError(
            f"No documents under {root}. Run `knowledge-search download` first."
        )
    return list(documents.values())


def load_questions(root: Path) -> list[Question]:
    """Return the questions whose every relevant document is in the chosen sources."""
    questions = []
    for line in (root / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if raw["expected_doc_ids"] and set(raw["source_types"]) <= set(SOURCES):
            questions.append(
                Question(
                    raw["question_id"],
                    raw["question_type"],
                    raw["question"],
                    frozenset(raw["expected_doc_ids"]),
                )
            )
    return questions
