"""Command line: download the data, then measure search on it."""

import argparse
from collections import Counter
from pathlib import Path

from knowledge_search.dataset import download, load_documents, load_questions
from knowledge_search.evaluate import LIMIT, Result, evaluate, summarize
from knowledge_search.keyword import KeywordSearch


def report(results: list[Result]) -> str:
    """Format results as a Markdown table, by split and then by question category."""
    groups = {
        "**All questions**": results,
        "Tuning half": [r for r in results if r.question.split == "tuning"],
        "Held-out half": [r for r in results if r.question.split == "held_out"],
    }
    for category, _ in Counter(r.question.category for r in results).most_common():
        name = f"Category: {category.replace('_', ' ')}"
        groups[name] = [r for r in results if r.question.category == category]

    lines = [
        f"| Group | Questions | Recall@{LIMIT} | 95% interval | MRR@{LIMIT} |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, members in groups.items():
        if members:
            s = summarize(members)
            lines.append(
                f"| {name} | {s.questions} | {s.recall:.1%} "
                f"| {s.recall_low:.1%} to {s.recall_high:.1%} | {s.reciprocal_rank:.3f} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="knowledge-search")
    parser.add_argument("command", choices=["download", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path("data/enterprise-rag-bench"))
    args = parser.parse_args()

    if args.command == "download":
        download(args.data)
        print(f"Data is ready in {args.data}")
        return

    documents = load_documents(args.data)
    questions = load_questions(args.data)
    counts = Counter(document.source for document in documents)
    print(", ".join(f"{source}: {count:,} documents" for source, count in counts.items()))
    print(report(evaluate(questions, KeywordSearch(documents).search)))
