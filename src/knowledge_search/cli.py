"""Command line: download the data, index it, search it and measure search."""

import argparse
import os
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from knowledge_search.answer import Answerer
from knowledge_search.dataset import (
    ACCESS_GROUPS,
    download,
    load_documents,
    load_questions,
    small_set,
)
from knowledge_search.embedding import MiniLM, download_model
from knowledge_search.evaluate import LIMIT, Result, evaluate, summarize
from knowledge_search.gate import check, measure, read_baseline, write_baseline
from knowledge_search.index import build_index, connect
from knowledge_search.model import model_from_environment
from knowledge_search.search import SearchEngine

DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/knowledge"


def report(methods: Mapping[str, Sequence[Result]]) -> str:
    """Compare methods in a Markdown table, by split and then by question category."""
    any_results = next(iter(methods.values()))
    rows = {"**All questions**": lambda question: True}
    for split, name in (("tuning", "Tuning half"), ("held_out", "Held-out half")):
        rows[name] = lambda question, split=split: question.split == split
    for category, _ in Counter(r.question.category for r in any_results).most_common():
        name = f"Category: {category.replace('_', ' ')}"
        rows[name] = lambda question, category=category: question.category == category

    lines = [
        f"| Recall@{LIMIT} | Questions | {' | '.join(methods)} |",
        f"| --- | ---: |{' ---: |' * len(methods)}",
    ]
    for name, belongs in rows.items():
        cells = []
        for results in methods.values():
            summary = summarize([r for r in results if belongs(r.question)])
            cells.append(f"{summary.recall:.1%}")
        lines.append(f"| {name} | {summary.questions} | {' | '.join(cells)} |")

    summaries = [summarize(results) for results in methods.values()]
    intervals = [f"{s.recall_low:.1%} to {s.recall_high:.1%}" for s in summaries]
    lines.append(f"| 95% interval, all questions | | {' | '.join(intervals)} |")
    ranks = [f"{s.reciprocal_rank:.3f}" for s in summaries]
    lines.append(f"| MRR@{LIMIT}, all questions | | {' | '.join(ranks)} |")
    return "\n".join(lines)


def show_progress(done: int, total: int) -> None:
    print(f"\rIndexed {done:,} of {total:,} new or changed documents", end="", flush=True)
    if done == total:
        print()


def main() -> None:
    parser = argparse.ArgumentParser(prog="knowledge-search")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--database", default=os.environ.get("DATABASE_URL", DATABASE_URL))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the documents, questions and model")
    index = commands.add_parser("index", help="make the documents searchable")
    index.add_argument("--small", action="store_true", help="index 2,000 documents, not all")
    search = commands.add_parser("search", help="search the indexed documents")
    search.add_argument("query")
    search.add_argument("--groups", nargs="+", choices=ACCESS_GROUPS, default=["staff"])
    ask = commands.add_parser("ask", help="answer a question, with sources")
    ask.add_argument("question")
    ask.add_argument("--groups", nargs="+", choices=ACCESS_GROUPS, default=["staff"])
    commands.add_parser("evaluate", help="compare search methods on the test questions")
    gate = commands.add_parser("gate", help="fail if search got worse or leaked a document")
    gate.add_argument("--baseline", type=Path, default=Path("gate.json"))
    gate.add_argument("--update", action="store_true", help="store the current score instead")
    args = parser.parse_args()

    dataset, models = args.data / "enterprise-rag-bench", args.data / "models"
    if args.command == "download":
        download(dataset)
        download_model(models)
        print(f"Data is ready in {args.data}")
        return

    embedder = MiniLM(models)
    with connect(args.database) as connection:
        if args.command == "index":
            documents = load_documents(dataset)
            if args.small:
                documents = small_set(documents, load_questions(dataset))
            build_index(connection, documents, embedder, show_progress)
            return

        engine = SearchEngine(connection, embedder)
        if args.command == "search":
            for number, hit in enumerate(engine.search(args.query, args.groups), start=1):
                print(f"{number}. [{hit.source}] {hit.title}\n   {hit.passage[:200]!r}\n")
            return

        [(count,)] = connection.execute("SELECT count(*) FROM documents").fetchall()
        if args.command == "ask":
            answer = Answerer(engine, model_from_environment()).answer(args.question, args.groups)
            print(answer.text)
            for number, hit in enumerate(answer.sources, start=1):
                print(f"[{number}] {hit.title} ({hit.source})")
            return

        questions = load_questions(dataset)
        if args.command == "gate":
            # The groups come from the source files, so a wrong group in the index is caught too.
            expected = {document.id: document.access_group for document in load_documents(dataset)}
            if args.update:
                write_baseline(args.baseline, count, measure(engine, questions))
                return
            baseline = read_baseline(args.baseline, count)
            verdict = check(engine, questions, expected, baseline)
            print(verdict)
            if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(summary, "a") as file:
                    print(verdict, file=file)
            raise SystemExit(0 if verdict.passed else 1)

        print(f"{count:,} documents indexed\n")
        methods = {}
        for name, method in {
            "Keyword": engine.by_keyword,
            "Meaning": engine.by_meaning,
            "Combined": engine.combined,
        }.items():
            started = time.perf_counter()
            methods[name] = evaluate(
                questions, lambda query, limit, m=method: m(query, ACCESS_GROUPS, limit)
            )
            seconds = (time.perf_counter() - started) / len(questions)
            print(f"{name}: {seconds * 1000:.0f} ms per question")
        print(f"\n{report(methods)}")
