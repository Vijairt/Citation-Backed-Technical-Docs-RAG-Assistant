"""Command-line interface for indexing and querying technical documents."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_assistant.generation import GroundedAnswerer
from rag_assistant.ingestion import ingest_paths
from rag_assistant.retrieval import LocalIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Citation-backed technical docs RAG assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Build a local JSON index")
    ingest.add_argument("paths", nargs="+", type=Path)
    ingest.add_argument("--index-path", type=Path, default=Path("index.json"))
    ingest.add_argument("--max-chars", type=int, default=1800)

    ask = subparsers.add_parser("ask", help="Ask a question against an existing index")
    ask.add_argument("question")
    ask.add_argument("--index-path", type=Path, default=Path("index.json"))
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--openai", action="store_true", help="Use OPENAI_API_KEY for generation")
    args = parser.parse_args()

    if args.command == "ingest":
        chunks = ingest_paths(args.paths, max_chars=args.max_chars)
        index = LocalIndex(chunks)
        index.save(args.index_path)
        print(f"Indexed {len(chunks)} chunks from {len(args.paths)} path(s) into {args.index_path}")
        return

    index = LocalIndex.load(args.index_path)
    results = index.search(args.question, top_k=args.top_k)
    answerer = GroundedAnswerer.from_openai() if args.openai else GroundedAnswerer()
    print(answerer.answer(args.question, results))


if __name__ == "__main__":
    main()
