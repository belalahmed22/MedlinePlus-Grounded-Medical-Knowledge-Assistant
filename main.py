"""CLI entry point for building the MedlinePlus corpus and querying the Grounded Assistant."""

import argparse

from src.preprocess import preprocess
from src.chunker import chunk_corpus
from src.indexer import build_index
from src.pipeline import GroundedAssistant


def print_result(result: dict, show_passages: bool = False) -> None:
    """Pretty-print an assistant response along with clickable passage-level citations."""
    print("\nAnswer:")
    print(result["answer"])

    if result["citations"]:
        print("\nSources:")
        for c in result["citations"]:
            print(f"- [{c['chunk_id']}] {c['title']} ({c['section']}) — {c['url']}")
            if show_passages:
                print(f"    Passage: {c['passage_text']}\n")
    elif result["is_refusal"]:
        print(f"\n[Refusal reason: {result['refusal_type']}]")

    if show_passages and result["retrieved_passages"]:
        print("\nTop Retrieved Passages (debug):")
        for p in result["retrieved_passages"]:
            print(f"- [{p['chunk_id']}] score={p['score']} | {p['title']} ({p['section']})")


def cmd_build() -> None:
    """Run full offline ingestion: XML -> clean JSONL -> chunks -> ChromaDB index."""
    print("Step 1/3: Preprocessing MedlinePlus XML...")
    preprocess()
    print("\nStep 2/3: Chunking cleaned topics...")
    chunk_corpus()
    print("\nStep 3/3: Building ChromaDB vector index...")
    build_index()
    print("\nBuild complete.")


def cmd_ask(question: str, show_passages: bool = False) -> None:
    """Answer a single question from the command line."""
    assistant = GroundedAssistant()
    result = assistant.ask(question)
    print_result(result, show_passages=show_passages)


def cmd_chat(show_passages: bool = False) -> None:
    """Interactive terminal session (loads embedding model once for fast follow-up tests)."""
    print("Loading MedlinePlus Grounded Assistant... (type 'exit' to quit)")
    assistant = GroundedAssistant()
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        result = assistant.ask(question)
        print_result(result, show_passages=show_passages)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MedlinePlus Grounded Medical-Knowledge Assistant"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("build", help="Preprocess XML, chunk topics, and build ChromaDB index")

    ask_parser = subparsers.add_parser("ask", help="Ask a single medical-knowledge question")
    ask_parser.add_argument("question", type=str, help="Question to ask the assistant")
    ask_parser.add_argument(
        "--show-passages",
        action="store_true",
        help="Also print retrieved passage text and similarity scores",
    )

    chat_parser = subparsers.add_parser("chat", help="Start an interactive Q&A session")
    chat_parser.add_argument(
        "--show-passages",
        action="store_true",
        help="Also print retrieved passage text and similarity scores",
    )

    args = parser.parse_args()
    if args.command == "build":
        cmd_build()
    elif args.command == "ask":
        cmd_ask(args.question, show_passages=args.show_passages)
    elif args.command == "chat":
        cmd_chat(show_passages=args.show_passages)


if __name__ == "__main__":
    main()