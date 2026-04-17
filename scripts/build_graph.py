"""
scripts/build_graph.py
----------------------
CLI script to build (or rebuild) the Neo4j knowledge graph from the
documents in the data/ directory.

This is an OFFLINE, one-time step that runs after:
  1. python main.py --reindex    (ChromaDB indexed)
  2. docker compose up -d        (Neo4j running)

Usage
-----
  # First build
  python scripts/build_graph.py

  # Force full rebuild (clears graph + extraction cache)
  python scripts/build_graph.py --rebuild

  # Limit to N chunks (useful for testing with a small LLM quota)
  python scripts/build_graph.py --max-chunks 20

  # Show graph stats and exit
  python scripts/build_graph.py --stats
"""

import argparse
import sys
import os

# Make sure project root is in the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.table import Table

from config import DATA_DIR, CHUNKING_STRATEGY
from rag.document_loader import load_documents
from rag.chunking import create_chunker
from graph.neo4j_client import Neo4jClient
from graph.graph_builder import GraphBuilder

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the Neo4j knowledge graph from plant-disease documents."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe the existing graph and extraction cache, then rebuild from scratch.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N chunks (useful for testing with limited API quota).",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print node counts per label and exit without building.",
    )
    args = parser.parse_args()

    # ── Neo4j connectivity check ─────────────────────────────────────────────
    console.print("[cyan]Checking Neo4j connection …[/cyan]")
    client = Neo4jClient.get_instance()
    if not client.is_available():
        console.print(
            "[bold red]Error:[/bold red] Cannot reach Neo4j at bolt://localhost:7687.\n"
            "Run [bold]docker compose up -d[/bold] first."
        )
        sys.exit(1)
    console.print("[green]Neo4j is reachable.[/green]")

    # ── Stats-only mode ──────────────────────────────────────────────────────
    if args.stats:
        _print_stats(client)
        return

    # ── Load and chunk documents ─────────────────────────────────────────────
    console.print(f"\n[cyan]Loading documents from '{DATA_DIR}' …[/cyan]")
    documents = load_documents(DATA_DIR)
    if not documents:
        console.print("[yellow]No documents found. Add files to data/ and retry.[/yellow]")
        sys.exit(1)

    chunker = create_chunker()
    console.print(f"[cyan]Chunking ({CHUNKING_STRATEGY}) …[/cyan]")
    chunks = chunker.split(documents)

    if args.max_chunks:
        chunks = chunks[: args.max_chunks]
        console.print(
            f"[yellow]Limiting to {args.max_chunks} chunks "
            f"(--max-chunks flag set).[/yellow]"
        )

    console.print(f"[green]{len(chunks)} chunks ready for entity extraction.[/green]\n")

    # ── Build ────────────────────────────────────────────────────────────────
    builder = GraphBuilder(neo4j=client)

    if args.rebuild:
        console.print("[yellow]--rebuild: wiping graph and cache …[/yellow]")
        builder.rebuild(chunks)
    else:
        builder.build(chunks)

    # ── Final stats ──────────────────────────────────────────────────────────
    console.print()
    _print_stats(client)


def _print_stats(client: Neo4jClient) -> None:
    """Pretty-print node counts per label."""
    builder = GraphBuilder(neo4j=client)
    stats   = builder.graph_stats()

    table = Table(title="Neo4j Graph — Node Counts", show_header=True)
    table.add_column("Label",  style="cyan")
    table.add_column("Count",  justify="right", style="green")

    for label, count in stats.items():
        table.add_row(label, str(count))

    console.print(table)


if __name__ == "__main__":
    main()
