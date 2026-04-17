"""
main.py
-------
CLI entry point for the Plant Disease RAG Chatbot.

Usage:
    python main.py                  # interactive chat
    python main.py --reindex        # force re-embedding of all documents
    python main.py --demo           # run a quick demo with a fake detection result
"""

import argparse
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule

from rag.document_loader import load_documents
from rag.chunking import create_chunker
from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore
from chatbot.chatbot import PlantDiseaseRAGChatbot
from config import DATA_DIR, TOP_K_RESULTS, CHUNKING_STRATEGY, GRAPH_RAG_ENABLED

console = Console()


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------

def build_rag_pipeline(reindex: bool = False) -> PlantDiseaseRAGChatbot:
    """
    Initialise the embedding model, vector store, and chatbot.

    If *reindex* is True, the vector store is wiped and all documents
    in DATA_DIR are re-embedded from scratch.
    If *reindex* is False and the store already has data, skip indexing.
    """
    embedding_model = EmbeddingModel()
    vector_store    = VectorStore(embedding_model)

    if reindex:
        console.print("[yellow]Re-indexing: clearing existing vectors …[/yellow]")
        vector_store.clear()

    if vector_store.is_empty():
        console.print(f"[cyan]Loading documents from '{DATA_DIR}' …[/cyan]")
        documents = load_documents(DATA_DIR)

        if not documents:
            console.print(
                "[yellow]No documents found in the data/ directory.\n"
                "Add PDF, TXT, or MD files there and restart.[/yellow]"
            )
        else:
            chunker = create_chunker()
            console.print(f"[cyan]Chunking strategy: {CHUNKING_STRATEGY}[/cyan]")
            chunks = chunker.split(documents)
            vector_store.add_chunks(chunks)
    else:
        console.print("[green]Vector store already populated — skipping indexing.[/green]")

    if GRAPH_RAG_ENABLED:
        console.print("[cyan]Graph RAG enabled — will use Neo4j for detection turns.[/cyan]")

    return PlantDiseaseRAGChatbot(vector_store, top_k=TOP_K_RESULTS)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

DEMO_DISEASE_CONTEXT = {
    "plant_type":        "Tomato",
    "disease_name":      "Late Blight",
    "confidence":        0.94,
    "additional_detail": "Dark water-soaked lesions on leaves; white mould on underside.",
}

def run_demo(chatbot: PlantDiseaseRAGChatbot) -> None:
    """Send one pre-built question to show the full pipeline working."""
    console.print(Rule("[bold green]Demo Mode[/bold green]"))
    console.print(Panel(
        f"[bold]Plant:[/bold]   {DEMO_DISEASE_CONTEXT['plant_type']}\n"
        f"[bold]Disease:[/bold] {DEMO_DISEASE_CONTEXT['disease_name']}\n"
        f"[bold]Confidence:[/bold] {DEMO_DISEASE_CONTEXT['confidence']*100:.0f}%\n"
        f"[bold]Details:[/bold] {DEMO_DISEASE_CONTEXT['additional_detail']}",
        title="Detection Result",
        border_style="blue",
    ))

    query = "What causes this disease and how can I treat it?"
    console.print(f"\n[bold]User:[/bold] {query}\n")

    try:
        result = chatbot.chat(query, disease_context=DEMO_DISEASE_CONTEXT)
        _print_result(result)
    except RuntimeError as exc:
        console.print(f"\n[bold red]LLM Error:[/bold red] {exc}\n")


# ---------------------------------------------------------------------------
# Interactive loop
# ---------------------------------------------------------------------------

def run_interactive(chatbot: PlantDiseaseRAGChatbot) -> None:
    """Start an interactive multi-turn chat session in the terminal."""
    console.print(Rule("[bold green]Plant Disease RAG Chatbot[/bold green]"))
    console.print(
        "Type your question and press Enter.\n"
        "Commands: [bold]/reset[/bold] – new session  |  [bold]/quit[/bold] – exit\n"
    )

    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/yellow]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        if user_input.lower() == "/reset":
            chatbot.reset()
            console.print("[cyan]Conversation cleared.[/cyan]\n")
            continue

        try:
            with console.status("[bold cyan]Thinking …[/bold cyan]"):
                result = chatbot.chat(user_input)
        except RuntimeError as exc:
            console.print(f"\n[bold red]LLM Error:[/bold red] {exc}\n")
            continue

        _print_result(result)


# ---------------------------------------------------------------------------
# Output helper
# ---------------------------------------------------------------------------

def _print_result(result: dict) -> None:
    """Pretty-print the chatbot response with sources."""
    console.print("\n[bold blue]Assistant:[/bold blue]")
    console.print(Markdown(result["answer"]))

    if result["sources"]:
        console.print(
            "\n[dim]Sources: " + ", ".join(result["sources"]) + "[/dim]"
        )
    console.print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Plant Disease RAG Chatbot")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Wipe and rebuild the vector store from data/ directory",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a quick demo with a pre-built disease detection result",
    )
    parser.add_argument(
        "--build-graph",
        action="store_true",
        help="Build the Neo4j knowledge graph from data/ (requires Neo4j running)",
    )
    args = parser.parse_args()

    # Graph build is a standalone offline step — run and exit
    if args.build_graph:
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/build_graph.py"],
            check=False,
        )
        sys.exit(result.returncode)

    try:
        chatbot = build_rag_pipeline(reindex=args.reindex)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        sys.exit(1)

    if args.demo:
        run_demo(chatbot)
    else:
        run_interactive(chatbot)


if __name__ == "__main__":
    main()
