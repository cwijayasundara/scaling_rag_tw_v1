from __future__ import annotations

from pathlib import Path

from rich import print as rich_print
import typer

from filingrag.config import Settings
from filingrag.ingest import ingest_docs

app = typer.Typer(help="Local DeepAgents RAG prototype for SEC filing research.")


@app.callback()
def main() -> None:
    """Run filingrag commands."""


@app.command()
def ingest(path: Path = typer.Argument(Path("docs"))) -> None:
    """Parse filing PDFs and build local retrieval indexes."""
    result = ingest_docs(path, Settings())
    rich_print(
        f"Ingested {result.document_count} document(s) into "
        f"{result.chunk_count} chunk(s)."
    )


@app.command()
def ask(
    question: str,
    model: str = "fireworks",
    local: bool = False,
    headroom: bool = False,
    no_workflow: bool = typer.Option(False, "--no-workflow"),
) -> None:
    """Ask a question against ingested filings."""
    settings = Settings()
    if not (settings.indexes_dir / "vectors.npy").exists():
        rich_print(
            "No local indexes found. Run: uv run python -m filingrag.cli ingest docs"
        )
        return

    _ = (question, model, local, headroom, no_workflow)
    rich_print("Agent ask is implemented in Task 8.")


@app.command("eval")
def eval_command() -> None:
    """Run evaluation workflows."""
    rich_print("Evals are implemented in Task 9.")


if __name__ == "__main__":
    app()
