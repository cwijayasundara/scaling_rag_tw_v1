from __future__ import annotations

import typer

app = typer.Typer(help="Local DeepAgents RAG prototype for SEC filing research.")


@app.callback()
def main() -> None:
    """Run filingrag commands."""
