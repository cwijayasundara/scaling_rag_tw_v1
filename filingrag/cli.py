from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich import print as rich_print
import typer

from filingrag.agent import build_agent
from filingrag.config import Settings
from filingrag.ingest import ingest_docs
from filingrag.llms import model_provider_name
from filingrag.telemetry import AskLoggingHandler

load_dotenv()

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

    provider = model_provider_name(local=local, requested=model)
    agent = build_agent(
        settings,
        provider,
        headroom=headroom,
        workflow=not no_workflow,
    )
    handler = AskLoggingHandler()
    start = time.perf_counter()
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"callbacks": [handler]},
        )
    except Exception as exc:  # noqa: BLE001 - surface as a clean CLI error, not a raw traceback
        elapsed_ms = (time.perf_counter() - start) * 1000
        rich_print(
            f"[ask] failed after {elapsed_ms:.1f}ms: {type(exc).__name__}: {exc}"
        )
        raise typer.Exit(code=1) from exc
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"[ask] total: {elapsed_ms:.1f}ms")
    answer = _final_content(result)
    rich_print(answer)
    _write_report(settings, question, answer)


@app.command("eval")
def eval_command() -> None:
    """Run evaluation workflows."""
    rich_print("Evals are implemented in Task 9.")


def _final_content(result: Any) -> str:
    if isinstance(result, str):
        return result

    if isinstance(result, dict):
        messages = result.get("messages")
        if isinstance(messages, list) and messages:
            return _message_content(messages[-1])
        for key in ("content", "answer", "output"):
            if key in result:
                return _content_to_text(result[key])

    return _message_content(result)


def _message_content(message: Any) -> str:
    if isinstance(message, dict):
        if "content" in message:
            return _content_to_text(message["content"])
        return _content_to_text(message)

    content = getattr(message, "content", None)
    if content is not None:
        return _content_to_text(content)
    return str(message)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _write_report(settings: Settings, question: str, answer: str) -> Path:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = settings.reports_dir / f"{timestamp}-ask.md"
    report_path.write_text(
        f"# FilingRAG Ask Report\n\n## Question\n\n{question}\n\n## Answer\n\n{answer}\n",
        encoding="utf-8",
    )
    return report_path


if __name__ == "__main__":
    app()
