from pathlib import Path

from typer.testing import CliRunner

import filingrag.cli as cli
from filingrag.cli import app
from filingrag.ingest import IngestResult


def test_cli_help_runs():
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "ask" in result.output
    assert "eval" in result.output


def test_ask_without_indexes_tells_user_to_run_ingest(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app,
        ["ask", "What did NVIDIA issue?", "--model", "ollama"],
    )

    assert result.exit_code == 0
    assert not Path(".rag/indexes/vectors.npy").exists()
    assert "Run: uv run python -m filingrag.cli ingest docs" in result.output


def test_ingest_accepts_positional_docs_path(monkeypatch, tmp_path):
    captured = {}

    def fake_ingest_docs(path, settings):
        captured["path"] = path
        captured["workspace"] = settings.workspace
        return IngestResult(document_count=1, chunk_count=2)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ingest_docs", fake_ingest_docs)

    result = CliRunner().invoke(app, ["ingest", "docs"])

    assert result.exit_code == 0
    assert captured["path"] == Path("docs")
    assert captured["workspace"] == tmp_path
    assert "Ingested 1 document(s) into 2 chunk(s)." in result.output
