from pathlib import Path

from typer.testing import CliRunner

from filingrag.agent import build_agent
import filingrag.cli as cli
from filingrag.cli import app
from filingrag.config import Settings
from filingrag.ingest import IngestResult, ingest_docs
from filingrag.models import ParsedDocument, ParsedPage


def test_cli_help_runs():
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "ask" in result.output
    assert "eval" in result.output


def test_ask_without_index_explains_ingest_first(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app,
        ["ask", "What did NVIDIA issue?", "--model", "ollama"],
    )

    assert result.exit_code == 0
    assert not Path(".rag/indexes/vectors.npy").exists()
    assert "Run: uv run python -m filingrag.cli ingest docs" in result.output


def test_build_agent_accepts_fake_model_without_provider_calls(monkeypatch, tmp_path):
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("filingrag.agent.create_deep_agent", fake_create_deep_agent)

    fake_model = object()
    agent = build_agent(
        Settings(workspace=tmp_path),
        provider="fireworks",
        workflow=False,
        model=fake_model,
    )

    assert agent is not None
    assert captured["model"] is fake_model
    assert captured["middleware"] == []
    assert captured["tools"]
    assert captured["subagents"]


def test_ask_with_indexes_invokes_agent_and_writes_report(monkeypatch, tmp_path):
    class FakeAgent:
        def invoke(self, payload, config=None):
            captured["payload"] = payload
            captured["config"] = config
            return {"messages": [{"content": "NVIDIA issued senior notes [NVIDIA 8-K p.2]."}]}

    captured = {}

    def fake_build_agent(settings, provider, headroom=False, workflow=True):
        captured["settings"] = settings
        captured["provider"] = provider
        captured["headroom"] = headroom
        captured["workflow"] = workflow
        return FakeAgent()

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".rag" / "indexes").mkdir(parents=True)
    (tmp_path / ".rag" / "indexes" / "vectors.npy").write_text(
        "fake vectors",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "build_agent", fake_build_agent)

    result = CliRunner().invoke(
        app,
        ["ask", "What did NVIDIA issue?", "--model", "ollama", "--no-workflow"],
    )

    assert result.exit_code == 0
    assert captured["provider"] == "ollama"
    assert captured["workflow"] is False
    assert captured["payload"] == {
        "messages": [{"role": "user", "content": "What did NVIDIA issue?"}]
    }
    assert "NVIDIA issued senior notes" in result.output

    reports = list((tmp_path / ".rag" / "reports").glob("*-ask.md"))
    assert len(reports) == 1
    report = reports[0].read_text(encoding="utf-8")
    assert "What did NVIDIA issue?" in report
    assert "NVIDIA issued senior notes" in report


def test_ask_help_uses_single_no_workflow_flag():
    result = CliRunner().invoke(app, ["ask", "--help"])

    assert result.exit_code == 0
    assert "--no-workflow" in result.output
    assert "--no-no-workflow" not in result.output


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


def test_ingest_failure_preserves_final_outputs_and_removes_staging(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    first_pdf = docs_dir / "a.pdf"
    second_pdf = docs_dir / "b.pdf"
    first_pdf.write_bytes(b"%PDF-1.4 first")
    second_pdf.write_bytes(b"%PDF-1.4 second")

    settings = Settings(workspace=tmp_path)
    settings.ensure_dirs()
    (settings.parsed_dir / "keep.txt").write_text("parsed sentinel", encoding="utf-8")
    (settings.indexes_dir / "vectors.npy").write_text("index sentinel", encoding="utf-8")
    (settings.sqlite_path).write_text("sqlite sentinel", encoding="utf-8")

    def parser(path):
        if path == second_pdf:
            raise RuntimeError("parse failed")
        return ParsedDocument(
            source_path=path,
            markdown="FORM 8-K\nNVIDIA CORPORATION\nfiled on 2026-01-01\nItem 1.01\nIssued notes.",
            pages=(
                ParsedPage(
                    page_num=1,
                    text="FORM 8-K NVIDIA CORPORATION filed on 2026-01-01 Issued notes.",
                ),
            ),
        )

    try:
        ingest_docs(docs_dir, settings, parser=parser, index_factory=FakeIndexes)
    except RuntimeError as exc:
        assert str(exc) == "parse failed"
    else:
        raise AssertionError("ingest_docs should have raised")

    assert (settings.parsed_dir / "keep.txt").read_text(encoding="utf-8") == "parsed sentinel"
    assert (settings.indexes_dir / "vectors.npy").read_text(encoding="utf-8") == "index sentinel"
    assert settings.sqlite_path.read_text(encoding="utf-8") == "sqlite sentinel"
    assert not (settings.rag_dir / ".tmp-parsed").exists()
    assert not (settings.rag_dir / ".tmp-indexes").exists()
    assert not (settings.rag_dir / ".tmp-sqlite").exists()


def test_ingest_empty_docs_replaces_outputs_without_missing_dirs(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    settings = Settings(workspace=tmp_path)
    settings.ensure_dirs()
    (settings.parsed_dir / "keep.txt").write_text("parsed sentinel", encoding="utf-8")
    (settings.indexes_dir / "vectors.npy").write_text("index sentinel", encoding="utf-8")
    settings.sqlite_path.write_text("sqlite sentinel", encoding="utf-8")

    result = ingest_docs(docs_dir, settings, index_factory=FakeIndexes)

    assert result.document_count == 0
    assert result.chunk_count == 0
    assert settings.parsed_dir.exists()
    assert (settings.indexes_dir / "vectors.npy").exists()
    assert settings.sqlite_path.exists()
    assert not (settings.rag_dir / ".tmp-parsed").exists()
    assert not (settings.rag_dir / ".tmp-indexes").exists()
    assert not (settings.rag_dir / ".tmp-sqlite").exists()


class FakeIndexes:
    def __init__(self, index_dir):
        self.index_dir = Path(index_dir)

    @property
    def vectors_path(self):
        return self.index_dir / "vectors.npy"

    @property
    def chunks_path(self):
        return self.index_dir / "chunks.json"

    def build(self, chunks, *, previous=None):
        self.index_dir.mkdir(parents=True, exist_ok=True)
        (self.index_dir / "vectors.npy").write_text("fake vectors", encoding="utf-8")
