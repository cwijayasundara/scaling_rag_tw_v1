from pathlib import Path

from filingrag.config import Settings


def test_settings_defaults_to_workspace_paths(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("FILINGRAG_FIREWORKS_MODEL", raising=False)
    monkeypatch.delenv("FILINGRAG_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("FILINGRAG_MODEL", raising=False)
    monkeypatch.delenv("FILINGRAG_HEADROOM", raising=False)

    settings = Settings(workspace=tmp_path)

    assert settings.docs_dir == tmp_path / "docs"
    assert settings.rag_dir == tmp_path / ".rag"
    assert settings.sqlite_path == tmp_path / ".rag" / "sqlite" / "filingrag.db"
    assert settings.fireworks_model == "accounts/fireworks/models/glm-5p2"
    assert settings.ollama_model == "qwen3:4b"


def test_settings_reads_env_overrides(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FILINGRAG_FIREWORKS_MODEL", "custom-fireworks")
    monkeypatch.setenv("FILINGRAG_OLLAMA_MODEL", "custom-ollama")
    monkeypatch.setenv("FILINGRAG_MODEL", "ollama")
    monkeypatch.setenv("FILINGRAG_HEADROOM", "1")

    settings = Settings(workspace=tmp_path)

    assert settings.fireworks_model == "custom-fireworks"
    assert settings.ollama_model == "custom-ollama"
    assert settings.default_model == "ollama"
    assert settings.headroom_enabled is True
