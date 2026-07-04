from pathlib import Path

from filingrag.config import Settings


def test_settings_defaults_to_workspace_paths(tmp_path: Path):
    settings = Settings(workspace=tmp_path)

    assert settings.docs_dir == tmp_path / "docs"
    assert settings.rag_dir == tmp_path / ".rag"
    assert settings.sqlite_path == tmp_path / ".rag" / "sqlite" / "filingrag.db"
    assert settings.fireworks_model == "accounts/fireworks/models/glm-5p2"
    assert settings.ollama_model == "qwen3:4b"
