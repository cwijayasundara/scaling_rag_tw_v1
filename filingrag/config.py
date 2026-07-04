from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_FIREWORKS_MODEL = "accounts/fireworks/models/glm-5p2"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"


@dataclass(frozen=True)
class Settings:
    workspace: Path = field(default_factory=Path.cwd)
    fireworks_model: str = field(
        default_factory=lambda: os.getenv(
            "FILINGRAG_FIREWORKS_MODEL", DEFAULT_FIREWORKS_MODEL
        )
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("FILINGRAG_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    )
    default_model: str = field(
        default_factory=lambda: os.getenv("FILINGRAG_MODEL", "fireworks")
    )
    headroom_enabled: bool = field(
        default_factory=lambda: os.getenv("FILINGRAG_HEADROOM") == "1"
    )

    @property
    def docs_dir(self) -> Path:
        return self.workspace / "docs"

    @property
    def rag_dir(self) -> Path:
        return self.workspace / ".rag"

    @property
    def parsed_dir(self) -> Path:
        return self.rag_dir / "parsed"

    @property
    def chunks_dir(self) -> Path:
        return self.rag_dir / "chunks"

    @property
    def indexes_dir(self) -> Path:
        return self.rag_dir / "indexes"

    @property
    def sqlite_dir(self) -> Path:
        return self.rag_dir / "sqlite"

    @property
    def sqlite_path(self) -> Path:
        return self.sqlite_dir / "filingrag.db"

    @property
    def reports_dir(self) -> Path:
        return self.rag_dir / "reports"

    def ensure_dirs(self) -> None:
        for directory in (
            self.parsed_dir,
            self.chunks_dir,
            self.indexes_dir,
            self.sqlite_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
