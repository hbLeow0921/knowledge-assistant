"""Configuration loading.

Loads ``config.yaml`` into nested dataclasses with sensible defaults so the
rest of the codebase gets typed attribute access instead of dict lookups.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class VaultConfig:
    path: str = "vault"
    glob: str = "**/*.md"


@dataclass
class ChunkingConfig:
    target_chars: int = 1200
    max_chars: int = 1800
    overlap_chars: int = 150
    min_chars: int = 200


@dataclass
class EmbeddingsConfig:
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize: bool = True
    batch_size: int = 64


@dataclass
class IndexConfig:
    dir: str = "storage"


@dataclass
class RetrievalConfig:
    top_k: int = 5
    min_score: float = 0.15


@dataclass
class LLMConfig:
    backend: str = "ollama"
    model: str = "llama3.1:8b"
    host: str = "http://localhost:11434"
    temperature: float = 0.2
    num_ctx: int = 8192


@dataclass
class Config:
    vault: VaultConfig = field(default_factory=VaultConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    # Resolved against the project root so the app works from any cwd.
    @property
    def vault_path(self) -> Path:
        return _resolve(self.vault.path)

    @property
    def index_dir(self) -> Path:
        return _resolve(self.index.dir)


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _build(cls: type, data: dict[str, Any]):
    """Instantiate a (possibly nested) dataclass from a plain dict.

    ``from __future__ import annotations`` makes ``field.type`` a string, so we
    resolve the real types with ``get_type_hints`` to detect nested dataclasses.
    """
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        ftype = hints.get(f.name, f.type)
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[f.name] = _build(ftype, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from ``config.yaml`` (or the given path)."""
    cfg_path = Path(path) if path else (PROJECT_ROOT / "config.yaml")
    if not cfg_path.exists():
        return Config()
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _build(Config, raw)
