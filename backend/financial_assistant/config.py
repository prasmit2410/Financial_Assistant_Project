from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(value: str, default: Path) -> Path:
    path = Path(value).expanduser() if value else default
    return path if path.is_absolute() else BACKEND_ROOT / path


@dataclass(frozen=True)
class Settings:
    project_root: Path
    backend_root: Path
    source_pdfs_dir: Path
    figure_summaries_dir: Path
    index_dir: Path
    embedding_model: str
    huggingface_token: str
    hf_cache_dir: Path
    openrouter_api_key: str
    openrouter_model: str
    openrouter_vision_model: str
    openrouter_base_url: str
    min_retrieval_score: float
    cors_allowed_origins: tuple[str, ...]
    flask_debug: bool

    @classmethod
    def from_env(cls) -> Settings:
        root = BACKEND_ROOT
        allowed_origins = tuple(
            origin.strip().rstrip("/")
            for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
            if origin.strip()
        )
        return cls(
            project_root=PROJECT_ROOT,
            backend_root=root,
            source_pdfs_dir=_resolve_path(
                os.getenv("SOURCE_PDFS_DIR", "data/source_pdfs"),
                root / "data" / "source_pdfs",
            ),
            figure_summaries_dir=_resolve_path(
                os.getenv("FIGURE_SUMMARIES_DIR", "data/figure_summaries"),
                root / "data" / "figure_summaries",
            ),
            index_dir=_resolve_path(
                os.getenv("FAISS_INDEX_DIR", "data/index"),
                root / "data" / "index",
            ),
            hf_cache_dir=_resolve_path(
                os.getenv("HF_HOME", ""),
                Path.home() / ".cache" / "huggingface",
            ),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            huggingface_token=os.getenv("HF_TOKEN", "").strip(),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_model=os.getenv(
                "OPENROUTER_MODEL",
                "openai/gpt-4o-mini",
            ).strip(),
            openrouter_vision_model=os.getenv(
                "OPENROUTER_VISION_MODEL",
                "openai/gpt-4o-mini",
            ).strip(),
            openrouter_base_url=os.getenv(
                "OPENROUTER_BASE_URL",
                "https://openrouter.ai/api/v1",
            ).rstrip("/"),
            min_retrieval_score=float(os.getenv("MIN_RETRIEVAL_SCORE", "0.20")),
            cors_allowed_origins=allowed_origins,
            flask_debug=os.getenv("FLASK_DEBUG", "false").lower()
            in {"1", "true", "yes"},
        )
