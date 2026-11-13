"""Application configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for SurgRecall."""

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    embedding_model: str
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    app_token: str = ""
    host: str = "127.0.0.1"
    port: int = 8000
    min_cosine: float = 0.0
    top_k: int = 5
    data_dir: Path = Path("data")
    frontend_dist: Path = Path("frontend/dist")

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def db_path(self) -> Path:
        return self.data_dir / "surg_recall.db"

    @property
    def pdfs_dir(self) -> Path:
        return self.data_dir / "pdfs"


def get_settings() -> Settings:
    """Read current settings from environment, loading .env if present."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    raw_data_dir = Path(os.getenv("DATA_DIR", "data"))
    data_dir = raw_data_dir if raw_data_dir.is_absolute() else (PROJECT_ROOT / raw_data_dir)

    raw_dist = Path(os.getenv("FRONTEND_DIST", "frontend/dist"))
    frontend_dist = raw_dist if raw_dist.is_absolute() else (PROJECT_ROOT / raw_dist)

    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip(),
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").strip(),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
        app_token=os.getenv("APP_TOKEN", "").strip(),
        host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=int(os.getenv("PORT", "8000")),
        min_cosine=float(os.getenv("MIN_COSINE", "0.0")),
        top_k=int(os.getenv("TOP_K", "5")),
        data_dir=data_dir,
        frontend_dist=frontend_dist,
    )
