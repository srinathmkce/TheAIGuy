"""Central settings. Everything is overridable through environment variables / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # LLM (LangChain). Only gpt-6-luna is exercised in this project.
    llm_provider: str = "openai"  # "openai" | "gemini"
    openai_model: str = "gpt-6-luna"
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    google_api_key: str = ""
    llm_gateway_endpoint: str = ""  # e.g. "acme-chat": route OpenAI calls through the MLflow AI Gateway
    llm_cache: bool = True  # disk cache so re-running notebooks costs nothing

    # Cost guard. Prices are USD per 1M tokens and are an ASSUMPTION used for budgeting.
    price_in_per_m: float = 1.0
    price_out_per_m: float = 4.0
    budget_usd: float = 2.5

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment: str = "acme-agentic-rag"

    # Retrieval
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k: int = 5

    # Paths
    data_dir: Path = ROOT / "data"
    storage_dir: Path = ROOT / "storage"
    skills_dir: Path = ROOT / "skills"

    @property
    def policies_dir(self) -> Path:
        return self.data_dir / "policies"

    @property
    def chroma_dir(self) -> Path:
        return self.storage_dir / "chroma"

    @property
    def employee_db(self) -> Path:
        return self.data_dir / "employees.db"

    @property
    def app_db(self) -> Path:
        return self.storage_dir / "app.db"


@lru_cache
def get_settings() -> Settings:
    import os

    s = Settings()
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    # MLflow judges / optimizers read provider keys from the process environment
    if s.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", s.openai_api_key)
    if s.google_api_key:
        os.environ.setdefault("GOOGLE_API_KEY", s.google_api_key)
    return s
