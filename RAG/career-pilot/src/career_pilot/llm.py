"""LangChain model factory with OpenAI + Gemini support, disk cache and cost tracking."""
from __future__ import annotations

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.language_models.chat_models import BaseChatModel

from .config import get_settings
from .cost import CostCallback

_cache_ready = False


def _setup_cache() -> None:
    global _cache_ready
    s = get_settings()
    if _cache_ready or not s.llm_cache:
        return
    try:
        from langchain_community.cache import SQLiteCache  # optional

        set_llm_cache(SQLiteCache(database_path=str(s.storage_dir / "llm_cache.db")))
    except Exception:
        set_llm_cache(InMemoryCache())
    _cache_ready = True


def get_llm(provider: str | None = None, temperature: float | None = None, **kwargs) -> BaseChatModel:
    """gpt-6-luna only accepts its default temperature, so none is sent to OpenAI.
    Return a chat model. provider: 'openai' (default, gpt-6-luna) or 'gemini'."""
    s = get_settings()
    provider = (provider or s.llm_provider).lower()
    _setup_cache()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if s.llm_gateway_endpoint:  # same code path, but the call goes through the MLflow AI Gateway
            return ChatOpenAI(model=s.llm_gateway_endpoint, base_url=f"{s.mlflow_tracking_uri}/gateway/mlflow/v1",
                              api_key="unused", callbacks=[CostCallback(s.openai_model)], stream_usage=True,
                              reasoning_effort="none", **kwargs)  # chat-completions + tools needs reasoning off on this model
        return ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key or None,
                          callbacks=[CostCallback(s.openai_model)], stream_usage=True, timeout=120, max_retries=3, **kwargs)
    if provider in ("gemini", "google"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=s.gemini_model, temperature=0.0 if temperature is None else temperature,
                                      google_api_key=s.google_api_key or None,
                                      callbacks=[CostCallback(s.gemini_model)], **kwargs)
    raise ValueError(f"Unknown provider {provider!r}")
