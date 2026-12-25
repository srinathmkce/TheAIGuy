"""MLflow AI Gateway helpers: one endpoint in front of the LLM provider(s).

The gateway keeps the API key on the server (encrypted), records every call as a trace with token usage/cost,
and lets us switch providers or add fallbacks without touching application code.
"""
from __future__ import annotations

from mlflow import MlflowClient
from mlflow.entities import GatewayEndpointModelConfig, GatewayModelLinkageType

from ..config import get_settings


def _store():
    return MlflowClient()._tracking_client.store


def ensure_endpoint(name: str = "career-chat", provider: str = "openai", model: str | None = None,
                    api_key: str | None = None, fallback_model: str | None = None) -> str:
    """Idempotently create secret -> model definition -> endpoint. Returns the OpenAI-compatible base URL."""
    s = get_settings()
    st = _store()
    model = model or s.openai_model
    try:
        st.get_gateway_endpoint(name=name)
    except Exception:
        key = api_key or s.openai_api_key
        sec = st.create_gateway_secret(secret_name=f"{name}-key", secret_value={"api_key": key}, provider=provider)
        md = st.create_gateway_model_definition(name=f"{name}-{model}", secret_id=sec.secret_id, provider=provider, model_name=model)
        cfgs = [GatewayEndpointModelConfig(model_definition_id=md.model_definition_id, linkage_type=GatewayModelLinkageType.PRIMARY)]
        st.create_gateway_endpoint(name=name, model_configs=cfgs, usage_tracking=True)
    return f"{s.mlflow_tracking_uri}/gateway/mlflow/v1"
