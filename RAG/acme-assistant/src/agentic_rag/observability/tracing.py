"""One-call MLflow setup used by the app and every notebook."""
from __future__ import annotations

import os

import mlflow

from ..config import get_settings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "300")


def setup_mlflow(experiment: str | None = None, autolog: bool = True) -> str:
    s = get_settings()
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    exp = mlflow.set_experiment(experiment or s.mlflow_experiment)
    if autolog:
        mlflow.langchain.autolog()
    return exp.experiment_id
