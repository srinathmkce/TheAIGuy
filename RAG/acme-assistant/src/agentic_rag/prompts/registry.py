"""MLflow Prompt Registry helpers with a local fallback so the app works offline."""
from __future__ import annotations

import logging
from functools import lru_cache

import mlflow

from ..config import get_settings
from .defaults import PROMPTS

log = logging.getLogger(__name__)


def register_defaults(alias: str = "production") -> dict[str, int]:
    """Register every default prompt (skips unchanged ones) and point `alias` at the latest version."""
    out = {}
    for name, template in PROMPTS.items():
        try:
            latest = mlflow.genai.load_prompt(f"prompts:/{name}@{alias}")
            if latest.template == template:
                out[name] = latest.version
                continue
        except Exception:
            pass
        v = mlflow.genai.register_prompt(name=name, template=template, commit_message="default prompt")
        mlflow.genai.set_prompt_alias(name, alias, v.version)
        out[name] = v.version
    return out


@lru_cache(maxsize=64)
def _load(name: str, alias: str) -> tuple[str, str]:
    try:
        p = mlflow.genai.load_prompt(f"prompts:/{name}@{alias}")
        return p.template, f"{name}@{alias}(v{p.version})"
    except Exception as e:  # registry not reachable / not registered yet
        log.debug("prompt registry fallback for %s: %s", name, e)
        return PROMPTS[name], f"{name}@local"


def get_prompt(name: str, alias: str = "production", **variables) -> str:
    template, _ = _load(name, alias)
    for k, v in variables.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def prompt_ref(name: str, alias: str = "production") -> str:
    return _load(name, alias)[1]


def clear_cache() -> None:
    _load.cache_clear()
