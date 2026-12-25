"""Token + cost ledger with a hard budget guard (CLAUDE.md: never exceed $3 in total)."""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from .config import get_settings

_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def _ledger():
    s = get_settings()
    return s.storage_dir / "cost_ledger.jsonl"


def total_cost() -> dict[str, float]:
    p = _ledger()
    tin = tout = 0
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            tin += r["input_tokens"]
            tout += r["output_tokens"]
    s = get_settings()
    usd = tin / 1e6 * s.price_in_per_m + tout / 1e6 * s.price_out_per_m
    return {"input_tokens": tin, "output_tokens": tout, "usd": round(usd, 4)}


def record(input_tokens: int, output_tokens: int, model: str, tag: str = "") -> None:
    s = get_settings()
    with _lock:
        with _ledger().open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "model": model, "tag": tag,
                                "input_tokens": input_tokens, "output_tokens": output_tokens}) + "\n")
        if total_cost()["usd"] > s.budget_usd:
            raise BudgetExceeded(f"Budget guard hit: {total_cost()} > ${s.budget_usd}")


def check_budget() -> None:
    if total_cost()["usd"] > get_settings().budget_usd:
        raise BudgetExceeded(f"Budget guard hit: {total_cost()}")


class CostCallback(BaseCallbackHandler):
    """LangChain callback that writes real (non-cached) usage to the ledger."""

    def __init__(self, model: str):
        self.model = model

    def on_llm_start(self, *a: Any, **k: Any) -> None:
        check_budget()

    def on_llm_end(self, response, **kwargs: Any) -> None:
        usage = (response.llm_output or {}).get("token_usage") or {}
        if not usage:
            for gens in response.generations:
                for g in gens:
                    um = getattr(getattr(g, "message", None), "usage_metadata", None)
                    if um:
                        usage = {"prompt_tokens": um["input_tokens"], "completion_tokens": um["output_tokens"]}
        if usage:
            record(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), self.model)
