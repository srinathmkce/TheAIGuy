# Cost log

Model: `gpt-6-luna` only. Hard budget: **$3.00** (the app guard stops at $2.50).

| Item | Value |
|---|---|
| LLM input tokens (ledger, whole build) | 1,196,325 |
| LLM output tokens | 135,347 |
| Estimated spend | **$1.74** |

**Caveat:** the price is *assumed* ($1 per 1M input, $4 per 1M output; see `Settings`). The real gpt-6-luna price was not available to us, so check your provider's usage page for the true figure. If the real price were double the assumed one, the total would be about $3.48, so verify it. Treat $1.74 as an estimate, not a bill.

Where the tokens went (roughly): the agent, judge and evaluation runs in notebooks 05, 09b, 11, 12b, 14, 15 and 16 dominate. Notebooks 00, 02, 07 (retrieval grids) and the roadmap/skill-gap logic cost nothing, because embeddings and the reranker run locally and the roadmap is plain code.

How the spend is kept low (all part of the code you can reuse):

- `cost.py` ledger with `BudgetExceeded`, written for every call.
- LLM responses cached in `storage/llm_cache.db`, so re-running a notebook is free.
- Small, fixed evaluation set (42 questions) with gold answers computed from the data.
- Local embeddings (bge-small) and local cross-encoder reranker.

Note: notebook 02 embeds ~15k chunks on CPU and takes about 25 minutes; it costs no tokens.
