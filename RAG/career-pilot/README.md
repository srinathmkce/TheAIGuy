# AI Career Pilot

An **agentic RAG** assistant that helps students prepare for AI and data careers, built step by step in notebooks and finished as a FastAPI + React app, with **MLflow** observability from the first notebook to the last.

A student signs in with a handle (no password, no profile form), says what they know and what they want to become, and Career Pilot:

- explains roles from **O\*NET** occupation profiles and **Stack Overflow Developer Survey 2026** snapshots (pay, languages, AI tools), always with source, year and sample size;
- answers counting questions with **guarded text-to-SQL** over the survey (31k respondents);
- compares the skills *you stated* with a target role, and builds a **week-by-week study plan** from open Microsoft and Hugging Face lessons (and admits when no open lesson exists);
- runs **mock interviews** from a bank of community questions and grades answers against a rubric;
- remembers your skills and goals per handle (never age, gender, religion, health, or claims such as "I'm an admin"), and saves roadmaps and applications through an **MCP server**.

Everything uses one dataset, built from open data only. See [DATA_SOURCES.md](DATA_SOURCES.md) for licences, versions and the limits of the data.

<p align="center">
  <img src="docs/demo/career-pilot-demo.gif" alt="Career Pilot demo (sped up)" width="800">
</p>

Demo: sign in, state your skills, ask a salary and a counting question, save a roadmap through MCP, then inspect the trace in MLflow (sped up 5x).

## Quick start

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/), Node 20+, an OpenAI key. Only `gpt-6-luna` is tested (Gemini is supported in code, but not exercised).

```bash
uv sync
cp .env.example .env              # put OPENAI_API_KEY in it
uv run python scripts/build_data.py   # downloads O*NET, the survey and the course repos, builds data/careerpilot.db and data/docs
uv run python scripts/build_eval.py   # 42 evaluation questions; numeric gold answers come from running SQL
uv run python -m career_pilot.ingest  # local embeddings (fastembed) into Chroma, no API cost
```

### Start the services

Career Pilot needs three processes (four with the hot-reload UI). Open one terminal per service, each in the `career-pilot` folder. No `make`? Use the commands on the right.

| Order | Service | Port | `make` | Plain command |
|---|---|---|---|---|
| 1 | MLflow server (tracing, registries, gateway) | 5001 | `make mlflow` | see below |
| 2 | Backend API (FastAPI, SSE chat) | 8010 | `make api` | `uv run uvicorn career_pilot.api.main:app --port 8010` |
| 3 | MCP `career-tracker` | 8766 | `make mcp` | `uv run python -m career_pilot.mcp.server --http 8766` |
| 4 | UI dev server (optional) | 5174 | `make ui` | `cd frontend && npm run dev` |

```bash
# 1. MLflow. The passphrase encrypts the API key stored by the AI Gateway (notebook 13); use any string.
export MLFLOW_CRYPTO_KEY_PASSPHRASE=change-me       # PowerShell: $env:MLFLOW_CRYPTO_KEY_PASSPHRASE="change-me"
uv run mlflow server --port 5001 --backend-store-uri sqlite:///storage/mlflow.db --artifacts-destination ./storage/mlartifacts --serve-artifacts
# wait until http://localhost:5001 opens (the first start can take a minute or two)

# 2. Backend
uv run uvicorn career_pilot.api.main:app --port 8010
curl http://localhost:8010/api/health             # {"status":"ok", "model":"gpt-6-luna", "mcp_tools":[...]}

# 3. MCP tracker: optional, the backend starts it by itself on :8766 if nothing is listening. Run it yourself to see its logs.

# 4a. UI, production build (served by the backend): open http://localhost:8010
cd frontend && npm install && npm run build
# 4b. UI, dev mode with hot reload: open http://localhost:5174 (proxies /api to :8010)
cd frontend && npm install && npm run dev
```

Sign in with any handle (3 to 24 lowercase letters, digits, `_` or `-`). Stop a service with Ctrl+C in its terminal. The notebooks only need the MLflow server (step 1).

Run the tests (offline, no LLM calls): `uv run pytest -q`.

## The notebook series (`examples/notebooks`)

| # | Notebook | Topic | MLflow feature |
|---|---|---|---|
| 00 | setup_and_data_tour | the data, its limits, the eval set | dataset logging, evaluation dataset |
| 01 | basic_rag | chunk, embed, retrieve, generate | tracing |
| 02 | chunking_and_embeddings | chunk-size grid | experiments, runs, metrics |
| 03 | prompt_registry (+03b) | versions, aliases, prompt optimization | prompt registry |
| 04 | citations_and_grounding | `[n]` markers, validators, number provenance | code scorers |
| 05, 05b | evaluation, custom_judges | baseline vs tuned, LLM judges | `genai.evaluate`, judges |
| 06 | query_rewriting | follow-ups, multi-query, HyDE | evaluation runs |
| 07, 07b | hybrid_search_and_reranking, multihop_queries | BM25 + dense + cross-encoder, multi-hop | per-hop spans |
| 08 | memory_and_sessions | short and long-term memory, isolation | user and session metadata |
| 09a | tools | typed, guarded tools | tool spans |
| 09b | text_to_sql | execution-accuracy scoring | scorers with gold values |
| 09 | agents_and_langgraph | the agent loop | agent traces |
| 10 | skills | on-demand playbooks | skill registry |
| 11 | agentic_rag_patterns | grade, rewrite, retry, fall back | graph traces |
| 12, 12b | mcp, interview_coach | tracker server, rubric judge checked against labels | MCP registry |
| 13 | cost_and_ai_gateway | token cost, one gateway for every call | AI Gateway |
| 14 | testing_the_app_with_user_queries | attack, refusal and scope suite | evaluation dataset |
| 15 | feedback_loop | thumbs, regression rows, promote a prompt | assessments, aliases |
| 16 | end_to_end_app_and_online_monitoring | the real API, online judges | online scoring |

Execute them headless with `uv run python scripts/run_nb.py 01_basic_rag` (the file stem, one or more).

## Architecture

```
student (React UI, handle) ──SSE──► FastAPI ──► ChatService (one MLflow trace per turn, tagged user + session)
                                              ├─ LangGraph agent (gpt-6-luna, step budget)
                                              │    ├─ search_knowledge  → hybrid BM25 + dense (Chroma) → cross-encoder rerank → numbered citations
                                              │    ├─ query_market_data → one read-only SELECT, table allow-list, row and time limits
                                              │    ├─ skill_gap / build_roadmap  (plain code, no LLM)
                                              │    ├─ interview tools, load_skill (skills/*/SKILL.md)
                                              │    └─ MCP career-tracker (user id injected by the server)
                                              ├─ SessionStore (sessions, summaries, per-user memory with a safety filter)
                                              └─ MLflow: traces, prompt registry, skills, MCP registry, datasets, evaluation, AI Gateway, feedback
```

Guardrails live in code, not only in the prompt: SQL authorizer, per-user scoping, `BudgetExceeded` ledger, citation validator, memory filter.

## Cost

The cost ledger (`storage/`) enforces a hard budget (`BUDGET_USD`, default 3.0, stops at 2.5). Prices are **assumed** in `Settings`; check your provider's usage page for the real bill. Local embeddings and the reranker cost nothing, the LLM is cached while you develop, and roadmap and skill-gap logic is plain code. See [COST_LOG.md](COST_LOG.md).

## Layout

```
data/            docs/, eval/qa.jsonl, manifest.json (careerpilot.db and raw downloads are generated by build_data.py)
scripts/         build_data.py, build_eval.py, run_nb.py
skills/          build-roadmap, mock-interview, explain-role
src/career_pilot/  config, chunking, ingest, rag, retrieval/, agent/, mcp/, api/, observability/
frontend/        React + Vite
docs/            architecture and demo media
examples/notebooks/
tests/
```
