# RAG

Three Retrieval-Augmented Generation projects, from a first-principles course to two full agentic apps. Each folder is independent, with its own dependencies and README.

| | [chat-with-doc](chat-with-doc) | [acme-assistant](acme-assistant) | [career-pilot](career-pilot) |
|---|---|---|---|
| **Use case** | Ask questions of one long PDF | Employee help desk: HR, IT and Finance policies | Career coach for AI and data roles |
| **Data** | One 58-page PDF (`rag.pdf`) | Synthetic company knowledge base: 25 policies, an employee database, a 44-question eval set | Open data: O\*NET roles, Stack Overflow survey 2026 (31k respondents), Microsoft and Hugging Face lessons |
| **Format** | 14 notebooks | 20 notebooks plus a FastAPI + React app | 22 notebooks plus a FastAPI + React app |
| **Retrieval** | Chunking, BM25, dense, hybrid (RRF), re-ranking | Hybrid search, cross-encoder rerank, query rewriting, multi-hop | Hybrid search over role and lesson docs, guarded text-to-SQL over the survey |
| **Agent** | Tool-calling agent, LangGraph agent with memory | LangGraph agent with tools, skills, MCP ticketing, per-user memory | Agent with skills, MCP server for roadmaps, mock interviews, per-user memory |
| **MLflow** | Prompt registry, traces, LLM-judge evaluation | Traces, prompt, skill and MCP registries, evals, feedback, AI Gateway, cost | Same set, plus online monitoring and AI Gateway |
| **LLM** | Gemini | `gpt-6-luna` via LangChain (Gemini supported in code) | `gpt-6-luna` via LangChain (Gemini supported in code) |

## 1. chat-with-doc: RAG from first principles
[`chat-with-doc`](chat-with-doc/rag-notebooks) builds a RAG system one concept per notebook, all on the same PDF so results are comparable from one notebook to the next. It starts with hand-rolled components, then shows the production tool that replaces each one.

- **Retrieval (1–10):** loading, chunking, TF-IDF/BM25, dense embeddings, Chroma, metadata filtering, hybrid search, retrieval metrics (MRR, NDCG), cross-encoder re-ranking
- **Generation and agents (11–13):** Gradio chat app, tool-calling agent, LangGraph agent with memory
- **Observability (14):** MLflow tracing and evaluation

Start here if you are new to RAG.

## 2. acme-assistant: an enterprise help desk
[`acme-assistant`](acme-assistant) is an assistant for company policies. It answers from documents with citations, looks up the caller's own HR record with a read-only SQL tool, opens tickets through an MCP server, and refuses prompt-injection attempts. Memory and data access are isolated per user.

<p align="center">
  <a href="acme-assistant/docs/media/acme-assistant-demo.mp4"><img src="acme-assistant/docs/media/acme-assistant-demo.gif" alt="Acme Assistant demo" width="700"></a>
</p>

Start here if you want to see how retrieval quality, evaluation and observability fit together in one app.

## 3. career-pilot: an agentic RAG app on open data
[`career-pilot`](career-pilot) helps students plan an AI career. It explains roles with sources, answers counting questions through guarded text-to-SQL, compares your skills to a target role, builds a week-by-week study plan from open lessons (and says so when none exists), and runs mock interviews graded against a rubric.

<p align="center">
  <img src="career-pilot/docs/demo/career-pilot-demo.gif" alt="Career Pilot demo" width="700">
</p>

Start here if you want a real-data example that mixes document retrieval, structured data and tools.

## Suggested order
1. `chat-with-doc` for the retrieval basics and the agent loop.
2. `acme-assistant` for reranking, query rewriting, memory, skills, MCP and the full MLflow toolset.
3. `career-pilot` for the same ideas applied to open data and text-to-SQL.

## Running any of them
Each project has its own README. In general:

```bash
cd <project>
uv sync                      # or pip install -r requirements.txt for chat-with-doc
cp .env.example .env         # add your API key (chat-with-doc uses Gemini; the apps use OpenAI)
```

The two apps also need an MLflow server (port 5001) and a one-time ingest step; the exact commands are in their READMEs.
