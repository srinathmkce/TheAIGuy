# Architecture

![Career Pilot architecture](architecture.png)

(Editable source: `architecture_diagram.html`.)

## Request flow

1. **UI** (React/Vite, served by FastAPI after `npm run build`) sends `POST /api/chat` with an `X-User-Id` handle. The handle is validated (`^[a-z0-9][a-z0-9_-]{2,23}$`); there are no profiles.
2. **ChatService** loads the user's session history and memory facts, and fills the `career-agent-system` prompt from the MLflow prompt registry.
3. A LangGraph agent (`create_agent`, gpt-6-luna via LangChain) chooses tools. `user_id` is injected server-side and never appears in tool arguments.
4. Tools:
   - `search_knowledge`: hybrid (BM25 + dense, RRF) retrieval, cross-encoder rerank, `[n]` citations, filter by doc type.
   - `describe_data` / `query_market_data`: guarded SELECT over the survey and O*NET tables (authorizer allow-list, read-only connection, 30 rows, 8 s limit).
   - `skill_gap`, `build_roadmap`: deterministic code over the role→competency map and lesson tags.
   - `get_interview_question`, `get_reference_answer`: interview bank.
   - `load_skill`: SKILL.md instructions from the skill registry (build-roadmap, mock-interview, explain-role).
   - MCP `career-tracker`: `save_roadmap`, `log_application`, `schedule_mock_interview`, `list_progress`.
5. The answer streams back as SSE (tokens, tool events, citations, sources, trace id). New career facts are extracted, filtered (`_UNSAFE_FACT` rejects authority claims and protected attributes) and stored as per-user memory.
6. Thumbs feedback calls `mlflow.log_feedback` as a HUMAN assessment on the trace.

## MLflow touch points

Tracing (user/session metadata), experiments and runs, datasets, prompt registry (aliases), skill registry, MCP registry, AI Gateway endpoint `career-chat`, `genai.evaluate` with code and LLM judges, feedback assessments, cost per trace, online scorers.

## Data

O*NET 31.1, Stack Overflow Developer Survey 2026, Microsoft AI/ML/GenAI-For-Beginners, Hugging Face course, two open interview-question repos. Licences and the editorial layers (role map, competency tags, lesson hours) are documented in `DATA_SOURCES.md`.
