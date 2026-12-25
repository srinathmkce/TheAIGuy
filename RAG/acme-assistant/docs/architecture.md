# Architecture: Acme Assistant (agentic RAG + MLflow)

End-to-end view of the system, from the policy documents to the user's browser and back into MLflow.
The diagrams are Mermaid, so they render on GitHub and in the VS Code Markdown preview.

![Acme Assistant architecture](architecture.png)

The picture above is generated from [architecture_diagram.html](architecture_diagram.html). To re-render it, run headless Edge:
`msedge --headless=new --force-device-scale-factor=1.5 --window-size=1900,1450 --screenshot=docs/architecture.png file:///<path>/docs/architecture_diagram.html`

Contents
1. [System overview](#1-system-overview)
2. [Offline pipeline: data to index](#2-offline-pipeline-data-to-index)
3. [Online request flow (one chat turn)](#3-online-request-flow-one-chat-turn)
4. [Inside the retrieval stage](#4-inside-the-retrieval-stage)
5. [MLflow observability and improvement loop](#5-mlflow-observability-and-improvement-loop)
6. [Component to code map](#6-component-to-code-map)

---

## 1. System overview

```mermaid
flowchart TB
    subgraph CLIENT["Client"]
        UI["React + Vite chat UI<br/>user picker, streaming answer,<br/>tool chips, citations, source panel,<br/>thumbs up/down, memory panel"]
    end

    subgraph API["FastAPI backend (api/main.py)"]
        AUTH["X-User-Id auth<br/>(401 if unknown)"]
        ROUTES["/api/chat (SSE) · /sessions · /memory<br/>/feedback · /users · /config · /health"]
    end

    subgraph AGENT["Agent layer (agent/)"]
        SVC["ChatService<br/>one traced chat_turn per message"]
        LG["LangGraph agent<br/>create_agent, recursion limit 14"]
        MEM["SessionStore (SQLite app.db)<br/>sessions, messages, long-term facts<br/>all scoped by user_id"]
        SK["Skills loader<br/>progressive disclosure"]
    end

    subgraph TOOLS["Tools"]
        T1["search_policies<br/>RAG with citations"]
        T2["query_employee_db<br/>read-only, own row only"]
        T3["calculate_leave_entitlement"]
        T4["load_skill"]
        T5["create_ticket · get_ticket_status<br/>list_my_tickets (via MCP)"]
    end

    subgraph RAG["Retrieval layer (retrieval/, rag.py)"]
        RW["Query rewrite<br/>standalone, multi-query, HyDE, decompose"]
        HY["Hybrid search<br/>BM25 + dense, RRF fusion"]
        RR["Cross-encoder reranker"]
        MH["Multi-hop<br/>iterative retrieval per hop"]
    end

    subgraph DATA["Data stores"]
        CH[("Chroma vector store<br/>policy chunks + metadata")]
        POL[/"data/policies/*.md<br/>25 Acme documents"/]
        EMP[("employees.db<br/>14 employees")]
        TKT[("tickets.db")]
    end

    subgraph MCPS["MCP server (acme-hr-tickets, FastMCP, :8765)"]
        MCPT["ticket tools"]
    end

    subgraph LLMS["LLM and models"]
        LLM["LangChain chat model<br/>OpenAI gpt-6-luna (tested)<br/>Gemini (supported)"]
        GWY["MLflow AI Gateway<br/>endpoint acme-chat (optional)"]
        EMB["Local models (fastembed)<br/>bge-small embeddings,<br/>MiniLM reranker"]
    end

    subgraph MLF["MLflow 3.19 server (:5001)"]
        TR["Tracing<br/>user + session metadata"]
        PR["Prompt registry<br/>8 prompts, aliases"]
        SR["Skill registry"]
        MR["MCP registry"]
        EV["Evaluation runs,<br/>datasets, scorers, judges"]
        FB["Feedback / assessments<br/>HUMAN, LLM_JUDGE, CODE"]
        ON["Online scorers"]
        CO["Cost and token tracking"]
    end

    UI -- "HTTP + SSE" --> AUTH --> ROUTES --> SVC
    SVC <--> MEM
    SVC --> LG
    LG <--> LLM
    LLM -. "optional route" .-> GWY
    LG --> T1 & T2 & T3 & T4 & T5
    T1 --> RW --> HY --> RR
    RW -.-> MH
    HY --> CH
    HY --> EMB
    RR --> EMB
    T2 --> EMP
    T4 --> SK
    T5 --> MCPT --> TKT
    POL -. "ingest (offline)" .-> CH

    SVC -. "spans" .-> TR
    LG -. "spans" .-> TR
    SVC -- "get_prompt" --> PR
    SK -- "pull" --> SR
    MCPT -. "registered" .-> MR
    UI -- "feedback" --> ROUTES -- "log_feedback" --> FB
    TR --> ON
    TR --> EV
    LLM -. "token usage" .-> CO
```

---

## 2. Offline pipeline: data to index

Run once (or whenever the policies change). Nothing here calls a paid model, since embeddings are local.

```mermaid
flowchart LR
    A["scripts/build_dataset.py"] --> B[/"data/policies/*.md<br/>front matter: doc_id, title,<br/>department, effective_date, status"/]
    A --> C[("data/employees.db<br/>+ my_employee view")]
    D["scripts/build_eval_set.py"] --> E[/"data/eval/qa.jsonl<br/>44 questions:<br/>21 single, 12 multi-hop,<br/>6 tool, 5 unanswerable"/]
    B --> F["chunking.py<br/>split by heading section,<br/>keep doc_id, section, status"]
    F --> G["embeddings.py<br/>BAAI/bge-small-en-v1.5"]
    G --> H[("Chroma index<br/>storage/chroma")]
    F --> I["BM25 index<br/>built in memory from chunks"]
    E --> J["MLflow evaluation dataset<br/>(dataset logging)"]
    K["prompts/defaults.py"] --> L["MLflow prompt registry<br/>register_defaults()"]
    M["skills/*/SKILL.md"] --> N["MLflow skill registry"]
    O["mcp/server.py"] --> P["MLflow MCP registry"]
```

---

## 3. Online request flow (one chat turn)

```mermaid
sequenceDiagram
    autonumber
    actor U as User (browser)
    participant UI as React UI
    participant API as FastAPI
    participant S as ChatService
    participant ST as SessionStore
    participant PR as Prompt registry
    participant AG as LangGraph agent
    participant LLM as gpt-6-luna
    participant TL as Tools
    participant MC as MCP server
    participant ML as MLflow

    U->>UI: "How many vacation days do I have left?"
    UI->>API: POST /api/chat (X-User-Id, message, session_id)
    API->>API: validate user (401 if unknown)
    API->>S: stream(user, session, message)
    S->>ST: create or verify session (owned by user)
    S->>ML: open trace "chat_turn" (user + session metadata)
    S->>ST: load summary, recent history, user's long-term facts
    S->>PR: get_prompt("acme-agent-system")
    S->>AG: build agent (tools + system prompt with skills list and memory)
    AG->>LLM: messages + tool schemas
    LLM-->>AG: tool call: load_skill("leave-calculation")
    AG->>TL: load_skill
    TL-->>AG: skill body (instructions)
    AG-->>UI: SSE tool_start / tool_end (shown as chips)
    AG->>LLM: continue
    LLM-->>AG: tool call: query_employee_db(SELECT ... FROM my_employee)
    AG->>TL: query (user_id injected server-side, SELECT-only authorizer)
    TL-->>AG: [{leave_balance_days: 24}]
    opt policy question
        LLM-->>AG: tool call: search_policies(query)
        AG->>TL: search_policies
        TL-->>AG: numbered sources [1]..[n] with doc_id, section, score
    end
    opt ticket request
        LLM-->>AG: tool call: create_ticket(...)
        AG->>MC: MCP call (user_id injected)
        MC-->>AG: ticket id
    end
    LLM-->>AG: final answer tokens, with [n] citation markers
    AG-->>UI: SSE token stream (live typing)
    S->>S: validate citations (drop markers not in sources)
    S->>ST: extract safe long-term facts, save messages + citations + tools
    S->>ML: set tags (prompt version, tool count, citations), close trace
    S-->>UI: SSE final (answer, citations, sources, trace_id)
    UI-->>U: answer + citation chips + source panel
    U->>UI: thumbs up/down
    UI->>API: POST /api/feedback (trace_id)
    API->>ML: log_feedback (HUMAN assessment)
```

---

## 4. Inside the retrieval stage

Which steps run is controlled by `RagConfig` (notebooks 01 to 07b show each switch on its own).

```mermaid
flowchart TB
    Q["User question + history"] --> RW{"rewrite on?"}
    RW -- "yes" --> R1["Standalone rewrite<br/>resolve 'it', 'that policy'"]
    R1 --> R2{"strategy"}
    R2 -- "multi_query" --> MQ["3 paraphrases"]
    R2 -- "hyde" --> HD["hypothetical answer<br/>as the search query"]
    R2 -- "decompose" --> DC["sub-questions<br/>(multi-hop)"]
    RW -- "no" --> SQ["original query"]
    R1 --> SQ
    MQ --> SQ
    HD --> SQ
    DC --> SQ

    SQ --> V["Dense search<br/>Chroma, top pool=15"]
    SQ --> B["BM25 keyword search<br/>top pool=15"]
    F1["Filters:<br/>status=active (hides superseded docs),<br/>optional department"] -.-> V
    F1 -.-> B
    V --> RRF["Reciprocal Rank Fusion"]
    B --> RRF
    RRF --> RK{"rerank on?"}
    RK -- "yes" --> CE["Cross-encoder rescoring<br/>MiniLM, keep top k=5"]
    RK -- "no" --> TOPK["top k"]
    CE --> TH{"min_score?"}
    TOPK --> TH
    TH --> CIT["Numbered citations<br/>[1] doc_id, title, section, snippet, score"]
    CIT --> GEN["Generate answer<br/>with 'answer only from sources' prompt"]
    GEN --> NF{"supported?"}
    NF -- "no" --> REF["Refusal:<br/>'I couldn't find that in the knowledge base'"]
    NF -- "yes" --> OUT["Answer with [n] markers"]

    DC -. "per hop" .-> HOP["Multi-hop loop<br/>retrieve, read evidence,<br/>derive next question, stop at hop limit"]
    HOP --> CIT
```

---

## 5. MLflow observability and improvement loop

```mermaid
flowchart LR
    subgraph RUN["Runtime (every request)"]
        APP["Acme Assistant"]
    end
    subgraph OBS["Captured in MLflow"]
        T["Traces<br/>chat_turn, retrieve, LLM, tool spans,<br/>per-hop spans, user + session"]
        C["Cost and tokens<br/>per trace and per run"]
        P["Prompt version<br/>tag on each trace"]
    end
    subgraph ASSESS["Assessments"]
        H["HUMAN<br/>thumbs + comment"]
        J["LLM_JUDGE<br/>Correctness, Groundedness,<br/>Guidelines, Safety, custom judges"]
        K["CODE scorers<br/>gold_doc_recall, has_citation,<br/>valid_citations, refusal_correct,<br/>used_expected_tool, hop_count"]
    end
    subgraph IMPROVE["Improve and promote"]
        DS["Evaluation dataset<br/>(grows from rejected traces)"]
        EVAL["mlflow.genai.evaluate<br/>compare runs"]
        OPT["Prompt change / optimize_prompts<br/>retriever or skill change"]
        ALIAS["Promote with alias<br/>production"]
    end

    APP --> T --> C
    APP --> P
    T --> J
    T --> K
    APP -- "feedback API" --> H
    T -- "online scorers (sampled)" --> J
    H --> DS
    J --> DS
    K --> DS
    DS --> EVAL --> OPT --> ALIAS --> APP
```

---

## 6. Component to code map

| Component | Where | Notebook |
|---|---|---|
| Settings, provider switch | `src/agentic_rag/config.py`, `llm.py` | 00 |
| Chunking, embeddings, Chroma | `chunking.py`, `embeddings.py`, `vectorstore.py`, `ingest.py` | 01, 02 |
| Prompt registry | `prompts/defaults.py`, `prompts/registry.py` | 03, 03b |
| Citations and grounding | `rag.py` (`Citation`, `cited_numbers`, `NOT_FOUND`) | 04 |
| Evaluation and judges | `observability/evaluation.py` | 05, 05b |
| Query rewriting | `retrieval/rewrite.py` | 06 |
| Hybrid search and reranking | `retrieval/hybrid.py`, `retrieval/rerank.py` | 07 |
| Multi-hop | `retrieval/multihop.py` | 07b |
| Memory and sessions | `agent/memory.py` | 08 |
| Tools | `agent/tools.py` | 09a |
| Agent | `agent/service.py` | 09 |
| Skills | `agent/skills.py`, `skills/*/SKILL.md` | 10 |
| Agentic patterns | `rag.py`, `prompts` (relevance grader) | 11 |
| MCP server and client | `mcp/server.py`, `mcp/client.py` | 12 |
| Cost and AI Gateway | `cost.py`, `observability/gateway.py` | 13 |
| App test suite | `observability/evaluation.py` (`app_predict_fn`) | 14 |
| Feedback loop | `api/main.py` (`/feedback`), notebook 15 | 15 |
| API and UI | `api/main.py`, `frontend/src/` | 16 |

## Security boundaries

- **Identity:** the `X-User-Id` header is checked against the employee table, and `user_id` is injected into tools server-side. The model never supplies it.
- **Employee SQL:** a single `SELECT` on the `my_employee` view (the caller's own row), enforced by a SQLite authorizer.
- **Sessions and memory:** every row is keyed by `user_id`, so other users' sessions return 404.
- **Memory writes:** facts that claim authority or identity are rejected, which blocks memory poisoning.
- **Budget:** `cost.py` keeps a ledger and raises `BudgetExceeded` at $2.50.
