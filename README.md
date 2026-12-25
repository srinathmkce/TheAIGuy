# TheAIGuy 🧪

**Hands-on AI/ML engineering experiments: LLMs, RAG, vision-language models, speech, MLOps and model deployment.**

Each folder here is a small, self-contained experiment. Most were built for videos on the **AI Paatshal** channel ([YouTube](https://www.youtube.com/@AIPaatshal) · [Instagram](https://www.instagram.com/aipaatshal)). They use real datasets (CORD-v2, Wikipedia, ChartQA) rather than toy examples, and they measure results instead of just running demos.

---

## 🗺️ Repository map

| Area | Experiment | What you'll learn | Type |
|---|---|---|---|
| **RAG** | [RAG Pipeline Series](RAG/chat-with-doc/rag-notebooks) | Build RAG from first principles over 14 notebooks: chunking, BM25, embeddings, hybrid search, re-ranking, agentic RAG with LangGraph, MLflow evaluation | Notebook course |
| | [Acme Assistant (Agentic RAG)](RAG/acme-assistant) | Enterprise agentic RAG chatbot over one HR/IT/Finance knowledge base: 20 notebooks (reranking, query rewriting, multi-hop, memory, tools, skills, MCP, evaluation) plus a FastAPI + React app, with MLflow 3.19 tracing, prompt/skill/MCP registries, AI Gateway and cost tracking | Notebook series + full-stack app |
| | [AI Career Pilot (Agentic RAG)](RAG/career-pilot) | Agentic RAG career coach for AI/ML students built on open data only (O*NET, Stack Overflow Developer Survey 2026, open course repos): 22 notebooks (hybrid search + rerank, guarded text-to-SQL, memory, skills, MCP, evaluation, AI Gateway, cost tracking) plus a FastAPI + React app, all traced in MLflow 3.19 with `gpt-6-luna` for under $3 | Notebook series + full-stack app |
| **Computer Vision** | [Invoice Extraction with VLMs](ComputerVision/invoice_extraction) | 9-part series: baseline, metrics, vLLM inference, Unsloth fine-tuning of Qwen-VL on CORD-v2 | Notebooks + video series |
| | [OpenAI Invoice Extraction + MLflow](ComputerVision/openai_invoice_extraction) | Compare GPT-5-mini and GPT-5-nano with MLflow prompt versioning, tracing and evaluation | Notebook |
| | [Doubleword Batch Invoice Extraction](ComputerVision/doubleword) | Batch invoice extraction on CORD-v2 using Qwen3-VL-235B through the Doubleword batch API | Notebook |
| | [Qwen2.5-VL Information Retrieval](ComputerVision/information_retrieval) | Zero-shot invoice field extraction with Qwen2.5-VL-7B-Instruct | Notebook |
| | [Grocery Flyer Annotator](ComputerVision/data_annotation) | Auto-label promotions in PDF flyers with Gemini or GPT bounding boxes | CLI script |
| | [Surya OCR](ComputerVision/OCR) | Text detection with the Surya OCR toolkit | Notebook |
| **NLP** | [Wikipedia Classification at Scale](NLP/experiments/classification) | Classify Wikipedia articles with GPT-3.5: sequential calls, LangChain batching, OpenAI Batch API, with cost and time compared | Notebooks |
| | [Open LLMs for Classification](NLP/llms) | Mistral-7B served with TGI on RunPod, zero-shot and few-shot prompting | Notebooks |
| | [Clustering & Keywords](NLP/clustering) | K-Means document clustering and keyword extraction on Wikipedia | Notebooks |
| | [MLflow GenAI Examples](NLP/mlflow_examples) | Prompt optimisation, logging LangChain models from code, prompt registry, dataset tracking | Notebooks + scripts |
| | [YouTube Chatbot](NLP/youtube-chatbot) | Chat with any YouTube video's transcript (FastAPI + React + GPT-4o-mini) | Full-stack app |
| **Speech** | [Streaming ASR Chatbot](Speech/nemotron-streaming) | Live mic transcription with Nemotron 3.5 ASR streaming (FastAPI WebSocket + React AudioWorklet) | Full-stack app |
| | [Nemotron ASR Benchmark](Speech/nemotron-offline) | Streaming transcription, plus a WER/CER/MER/WIL benchmarking toolkit | Scripts + Streamlit UI |
| | [Synthetic Speech Dataset (Kokoro TTS)](Speech/kokoro-tts) | Wikipedia text → Kokoro TTS → noise augmentation, producing an ASR training dataset | Pipeline |
| | [Meta Omnilingual](Speech/meta-omnilingual) | Docker setup for a containerised speech API *(work in progress)* | Dockerfile |
| **Deployment** | [Superlinked Inference Engine (SIE)](Deployment/sie) | Serve embeddings, reranking and extraction through one API, compared with sentence-transformers | Scripts |
| **Benchmark** | [Weight-Space Programming on ChartQA](Benchmark/wsp) | An LLM agent edits a VLM's weights directly (no training) to raise its ChartQA score, with every step tracked in MLflow | Research experiment |

---

## 📚 Highlights

### 🔎 RAG: from first principles to agents
[`RAG/chat-with-doc/rag-notebooks`](RAG/chat-with-doc/rag-notebooks) is a complete course. All 14 notebooks run against one real 58-page document ([`rag.pdf`](RAG/chat-with-doc/dataset/rag.pdf)), so you can compare results from one notebook to the next.

- **Retrieval (1–10):** loading → chunking → TF-IDF/BM25 → dense embeddings → Chroma → metadata filtering → hybrid search with RRF → retrieval metrics (MRR, NDCG) → cross-encoder re-ranking
- **Generation & agents (11–13):** Gradio RAG app → tool-calling agent (document + web search) → stateful LangGraph agent with memory
- **Observability (14):** MLflow prompt registry, traces and LLM-as-judge evaluation

### 🏢 Acme Assistant: an agentic RAG app with MLflow observability
[`RAG/acme-assistant`](RAG/acme-assistant) goes from basic RAG to a production-style assistant. Employees ask HR, IT and Finance questions; the agent retrieves policies (hybrid search + cross-encoder rerank), queries their own HR record, opens tickets over MCP, cites its sources and remembers context per user.

<p align="center">
  <a href="RAG/acme-assistant/docs/media/acme-assistant-demo.mp4">
    <img src="RAG/acme-assistant/docs/media/acme-assistant-demo.gif" alt="Acme Assistant demo" width="800">
  </a>
</p>

- **Notebooks (00–16):** chunking, prompt registry, citations, evaluation and custom judges, query rewriting, multi-hop, memory, tools, LangGraph agents, skills, MCP, cost and AI Gateway, feedback loop, online monitoring
- **App:** FastAPI (SSE streaming) + React UI, LangChain with OpenAI/Gemini, every step traced in MLflow
- **Run it:** `uv sync`, start MLflow on port 5001, `uv run python -m agentic_rag.ingest`, then `uv run uvicorn agentic_rag.api.main:app` (details in its README)

### 🎓 AI Career Pilot: agentic RAG on open career data
[`RAG/career-pilot`](RAG/career-pilot) is a second agentic RAG app, this time for students planning an AI/ML career. A student signs in with a handle, says what they know, and the agent explains roles from O*NET and the Stack Overflow Developer Survey, answers counting questions with guarded text-to-SQL, compares skills with a target role, builds a week-by-week study plan from open course lessons, runs mock interviews, and saves roadmaps to a tracker over MCP.

<p align="center">
  <img src="RAG/career-pilot/docs/demo/career-pilot-demo.gif" alt="AI Career Pilot demo" width="800">
</p>

- **Notebooks (00-16):** the same topics as Acme, one dataset throughout, with licences and limits listed in `DATA_SOURCES.md`
- **App:** FastAPI (SSE) + React, LangGraph agent, MCP `career-tracker` server, per-user memory with a safety filter, one MLflow trace per chat turn with cost
- **Run it:** `uv sync`, `uv run python scripts/build_data.py`, `uv run python -m career_pilot.ingest`, start MLflow on port 5001, then `uv run uvicorn career_pilot.api.main:app --port 8010` (details in its README)

### 🧾 Invoice extraction with vision-language models
Several experiments use the **CORD-v2** receipt dataset, so you can compare approaches directly:

| Approach | Folder |
|---|---|
| Open-source VLM baseline → vLLM → Unsloth fine-tuning | [`invoice_extraction`](ComputerVision/invoice_extraction) ([video series](https://youtu.be/ijoL0J9wqVM)) |
| Zero-shot Qwen2.5-VL-7B | [`information_retrieval`](ComputerVision/information_retrieval) |
| OpenAI GPT-5 models with MLflow tracking | [`openai_invoice_extraction`](ComputerVision/openai_invoice_extraction) |
| Large-scale batch inference (Qwen3-VL-235B) | [`doubleword`](ComputerVision/doubleword) |

### 🎙️ Speech end to end
The speech folders cover a full loop: **generate** training audio ([Kokoro TTS](Speech/kokoro-tts)), **benchmark** ASR quality ([Nemotron offline](Speech/nemotron-offline)), and **serve** real-time transcription ([Nemotron streaming](Speech/nemotron-streaming)).

### 🧠 Weight-space programming
[`Benchmark/wsp`](Benchmark/wsp) is a research experiment. Instead of fine-tuning, an LLM agent inspects activations, finds behaviour directions, and edits the weights of **Qwen3.5-0.8B** directly. After each edit it re-runs a locked ChartQA benchmark. It supports OpenAI models or a self-hosted **Qwen3.8-27B via vLLM** as the agent, and includes the results of an H100 run.

---

## 🚀 Getting started

```bash
git clone https://github.com/srinathmkce/TheAIGuy.git
cd TheAIGuy
```

Each experiment is **independent**, with its own dependencies. Go into the folder you want and follow its local README.

**Common conventions**

- **Python env:** most projects use [uv](https://github.com/astral-sh/uv). Inside a project folder, run `uv sync`, then `uv run ...`. Older notebooks install packages with `!pip install` cells.
- **API keys:** put them in a `.env` file inside the project folder (it is git-ignored). Typical keys are `OPENAI_API_KEY`, `GOOGLE_API_KEY` and `HF_TOKEN`.
- **MLflow:** several experiments log to a local tracking server:
  ```bash
  mlflow server --host 127.0.0.1 --port 8080   # check each README for the expected port
  ```
- **Hardware:** the VLM, ASR and fine-tuning experiments need a CUDA GPU (cloud GPUs such as RunPod work well). The API-based experiments (OpenAI, Gemini) run on any laptop.

---

## 📁 Structure

```
TheAIGuy/
├── RAG/              # RAG course (14 notebooks) + Acme Assistant and AI Career Pilot agentic RAG apps
├── ComputerVision/   # VLM invoice extraction, OCR, LLM-based data annotation
├── NLP/              # classification at scale, open LLMs, clustering, MLflow, YouTube chatbot
├── Speech/           # Nemotron ASR (streaming + benchmark), Kokoro TTS dataset generation
├── Deployment/       # Superlinked Inference Engine (SIE)
└── Benchmark/        # weight-space programming on ChartQA
```

---

## 🛠️ Tech stack

**Models:** Qwen2.5/3-VL, Qwen3.5, Mistral-7B, GPT-5 family, Gemini, NVIDIA Nemotron ASR, Kokoro TTS
**Frameworks:** LangChain, LangGraph, Hugging Face Transformers, sentence-transformers, Unsloth, scikit-learn
**Serving:** vLLM, TGI, FastAPI, SIE, Docker
**Retrieval:** Chroma, BM25, cross-encoder re-rankers
**MLOps:** MLflow (tracking, tracing, prompt registry, GenAI evaluation)
**UI:** Gradio, Streamlit, React + Vite

---

## 🤝 Contributing & feedback

Found a bug or have an idea for an experiment? Open an [issue](https://github.com/srinathmkce/TheAIGuy/issues) or a pull request.

If this repo helped you, please ⭐ star it and follow **AI Paatshal** for the videos behind these experiments.
