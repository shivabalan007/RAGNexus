<div align="center">

# 🤖 RAGNexus

### A multi-tenant, production-style RAG platform with Standard and Agentic (LangGraph) pipelines

Upload your documents, ask questions, and get **grounded answers with citations**, optionally backed by live web search.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_RAG-6C47FF)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-Cache-DC382D?logo=redis&logoColor=white)
![Celery](https://img.shields.io/badge/Celery-Workers-37814A?logo=celery&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 🎬 Demo

> 📌 **Add your demo video here.** Pick one option:

<!-- OPTION 1: Upload the .mp4 by dragging it into the GitHub editor, then paste the generated link on its own line below -->

<!-- https://github.com/user-attachments/assets/YOUR-VIDEO-ID -->
https://github.com/user-attachments/assets/b8b1529a-865a-4575-8156-8c60dc827ecb
<!-- OPTION 2: YouTube thumbnail that links to the video
[![RAGNexus Demo](docs/images/demo-thumbnail.png)](https://youtu.be/YOUR_VIDEO_ID)
-->

<!-- OPTION 3: Local file committed to the repo (keep it under 100 MB)
<video src="docs/demo/ragnexus-demo.mp4" controls width="100%"></video>
-->

<div align="center">

*Video coming soon*

</div>

---

## 📖 Table of Contents

- [What is RAGNexus?](#-what-is-ragnexus)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [How a Question Is Answered](#-how-a-question-is-answered)
- [Document Ingestion Flow](#-document-ingestion-flow)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [Evaluation](#-evaluation)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 💡 What is RAGNexus?

RAGNexus lets users build a private knowledge base from their own files and chat with it. Every answer is generated **only from retrieved evidence** and comes with **at most three clear citations**, so you can verify where the information came from.

It offers two ways to answer a question:

| | **Standard RAG** | **Agentic RAG** |
|---|---|---|
| **Flow** | Fixed: retrieve, rerank, generate | LangGraph workflow that decides what to do |
| **Source routing** | Documents only | Documents, web, or both |
| **Self-correction** | No | Grades evidence, rewrites the query and retries |
| **Verification** | Citation matching | Citation matching plus answer verification |
| **Best for** | Fast, predictable answers | Hard questions and fresh or external facts |

---

## ✨ Key Features

**Retrieval**
- 🔎 **Hybrid search**: dense vectors (pgvector) and BM25, merged with Reciprocal Rank Fusion
- 🎯 **Cross-encoder reranking** for the final top chunks
- 🧠 **Query rewriting**, multi-query expansion, parent expansion and contextual compression
- ✅ **Evidence sufficiency check** so the system abstains instead of guessing

**Agentic pipeline (LangGraph)**
- 🧭 Source router: documents, web or hybrid
- 📝 Retrieval grading and **corrective query rewrite** with retries
- 🌐 Optional **Tavily web search** (opt-in per request)
- 🛡️ Answer verification step

**Conversation**
- 💬 ChatGPT-style chat UI with history, rename and delete
- 🧵 **Conversation memory**: questions like "what did I ask first?" are answered straight from stored messages
- 📎 **Top-3 citations** with web sources preferred when web search was used
- 🔁 Idempotent requests, so a timeout never creates a duplicate answer

**Platform**
- 👥 Multi-tenant **workspaces** (personal and team) with roles and permissions
- 🔐 JWT authentication
- 📄 PDF, DOCX, CSV, HTML and TXT ingestion with several chunking strategies
- ⏳ Background ingestion with Celery, with **live status** (Pending, Processing, Indexed) in the UI
- ⚡ Redis caching for embeddings, retrieval, answers and web results
- 🗄️ Local or **S3** document storage
- 📊 Built-in evaluation tooling and observability hooks (OpenTelemetry)

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    User(["👤 User"]) --> UI

    subgraph Frontend
        UI["🖥️ Streamlit UI<br/>Login · Chat · Documents"]
    end

    UI -- "REST + JWT" --> API

    subgraph Backend["Backend: FastAPI"]
        API["🚪 API Layer<br/>auth · workspaces · ingestion · chat"]
        ORCH["🧩 RAG Orchestration Service<br/>intent routing · memory · caching · citations"]
        STD["⚙️ Standard RAG Pipeline"]
        AGT["🕸️ Agentic RAG<br/>LangGraph workflow"]
        RET["🔎 Retrieval Service<br/>Dense + BM25 + RRF + Rerank"]
        API --> ORCH
        ORCH --> STD
        ORCH --> AGT
        STD --> RET
        AGT --> RET
    end

    subgraph Async["Background processing"]
        BROKER[("Redis<br/>broker + cache")]
        WORKER["👷 Celery Worker<br/>load · chunk · embed · index"]
        BEAT["⏰ Celery Beat<br/>scheduled jobs"]
        BEAT --> BROKER
        BROKER --> WORKER
    end

    API -- "enqueue ingestion" --> BROKER

    subgraph Data["Data layer"]
        PG[("🐘 PostgreSQL + pgvector<br/>users · workspaces · chunks · vectors · chat history")]
        STORE[("📦 File storage<br/>Local or S3")]
    end

    RET --> PG
    ORCH --> PG
    WORKER --> PG
    WORKER --> STORE
    API --> STORE
    ORCH <--> BROKER

    subgraph External["External services"]
        LLM["🧠 LLM Provider<br/>OpenRouter · Groq · Ollama"]
        TAVILY["🌐 Tavily<br/>web search"]
    end

    STD --> LLM
    AGT --> LLM
    AGT -. "optional" .-> TAVILY
```

---

## 🔄 How a Question Is Answered

### 1. Intent routing (both pipelines)

Every message is first classified, so simple turns never trigger retrieval.

```mermaid
flowchart LR
    Q(["💬 User message"]) --> R{"Intent router"}
    R -- "greeting / small talk" --> G["General reply"]
    R -- "recall: 'what did I ask first?'" --> M["Memory reply<br/>from stored messages"]
    R -- "knowledge question" --> P{"Pipeline mode"}
    P -- Standard --> S["Standard RAG"]
    P -- Agentic --> A["Agentic RAG"]
```

### 2. Standard RAG

```mermaid
flowchart LR
    A(["Question"]) --> B["Resolve follow-ups<br/>into a standalone query"]
    B --> C["Hybrid retrieval<br/>Dense + BM25 → RRF"]
    C --> D["Cross-encoder<br/>rerank"]
    D --> E["LLM generates answer<br/>from evidence only"]
    E --> F["Citation mapping<br/>top 3 sources"]
    F --> G(["Answer + Sources"])
```

### 3. Agentic RAG (LangGraph)

```mermaid
flowchart TD
    Start(["Question"]) --> Route{"Source router"}

    Route -- "documents / hybrid" --> Retrieve["Retrieve from documents"]
    Route -- "explicit web request" --> Web

    Retrieve --> Grade{"Grade evidence<br/>sufficient?"}
    Grade -- "yes" --> Hybrid{"Hybrid route?"}
    Hybrid -- "no" --> Generate
    Hybrid -- "yes" --> Web
    Grade -- "no, retries left" --> Rewrite["Corrective<br/>query rewrite"]
    Rewrite --> Retrieve
    Grade -- "no, retries used<br/>and web enabled" --> Web

    Web["🌐 Tavily web search"] --> Generate["Generate answer<br/>+ top-3 citations"]
    Generate -- "abstained and web not tried yet" --> Web
    Generate --> Verify["Verify answer<br/>against evidence"]
    Verify --> End(["Answer + Sources"])
```

> When web results are used and the local documents were not sufficient, **only web sources are cited**, so private documents that merely share a keyword never appear as sources.

---

## 📥 Document Ingestion Flow

```mermaid
sequenceDiagram
    actor U as User
    participant UI as Streamlit UI
    participant API as FastAPI
    participant R as Redis (Celery broker)
    participant W as Celery Worker
    participant DB as PostgreSQL + pgvector
    participant FS as File Storage

    U->>UI: Upload PDF / DOCX / CSV / HTML / TXT
    UI->>API: POST /workspaces/{id}/documents/batch
    API->>FS: Save original file
    API->>DB: Create document (status = pending)
    API->>R: Enqueue ingestion job
    API-->>UI: 202 Accepted
    loop Every 3 seconds while pending
        UI->>API: GET documents
        API-->>UI: status
    end
    R->>W: Deliver job
    W->>DB: status = processing
    W->>FS: Read file
    W->>W: Load, chunk, embed
    W->>DB: Store chunks + vectors
    W->>DB: status = indexed
    UI->>API: GET documents
    API-->>UI: status = indexed ✅
```

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit |
| **API** | FastAPI, Pydantic, Uvicorn |
| **Agent orchestration** | LangGraph |
| **Database** | PostgreSQL 16 + pgvector, SQLAlchemy, Alembic |
| **Cache and broker** | Redis 7 |
| **Background jobs** | Celery (worker and beat) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **LLM providers** | OpenRouter, Groq, Ollama (configurable) |
| **Web search** | Tavily (optional) |
| **Storage** | Local disk or AWS S3 |
| **Deployment** | Docker, Docker Compose, AWS EC2 |
| **CI/CD** | GitHub Actions |

---

## 📁 Project Structure

```text
RAGNexus/
├── ui/                          # Streamlit app (app.py, api_client.py)
├── src/ragnexus/
│   ├── api/v1/endpoints/        # auth, workspaces, ingestion, chat, approvals
│   ├── application/             # auth, ingestion and workspace services
│   ├── rag/
│   │   ├── orchestration/       # service, prompts, citations, follow-up resolver
│   │   ├── routing/             # intent router, source (web/docs) router
│   │   └── query/               # reference-signal detection
│   ├── agentic/                 # LangGraph workflow, Tavily tool, verification, approvals
│   ├── retrieval/               # dense, BM25, fusion, reranker, pgvector search
│   ├── advance_retrieval/       # planner, multi-query engine, sufficiency
│   ├── ingestion/               # loaders and chunkers
│   ├── embeddings/              # embedding models
│   ├── llm/                     # provider clients
│   ├── memory/                  # conversation history and repository
│   ├── infrastructure/          # database, Redis cache, storage (local / S3)
│   ├── evaluation/              # datasets, metrics, judge, runner
│   └── observability/           # logging, tracing, middleware
├── workers/                     # Celery app and tasks
├── migrations/                  # Alembic migrations
├── scripts/                     # benchmarks and evaluation scripts
├── evals/datasets/              # ground-truth datasets
├── tests/unit/                  # unit tests
├── compose.yaml                 # local stack
├── compose.prod.yaml            # production stack
└── Dockerfile
```

---

## 🚀 Getting Started

### Prerequisites

- Docker and Docker Compose
- An API key for at least one LLM provider (OpenRouter or Groq), or a local Ollama install
- *(Optional)* A Tavily API key for web search

### 1. Clone

```bash
git clone https://github.com/<your-username>/RAGNexus.git
cd RAGNexus
```

### 2. Configure

Create a `.env` file in the project root (see [Configuration](#-configuration)).

### 3. Run

```bash
docker compose up --build
```

This starts PostgreSQL (pgvector), Redis, the API (migrations run automatically), the Celery worker and beat, and the UI.

### 4. Open

| Service | URL |
|---|---|
| UI | http://localhost:8501 |
| API docs (Swagger) | http://localhost:8000/docs |

### 5. Use it

1. **Register**, then sign in.
2. Open **Documents** and upload your files. Watch the status change from Pending to Indexed.
3. Open **Chat**, choose **Standard** or **Agentic** in *Conversation settings*, and ask a question.
4. *(Optional)* Enable **Allow web search** for Agentic mode.

### Run tests

```bash
pytest tests/unit
```

---

## ⚙️ Configuration

Key environment variables (see `src/ragnexus/config.py` for the full list):

| Variable | Purpose | Default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string | required |
| `REDIS_URL` | Redis connection string | none |
| `LLM_PROVIDER` | `openrouter`, `groq` or `ollama` | `openrouter` |
| `LLM_MODEL` | Model name for the provider | provider default |
| `TAVILY_API_KEY` | Enables web search | none |
| `STORAGE_BACKEND` | `local` or `s3` | `local` |
| `S3_BUCKET` | Required when using S3 | none |
| `INGESTION_QUEUE_BACKEND` | `celery` or `database` | `celery` |
| `EMBEDDING_MODEL` | Sentence-transformers model | `all-MiniLM-L6-v2` |
| `RERANKER_MODEL` | Cross-encoder model | `ms-marco-MiniLM-L-6-v2` |
| `AGENTIC_ENABLE_ANSWER_VERIFICATION` | Toggle the verification step | `true` |
| `AGENTIC_ENABLE_RETRIEVAL_GRADING` | Toggle LLM evidence grading | `true` |

> 💡 **Tip:** turning off answer verification or retrieval grading reduces the number of LLM calls and makes Agentic answers faster.

---

## 📊 Evaluation

RAGNexus ships with tooling to measure retrieval and answer quality:

- Ground-truth datasets in `evals/datasets/`
- Retrieval benchmarks (`scripts/run_retrieval_benchmark.py`)
- Embedding and reranker comparisons (`scripts/benchmark_embedding_models.py`, `scripts/benchmark_rerankers.py`)
- End-to-end API evaluation (`scripts/evaluate_ragnexus_api.py`)

---

## 🗺️ Roadmap

- [ ] Streaming responses (token by token)
- [ ] Per-user rate limits and usage dashboard
- [ ] More loaders (PPTX, Markdown, Notion)
- [ ] Re-ranking model selection in the UI
- [ ] Cloud deployment guide (AWS EC2 with Docker Compose)

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

<div align="center">

**Built by [shivabalan007](https://github.com/shivabalan007)**

⭐ If you found this project useful, consider giving it a star.

</div>






