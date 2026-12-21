# ResolveAI — Complete Project Guide

Everything about this project in one file: what it does, how the code flows
end to end, how each part works, and how to run it on your own laptop.

- **Live demo:** https://lansdownian-resolve-agent.hf.space/
  (free Hugging Face Space, Gradio UI; first load after idle may take a
  moment while the Space wakes up)
- **Repository:** https://github.com/lansdownian/resolve-agent (private)
- **Version:** 0.2.0 · **Python:** 3.11+ · **Licence:** MIT

---

## Table of contents

1. [What ResolveAI is](#1-what-resolveai-is)
2. [What it can do — example conversations](#2-what-it-can-do--example-conversations)
3. [Technology stack](#3-technology-stack)
4. [Repository map](#4-repository-map)
5. [How a request flows through the code](#5-how-a-request-flows-through-the-code)
6. [The agent graph, node by node](#6-the-agent-graph-node-by-node)
7. [Retrieval: Qdrant + embeddings + lexical search](#7-retrieval-qdrant--embeddings--lexical-search)
8. [Tools: orders, refunds, tickets](#8-tools-orders-refunds-tickets)
9. [Human-in-the-loop approval](#9-human-in-the-loop-approval)
10. [Answer composition (with and without an LLM)](#10-answer-composition-with-and-without-an-llm)
11. [Interfaces: web UI, Gradio, API, CLI](#11-interfaces-web-ui-gradio-api-cli)
12. [Configuration reference](#12-configuration-reference)
13. [Run it on your laptop](#13-run-it-on-your-laptop)
14. [Using the API directly](#14-using-the-api-directly)
15. [Tests and evaluation](#15-tests-and-evaluation)
16. [Customising it: your own knowledge base and orders](#16-customising-it-your-own-knowledge-base-and-orders)
17. [Deployment](#17-deployment)
18. [Troubleshooting](#18-troubleshooting)
19. [Design decisions, limitations, and production roadmap](#19-design-decisions-limitations-and-production-roadmap)
20. [Glossary](#20-glossary)

---

## 1. What ResolveAI is

ResolveAI is an **agentic AI customer-support copilot**. It is not a plain
chatbot that only generates text; it is an agent that *decides what to do*
with each customer message:

1. **Classifies** the message (intent, urgency, sentiment).
2. **Retrieves** grounded policy information from a knowledge base using
   **RAG** (retrieval-augmented generation) over a real **vector database**
   (Qdrant) fused with lexical search.
3. **Calls business tools** — looking up orders and checking refund
   eligibility against order data.
4. **Assesses confidence and risk**, then routes itself:
   - answer directly with citations,
   - **pause and ask a human** before moving money (refund approval), or
   - **escalate** to a human support team with a ticket when it is not
     confident, instead of hallucinating.
5. Returns the answer together with **citations** and a full **execution
   trace** of every step it took.

The core idea it demonstrates: *read actions can be autonomous, write
actions that move money need a human, and low confidence should escalate —
not guess.*

It runs **without any API key**. Embeddings are computed locally with
FastEmbed (the small BGE model downloads once and is cached), vectors live
in Qdrant, and answers are composed extractively from retrieved text with
citations. An OpenAI key is optional and only changes how the final answer
is worded.

## 2. What it can do — example conversations

| You ask | What happens | Status returned |
| --- | --- | --- |
| “How long do refunds take after approval?” | Retrieves the refund policy, answers with citations | `resolved` |
| “When will I get my money back?” | Semantic search matches the refund policy even though the wording differs | `resolved` |
| “Where is my order ORD-1002?” | Calls the order-lookup tool, reports status and ETA | `resolved` |
| “Please refund my order ORD-1001” | Checks eligibility, then **pauses for human approval**; approve → refund issued | `needs_approval` → `action_completed` |
| “Please refund my order ORD-1003” | Final-sale item: not eligible, explains why, no approval requested | `resolved` |
| “Do you offer gift wrapping for weddings in Paris?” | Low confidence → creates a support ticket instead of inventing an answer | `escalated` |

Every response includes `intent`, `confidence`, `citations`, and a `trace`
such as:

```text
classify:intent=billing,urgency=normal
-> retrieve:refunds.md,refunds.md,shipping.md,billing.md
-> tool:lookup_order(ORD-1001)
-> tool:check_refund_eligibility(ORD-1001)
-> assess:confidence=0.95,approval=True
-> human_review:approved=True
-> answer:status=action_completed
```

## 3. Technology stack

| Layer | Technology | Role |
| --- | --- | --- |
| Agent workflow | **LangGraph** | State machine: nodes, conditional routing, checkpointing, human-in-the-loop `interrupt` |
| Document handling | **LangChain** (`langchain-core`, `langchain-text-splitters`, `langchain-qdrant`) | Loading/chunking documents, vector-store integration, optional LLM composition |
| Vector database | **Qdrant** | Stores chunk embeddings; embedded/persistent locally, server mode via Docker |
| Embeddings | **FastEmbed** + `BAAI/bge-small-en-v1.5` | Local semantic embeddings (384 dimensions, ONNX, no API key) |
| Web API + UI | **FastAPI** + Uvicorn | `/chat`, approval endpoint, health check, built-in web page |
| Demo UI | **Gradio** (`app.py`) | Hugging Face Spaces front end |
| Validation | **Pydantic** | API request models |
| Tests | **pytest** + httpx | 14 tests, fully offline |
| Packaging | setuptools (`pyproject.toml`), Docker, docker-compose, Render blueprint | Install, containers, cloud deployment |

## 4. Repository map

```text
resolve-agent/
├── PROJECT_GUIDE.md          <- this file
├── README.md                 <- project overview + live demo link
├── app.py                    <- Gradio UI (Hugging Face Space entry point)
├── pyproject.toml            <- package metadata, dependencies, pytest config
├── requirements.txt          <- runtime dependencies
├── requirements-gradio.txt   <- extra deps for the Gradio UI (gradio, spaces)
├── Dockerfile                <- container image (PORT-aware)
├── docker-compose.yml        <- app + Qdrant server
├── render.yaml               <- Render deployment blueprint
├── Makefile                  <- install / test / eval / demo / serve / ingest
├── .env.example              <- every environment variable, documented
├── docs/
│   └── ARCHITECTURE.md       <- design notes and trade-offs
├── data/
│   ├── knowledge_base/       <- policy documents the agent retrieves from
│   │   ├── refunds.md
│   │   ├── shipping.md
│   │   ├── account-security.md
│   │   ├── billing.md
│   │   └── troubleshooting.md
│   ├── orders.json           <- mock commerce data used by the tools
│   ├── eval/questions.jsonl  <- labelled evaluation cases
│   └── qdrant/               <- embedded Qdrant storage (created at runtime, git-ignored)
├── scripts/
│   ├── ingest.py             <- (re)build the Qdrant vector index
│   └── evaluate.py           <- offline evaluation harness
├── src/resolve_agent/
│   ├── __init__.py           <- package version
│   ├── config.py             <- Settings: all configuration from env vars
│   ├── graph.py              <- the LangGraph agent (classify → … → answer)
│   ├── retrieval.py          <- chunking, lexical index, hybrid score fusion
│   ├── vector_store.py       <- Qdrant + embedding providers
│   ├── tools.py              <- order lookup, refund eligibility, tickets
│   ├── llm.py                <- answer composition (extractive or LLM)
│   ├── service.py            <- ResolveService: wires everything together
│   ├── api.py                <- FastAPI app (chat, approve, health, web UI)
│   ├── cli.py                <- command-line demo
│   └── static/index.html     <- the built-in web chat page
└── tests/
    ├── conftest.py           <- offline test settings (hashing embeddings, in-memory Qdrant)
    ├── test_retrieval.py
    ├── test_graph.py
    ├── test_api.py
    └── test_vector_store.py
```

## 5. How a request flows through the code

### Startup (once, when the service is created)

`ResolveService.__init__` in `src/resolve_agent/service.py` wires the whole
system together:

1. `Settings.from_env()` (`config.py`) reads configuration from environment
   variables, with defaults for everything.
2. `HybridIndex.from_path(settings.kb_path)` (`retrieval.py`) loads every
   Markdown file in `data/knowledge_base/`, splits it into chunks with
   LangChain's `RecursiveCharacterTextSplitter` (700 characters, 100
   overlap), and builds the lexical TF-IDF index in memory.
3. `build_vector_store(settings, chunks)` (`vector_store.py`) opens Qdrant
   (embedded at `data/qdrant/` by default, or a server if
   `RESOLVE_QDRANT_URL` is set), creates the `resolve_kb` collection if
   needed, and embeds + stores every chunk. If the collection already holds
   the same number of points it is **reused**, so restarts are fast.
4. `HybridRetriever(lexical, vector_store)` combines both search methods.
5. `OrderStore(settings.orders_path)` (`tools.py`) loads `data/orders.json`.
6. `build_graph(settings, retriever, orders)` (`graph.py`) compiles the
   LangGraph state machine with an in-memory checkpointer.

### Per message

```text
User message
   |
   v
ResolveService.ask(question, thread_id)            service.py
   |
   v
LangGraph workflow                                  graph.py
   classify -> retrieve -> use_tools -> assess
                                            |
              +-----------------------------+------------------+
              |                             |                  |
        human_review                   escalate            answer
        (interrupt: pause              (create ticket)     (compose with
         for approval)                                      citations)
              |                             |                  |
              +-----------------------------+------------------+
                                            |
                                            v
                              result dict: status, answer,
                              citations, confidence, trace
```

`ResolveService.ask()` generates a `thread_id` (or uses the one you pass),
invokes the graph, and formats the outcome. If the graph paused at the
approval interrupt, the result has `status: "needs_approval"` and an
`approval` payload describing the action. `ResolveService.resume(thread_id,
approved)` then continues that exact paused run with the human's decision.

## 6. The agent graph, node by node

All of this lives in `src/resolve_agent/graph.py`. The shared state
(`AgentState`) carries the question, intent, urgency, sentiment, retrieved
chunks, tool results, confidence, risk, approval fields, status, answer,
citations, ticket, and the trace.

### `classify`
Keyword-based intent detection over four intents — `billing`, `shipping`,
`account`, `technical` — falling back to `general`. Also flags urgency
(“urgent”, “locked out”, …) and negative sentiment (“frustrated”, …).
Deterministic and instant; an LLM classifier could replace it behind the
same interface.

### `retrieve`
Runs hybrid search (section 7) for the top 4 chunks. Order ids like
`ORD-1001` are replaced with policy concepts (“refund return policy” or
“order delivery tracking”) before searching, because ids are tool
arguments, not useful retrieval terms.

### `use_tools`
If the message contains an order id (`ORD-\d+`), it calls
`lookup_order`. If it also mentions a refund, it calls
`check_refund_eligibility`. These are **read-only** tools, so they run
autonomously.

### `assess`
Computes confidence from the top retrieval score and keyword coverage:

```text
confidence = min(0.95, 0.1 + 1.2 * top_score + 0.3 * coverage)
```

A successful order lookup raises confidence to at least 0.8. It also
decides whether this is a **refund action** (mentions refund + an order id,
and is not phrased as a policy question like “how…”, “can i…”) and whether
that refund is eligible. Eligible refund actions set `needs_approval=True`
and `risk="high"`.

### Routing (`route`)
- `needs_approval` → **`human_review`**
- `confidence < 0.5` (the threshold) → **`escalate`**
- otherwise → **`answer`**

### `human_review`
Calls LangGraph's `interrupt()` with the proposed action
(`{"type": "issue_refund", "order_id": ..., "amount_inr": ...}`). The graph
pauses and its state is checkpointed under the `thread_id`. When resumed
with `{"approved": True}`, it calls `issue_refund`; with `False`, no money
moves. Either way it continues to `answer`.

### `escalate`
Creates a support ticket (`TKT-XXXXXX`) with the question, intent, and
urgency, and replies honestly that a human will follow up.

### `answer`
Composes the final reply (section 10) from tool results + retrieved chunks,
attaches citations, and sets the final status: `resolved`,
`action_completed`, or `approval_declined`.

## 7. Retrieval: Qdrant + embeddings + lexical search

Retrieval is **hybrid** — two searches whose scores are fused — implemented
in `retrieval.py` (`HybridIndex`, `HybridRetriever`) and `vector_store.py`.

### Chunking
Each knowledge-base Markdown file is loaded with its first `#` heading as
the title, then split into ~700-character chunks with 100 characters of
overlap (LangChain `RecursiveCharacterTextSplitter`). Every chunk keeps
`source` (file name) and `title` metadata, which later become citations.

### Semantic search (Qdrant)
- Embeddings: **FastEmbed** running **BAAI/bge-small-en-v1.5** locally
  (ONNX). 384-dimensional vectors. The model downloads once (~130 MB) and
  is cached; after that everything works offline. Queries use BGE's query
  instruction prefix via `query_embed`.
- Storage: **Qdrant**, collection `resolve_kb`, cosine distance.
  - Default: embedded and persistent on disk at `data/qdrant/`.
  - `RESOLVE_QDRANT_URL=http://localhost:6333`: a real Qdrant server
    (docker-compose runs one).
  - In-memory mode is used by the tests.
- The collection is reused across restarts when the chunk count matches;
  `scripts/ingest.py` or `RESOLVE_REINDEX=1` forces a rebuild.

### Lexical search (TF-IDF)
An in-memory TF-IDF cosine index plus keyword-coverage and title boosts,
with a small stemmer (so “refunds” matches “refund”). Lexical search keeps
exact policy wording, ids, and terms precise — things embeddings can blur.

### Score fusion and calibration
Raw BGE cosine similarities sit high even for unrelated text, so semantic
scores are rescaled before fusing:

```text
semantic_norm = clamp((cosine - 0.45) / 0.4, 0, 1)
lexical_norm  = min(lexical_score * 1.8, 1)
fused_score   = 0.55 * semantic_norm + 0.45 * lexical_norm
```

Results below 0.08 are dropped. This calibration is what lets paraphrases
match (“when will I get my money back?” → refund policy) while unrelated
questions still score low enough to escalate.

### Embedding alternatives
`RESOLVE_EMBEDDINGS` selects the provider:
- `fastembed` (default) — local BGE, no key.
- `openai` — OpenAI embeddings (needs `OPENAI_API_KEY` and the `llm` extra).
- `hashing` — deterministic bag-of-words hashing embedder; used in tests so
  they never download a model.

`RESOLVE_VECTOR_BACKEND=lexical` disables Qdrant entirely (TF-IDF only).

## 8. Tools: orders, refunds, tickets

`src/resolve_agent/tools.py` simulates the business systems an agent would
call in production. Data comes from `data/orders.json`:

| Order | Item | Amount | Status | Refund? |
| --- | --- | --- | --- | --- |
| ORD-1001 | Aurora Wireless Headphones | ₹4,999 | delivered 6 days ago | ✅ eligible |
| ORD-1002 | Nimbus Mechanical Keyboard | ₹7,499 | shipped | ❌ not delivered yet |
| ORD-1003 | Clearance Phone Case (final sale) | ₹499 | delivered 4 days ago | ❌ final sale |
| ORD-1004 | Orbit Smart Lamp | ₹2,999 | delivered 45 days ago | ❌ outside 30-day window |

- `lookup_order(order_id)` — returns the order record or `None`.
- `check_refund_eligibility(order_id)` — eligible only if the order is
  delivered, not final-sale, and within 30 days of delivery. Returns the
  reason either way.
- `issue_refund(order_id)` — the **write** action. Only ever called after
  human approval. In this demo it returns a confirmation payload; in
  production it would call a payments API.
- `create_ticket(question, intent, urgency)` — escalation ticket with a
  generated id and queue (`human-support`).

## 9. Human-in-the-loop approval

This is the safety core of the project:

1. Customer: “Please refund my order ORD-1001.”
2. Agent checks eligibility (read-only, autonomous) → eligible.
3. `assess` marks the action high-risk; routing sends the graph to
   `human_review`, which **interrupts** and checkpoints state by
   `thread_id`.
4. The API/UI receives `status: "needs_approval"` with the exact action:
   refund ₹4,999 for ORD-1001.
5. A human approves or declines:
   - API: `POST /chat/{thread_id}/approve` with `{"approved": true}`
   - Gradio UI: Approve / Decline buttons
   - CLI: `--approve` flag (demo only)
   - Python: `service.resume(thread_id, approved=True)`
6. The graph resumes from the checkpoint — no work is repeated — issues
   the refund only if approved, and answers with
   `action_completed` or `approval_declined`.

Note: checkpoints are in-memory (`InMemorySaver`), so a pending approval
does not survive a server restart. Production would use a persistent
checkpointer (e.g. Postgres) — see section 19.

## 10. Answer composition (with and without an LLM)

`src/resolve_agent/llm.py`:

- **Default (no API key): extractive composition.** Sentences are selected
  from the top retrieved chunks by keyword overlap with the question, tool
  results (order status, refund outcome) are woven in, and each borrowed
  sentence gets a citation marker like `[1]` pointing at its source
  document. Fully deterministic and grounded — it cannot invent policy.
- **Optional LLM composition:** set `RESOLVE_USE_LLM=1` and
  `OPENAI_API_KEY` (install the `llm` extra). LangChain's `ChatOpenAI`
  (`gpt-4o-mini` by default) writes the answer from the *same* retrieved
  context and tool results, with instructions to cite sources and not
  invent facts. Retrieval, routing, tools, and approvals are unchanged —
  the LLM only rewords the final answer.

## 11. Interfaces: web UI, Gradio, API, CLI

All interfaces are thin shells over `ResolveService`, so behaviour is
identical everywhere.

### Built-in web UI (FastAPI)
`src/resolve_agent/static/index.html` — a single-page chat UI served at
`GET /`. It posts to `/chat`, renders answers with citations and the trace,
and shows Approve/Decline buttons when a refund needs approval.

### Gradio UI (`app.py`)
Used by the live Hugging Face Space. Same flow: question box, response
with sources/status/trace, and approval buttons that appear only when
needed. It also contains a guarded `@spaces.GPU` probe function, because
Hugging Face ZeroGPU refuses to start without one (ResolveAI itself runs
on CPU); locally, where the `spaces` package is absent, the guard makes it
a no-op.

### HTTP API (`src/resolve_agent/api.py`)
| Endpoint | Purpose |
| --- | --- |
| `GET /` | Web chat UI |
| `GET /health` | Status, documents indexed, vector backend, embedding provider, collection |
| `POST /chat` | `{"message": "...", "thread_id": optional}` → answer / approval request / escalation |
| `POST /chat/{thread_id}/approve` | `{"approved": true/false}` → resumes a paused refund |
| `GET /docs` | Interactive OpenAPI documentation (FastAPI built-in) |

### CLI (`src/resolve_agent/cli.py`)
```bash
python -m resolve_agent.cli "Where is my order ORD-1002?"
python -m resolve_agent.cli "Please refund my order ORD-1001" --approve
python -m resolve_agent.cli "How long do refunds take?" --json
```
After `pip install -e .` the same CLI is available as `resolve-agent`.

### Python API
```python
from resolve_agent.service import ResolveService

service = ResolveService()
result = service.ask("Please refund my order ORD-1001")
print(result["status"])            # needs_approval
done = service.resume(result["thread_id"], approved=True)
print(done["status"], done["answer"])   # action_completed ...
```

## 12. Configuration reference

Everything is configured through environment variables (see `.env.example`).
All have working defaults — you can run with none set.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RESOLVE_VECTOR_BACKEND` | `qdrant` | `qdrant` or `lexical` (TF-IDF only) |
| `RESOLVE_QDRANT_PATH` | `data/qdrant` | Embedded Qdrant persistence directory |
| `RESOLVE_QDRANT_URL` | _(unset)_ | Qdrant server URL, e.g. `http://localhost:6333` |
| `RESOLVE_QDRANT_COLLECTION` | `resolve_kb` | Collection name |
| `RESOLVE_REINDEX` | `0` | `1` forces re-embedding on startup |
| `RESOLVE_EMBEDDINGS` | `fastembed` | `fastembed`, `openai`, or `hashing` |
| `RESOLVE_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model name |
| `RESOLVE_USE_LLM` | `0` | `1` enables LLM answer composition |
| `OPENAI_API_KEY` | _(unset)_ | Required only for LLM/OpenAI-embedding modes |
| `RESOLVE_LLM_MODEL` | `gpt-4o-mini` | Chat model for LLM composition |
| `RESOLVE_KB_PATH` | `data/knowledge_base` | Knowledge-base directory |
| `RESOLVE_ORDERS_PATH` | `data/orders.json` | Orders data file |
| `PORT` | `8000` | Port for the Docker image / cloud hosts |

Fixed in code (`config.py`): `top_k = 4` retrieved chunks,
`confidence_threshold = 0.5` for escalation.

## 13. Run it on your laptop

### Prerequisites
- **Python 3.11 or newer** (`python3 --version`)
- **Git**
- Internet access for the first install and the one-time embedding-model
  download; after that it runs offline
- Optional: Docker, if you prefer containers

### Step 1 — Clone the repository
The repo is private, so sign in to GitHub as `lansdownian` first (browser
or `gh auth login`), then:

```bash
git clone https://github.com/lansdownian/resolve-agent.git
cd resolve-agent
```

### Step 2 — Create a virtual environment and install

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

(`make install` does the macOS/Linux version in one command.)

### Step 3 — Build the vector index (first run)
This downloads the BGE embedding model once and indexes the knowledge
base into Qdrant at `data/qdrant/`:

```bash
python scripts/ingest.py
# Indexed 10 chunks into Qdrant collection 'resolve_kb' at .../data/qdrant
# using fastembed embeddings (BAAI/bge-small-en-v1.5).
```

You can skip this step — the index also builds automatically on first use —
but running it explicitly shows you the ingestion path.

### Step 4 — Try the CLI

```bash
python -m resolve_agent.cli "When will I get my money back?"
python -m resolve_agent.cli "Where is my order ORD-1002?"
python -m resolve_agent.cli "Please refund my order ORD-1001" --approve
python -m resolve_agent.cli "Do you offer gift wrapping for weddings in Paris?"
```

### Step 5 — Run the web UI

```bash
uvicorn resolve_agent.api:app --reload --port 8000
```

Then open **http://127.0.0.1:8000** in your browser. You get the chat UI;
try the refund question to see the approval buttons. API docs are at
http://127.0.0.1:8000/docs and health at http://127.0.0.1:8000/health.
Stop the server with `Ctrl+C`. (`make serve` is the same command.)

### Step 6 (optional) — Run the Gradio UI locally

```bash
pip install -r requirements-gradio.txt
python app.py
```

Open the local URL Gradio prints (usually http://127.0.0.1:7860).

### Step 7 (optional) — Run with Docker

Single container (embedded Qdrant):

```bash
docker build -t resolve-agent .
docker run -p 8000:8000 resolve-agent
```

App + real Qdrant server (vectors persist in a Docker volume):

```bash
docker compose up --build
```

Either way, open http://127.0.0.1:8000.

### Step 8 (optional) — Enable LLM-written answers

```bash
pip install -e ".[llm]"
export RESOLVE_USE_LLM=1
export OPENAI_API_KEY="your-key-here"
uvicorn resolve_agent.api:app --port 8000
```

On Windows PowerShell use `$env:RESOLVE_USE_LLM="1"` etc. Never commit a
real API key to the repo.

## 14. Using the API directly

Ask a question:

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "When will I get my money back?"}'
```

Response shape:

```json
{
  "thread_id": "…",
  "status": "resolved",
  "answer": "Once a refund is approved, the money is returned … [1]",
  "approval": null,
  "intent": "general",
  "urgency": "normal",
  "confidence": 0.95,
  "citations": [{"index": 1, "title": "Refunds and Returns", "source": "refunds.md"}],
  "ticket": null,
  "trace": ["classify:…", "retrieve:…", "assess:…", "answer:status=resolved"]
}
```

Refund approval flow:

```bash
# 1) Ask — returns status "needs_approval" and a thread_id
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Please refund my order ORD-1001"}'

# 2) Approve (or decline with false) using that thread_id
curl -s -X POST http://127.0.0.1:8000/chat/<thread_id>/approve \
  -H 'Content-Type: application/json' \
  -d '{"approved": true}'
```

Statuses you can receive: `resolved`, `needs_approval`,
`action_completed`, `approval_declined`, `escalated`.

## 15. Tests and evaluation

```bash
pytest -q                    # 14 tests (make test)
python scripts/evaluate.py   # offline evaluation (make eval)
```

- **Tests** run fully offline: `tests/conftest.py` swaps in hashing
  embeddings and in-memory Qdrant, so no model download and no disk state.
  Coverage: retrieval ranking, graph routing (resolve / approve / decline /
  escalate), HTTP API + approval flow, Qdrant round-trip, persistence
  reuse, and hybrid fusion.
- **Evaluation** (`data/eval/questions.jsonl`, 9 labelled cases) measures
  retrieval hit-rate, routing accuracy, and citation coverage. Current
  results: **retrieval 1.00, routing 1.00, citation coverage ~0.78**.
  Add your own cases as JSON lines with `question`, `expected_source`,
  and `expected_status`.

## 16. Customising it: your own knowledge base and orders

### Add or edit policy documents
Drop Markdown files into `data/knowledge_base/` (first `#` heading becomes
the citation title), then rebuild the index:

```bash
python scripts/ingest.py
```

Reindexing matters: the collection is reused when the chunk count is
unchanged, so editing a document in place without reindexing would serve
stale vectors. `RESOLVE_REINDEX=1` on startup does the same thing.

### Change the order data
Edit `data/orders.json` — each order has `order_id`, `item`,
`amount_inr`, `status` (`delivered` / `shipped` / …),
`days_since_delivery`, `estimated_delivery`, and `final_sale`. The refund
rules (delivered + not final-sale + within 30 days) live in
`tools.py:check_refund_eligibility`.

### Tune behaviour
- Escalation sensitivity: `confidence_threshold` in `config.py` (0.5).
- Retrieval depth: `top_k` in `config.py` (4).
- Fusion weights and calibration: `HybridRetriever.search` in
  `retrieval.py`.
- Intent keywords: `_INTENT_KEYWORDS` in `graph.py`.

### Point it at real systems
The seams are deliberate: replace `OrderStore` with calls to your commerce
API, `issue_refund` with your payments provider, `create_ticket` with your
helpdesk, and set `RESOLVE_QDRANT_URL` to a managed Qdrant. The graph,
routing, and approval logic stay the same.

## 17. Deployment

- **Hugging Face Spaces (live demo):** Gradio SDK on free ZeroGPU hardware,
  public Space `lansdownian/resolve-agent`, entry point `app.py`. Docker
  Spaces and CPU-basic hardware require a PRO subscription on a free
  account, which is why the Gradio route is used. The Space contains the
  same `src/resolve_agent` package and `data/` as this repo.
- **Render:** `render.yaml` blueprint (Docker, free plan, `/health` health
  check). Create a Blueprint from this repo in Render. The free tier sleeps
  when idle; the Qdrant index rebuilds on boot.
- **Any Docker host:** `docker build` + `docker run` (section 13), or
  docker-compose for app + Qdrant server with a persistent volume.
- **Production:** run the FastAPI app behind HTTPS, point
  `RESOLVE_QDRANT_URL` at managed Qdrant so vectors persist independently,
  and use a persistent LangGraph checkpointer so pending approvals survive
  restarts.

## 18. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: resolve_agent` | Install in editable mode from the repo root: `pip install -e ".[dev]"`, and run commands from the repo root with the venv active. |
| First run is slow / downloads something | FastEmbed is downloading the BGE model once (~130 MB) and building the index. Later runs reuse both. |
| `Storage folder … is already accessed by another instance of Qdrant client` | Embedded Qdrant allows one client per folder. Stop the other process (server/CLI) using `data/qdrant`, or set a different `RESOLVE_QDRANT_PATH`, or use a Qdrant server via `RESOLVE_QDRANT_URL`. |
| Answers ignore my edited documents | Rebuild the index: `python scripts/ingest.py` (see section 16). |
| Refund question doesn't ask for approval | Approval only triggers for an *eligible* refund action phrased as a request (“Please refund my order ORD-1001”), not a policy question (“How do refunds work?”) or an ineligible order. |
| Approval returns 404 | The `thread_id` is unknown or already finished — approvals are in-memory and don't survive restarts. Ask again to get a fresh thread. |
| Port 8000 already in use | Run on another port: `uvicorn resolve_agent.api:app --port 8001`. |
| Windows: `Activate.ps1` blocked | Run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that PowerShell window, then activate again. |
| Live demo loads slowly | The free Hugging Face Space sleeps when idle; give the first load a moment. |

## 19. Design decisions, limitations, and production roadmap

### Decisions
- **Deterministic core, optional LLM.** Routing, retrieval, tools, and
  approvals are deterministic and testable; the LLM only rewords answers.
  The whole system is demoable offline with no API key.
- **Hybrid retrieval.** Semantic search for paraphrases, lexical search for
  exact terms; calibrated fusion keeps escalation honest.
- **Risk-based routing.** Reads are autonomous; money movement requires a
  human; low confidence escalates with a ticket.
- **Trace everything.** Every result carries its execution trace, which
  powers debugging and the evaluation harness.

### Current limitations (demo scope)
- Mock order data and a simulated refund/ticket backend.
- Keyword intent classification (no LLM classifier yet).
- In-memory approval checkpoints; single-process assumption for embedded
  Qdrant.
- No authentication, rate limiting, or multi-tenancy.
- Extractive answers can read a little stitched-together without the LLM.

### Roadmap to production
1. Persistent checkpointer (Postgres) + managed Qdrant with payload
   filtering per tenant.
2. Real commerce/payments/helpdesk integrations behind the tool seams,
   with idempotency keys on refund issuance.
3. Cross-encoder reranking on top of hybrid retrieval; incremental
   ingestion with document fingerprinting.
4. LLM-based classification and answer composition with guardrails;
   evaluation gates in CI.
5. Auth, rate limiting, audit logs of approvals, and observability
   (traces → OpenTelemetry/LangSmith).

## 20. Glossary

- **Agent** — software that perceives input, decides on actions (including
  tool calls), and acts, rather than only generating text.
- **RAG (retrieval-augmented generation)** — retrieving relevant documents
  first and grounding the answer in them, with citations.
- **Embedding** — a numeric vector representing text meaning; similar
  meanings land near each other.
- **Vector database** — a store optimised for nearest-neighbour search over
  embeddings (here: Qdrant).
- **Chunk** — a slice of a document; the unit that gets embedded,
  retrieved, and cited.
- **Hybrid search** — combining semantic (vector) and lexical (keyword)
  retrieval.
- **Tool use** — the agent calling functions/APIs (order lookup, refund
  eligibility) as part of its reasoning.
- **Human-in-the-loop (HITL)** — pausing execution for a human decision
  before a risky action; here via LangGraph `interrupt` + checkpointing.
- **Checkpoint / thread** — saved graph state under a `thread_id`, letting a
  paused run resume exactly where it stopped.
- **Escalation** — handing off to a human with a ticket when confidence is
  too low to answer safely.
- **Trace** — the ordered record of steps the agent took for one request.
