# ResolveAI — Agentic RAG Support Copilot

ResolveAI is a modern **agentic AI** project that resolves customer-support
requests end to end: it classifies intent, retrieves grounded answers from a
knowledge base (**RAG**), calls business tools, asks a human before taking
risky actions, and escalates gracefully when it is not confident.

Built with **LangGraph** (agent workflow), **LangChain** (document loading,
chunking, optional LLM composition), and **FastAPI**.

> The demo runs **fully offline** — no API key needed. Retrieval, routing,
> tools, approvals, and cited answers are deterministic. Add an OpenAI key
> to let an LLM compose the final answer from the same grounded context.

## Why this project is interesting

Most RAG demos stop at "chat with your PDFs". ResolveAI shows the patterns
real production agents need:

- **Agentic routing** — intent, urgency, confidence, and action-risk decide
  the path through the graph, not a single prompt.
- **Tool use** — order lookup and refund-eligibility checks against business
  data, combined with retrieved policy text.
- **Human-in-the-loop** — issuing a refund pauses the graph with a LangGraph
  `interrupt` checkpoint until a human approves or declines.
- **Grounded answers** — every factual answer carries citations to the
  knowledge-base source it came from.
- **Graceful escalation** — low-confidence questions create a support ticket
  instead of hallucinating.
- **Evaluation harness** — retrieval hit-rate, routing accuracy, and
  citation coverage measured against a labelled question set.
- **Execution trace** — every run returns the node/tool path it took, ready
  for observability tools like LangSmith.

## Architecture

```mermaid
flowchart TD
    A[Customer message] --> B[classify<br/>intent · urgency · sentiment]
    B --> C[retrieve<br/>hybrid RAG over knowledge base]
    C --> D[use_tools<br/>order lookup · refund policy]
    D --> E[assess<br/>confidence · action risk]
    E -->|risky write action| F[human_review<br/>LangGraph interrupt]
    E -->|low confidence| G[escalate<br/>create support ticket]
    E -->|confident| H[answer<br/>cited response]
    F --> H
    G --> I[END]
    H --> I
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for design decisions and
the production roadmap.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# CLI demo
.venv/bin/python -m resolve_agent.cli "How long do refunds take after approval?"
.venv/bin/python -m resolve_agent.cli "Where is my order ORD-1002?"
.venv/bin/python -m resolve_agent.cli "Please refund my order ORD-1001" --approve

# Web UI + API
.venv/bin/uvicorn resolve_agent.api:app --reload --port 8000
# open http://localhost:8000

# Tests and evaluation
.venv/bin/pytest -q
.venv/bin/python scripts/evaluate.py
```

Or with Docker:

```bash
docker compose up --build
```

## Try these

| Message | What happens |
| --- | --- |
| `How long do refunds take after approval?` | RAG answer with citations |
| `Where is my order ORD-1002?` | Tool lookup + shipping policy |
| `Please refund my order ORD-1001` | Pauses for **human approval**, then issues the refund |
| `Please refund my order ORD-1003` | Final-sale item: eligibility check explains why not |
| `Do you offer gift wrapping for weddings in Paris?` | Low confidence: escalates with a ticket |

## API

```bash
curl -X POST localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Please refund my order ORD-1001"}'
# -> {"status": "needs_approval", "thread_id": "...", "approval": {...}}

curl -X POST localhost:8000/chat/<thread_id>/approve \
  -H 'Content-Type: application/json' \
  -d '{"approved": true}'
# -> {"status": "action_completed", "answer": "Your refund of ₹4999 ..."}
```

## Optional LLM composition

```bash
cp .env.example .env   # set RESOLVE_USE_LLM=1 and OPENAI_API_KEY
.venv/bin/pip install -e ".[llm]"
```

The LLM only rewrites answers from retrieved context and tool results; if it
fails or no key is present, the extractive cited answer is used instead.

## Project structure

```text
src/resolve_agent/
  graph.py       LangGraph workflow: classify → retrieve → tools → assess → act
  retrieval.py   LangChain loading/chunking + hybrid TF-IDF/keyword index
  tools.py       Order lookup, refund policy, ticket creation
  llm.py         Extractive cited answers + optional LLM composition
  service.py     Thread-aware ask/resume API over the graph
  api.py         FastAPI app (chat, approval, health, web UI)
  cli.py         Command-line demo
  static/        Minimal chat UI with approval buttons
data/
  knowledge_base/  Support policies (refunds, shipping, billing, ...)
  orders.json      Mock commerce data for tool calls
  eval/            Labelled evaluation questions
scripts/evaluate.py  Offline evaluation harness
tests/               Retrieval, graph, approval-flow, and API tests
```

## Roadmap

- Swap the hybrid index for embeddings + pgvector/Qdrant behind the same
  `search()` interface; add reranking.
- Persist LangGraph checkpoints in Postgres for multi-instance deployments.
- Connect real commerce/CRM APIs and authenticated customer identity.
- Stream tokens and tool progress to the UI; add LangSmith tracing.
- Expand evals: faithfulness scoring, adversarial prompts, PII redaction.
- Multi-agent variant: specialist agents for billing, shipping, and tech
  support coordinated by a supervisor graph.

## Licence

MIT
