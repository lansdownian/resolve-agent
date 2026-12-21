# Architecture and design decisions

## Problem

Customer support is a high-volume, high-trust workflow. A useful AI agent
must do more than answer questions: it must ground answers in policy, check
real business data, act only within its authority, and know when to hand
over to a human. ResolveAI is a compact reference implementation of that
shape.

## Design principles

1. **The graph is the product.** Routing decisions (answer, approve,
   escalate) are explicit nodes and edges in LangGraph, so behaviour is
   inspectable, testable, and safe to evolve — unlike one giant prompt.
2. **Grounding before generation.** Answers are composed from retrieved
   chunks with citations. The optional LLM receives only retrieved context
   and tool results, and the system falls back to extractive answers.
3. **Writes need approval.** Read tools (order lookup, eligibility) run
   autonomously. The one write tool that moves money (`issue_refund`) is
   gated behind a LangGraph `interrupt`, checkpointed by `thread_id`, and
   resumed by an explicit human decision.
4. **Confidence is a routing signal.** Retrieval score and tool evidence
   produce a confidence estimate; below threshold, the agent escalates with
   a ticket rather than guessing.
5. **Real vector search, hybrid by default.** Chunks are embedded with
   FastEmbed (BGE small, local ONNX) and stored in Qdrant — embedded and
   persistent on disk for local runs, or a Qdrant server via
   `RESOLVE_QDRANT_URL` (docker-compose). Semantic scores are calibrated
   and fused with lexical TF-IDF scores, so paraphrases match while exact
   policy wording stays precise and unrelated questions still escalate.
   Tests use a deterministic hashing embedder with in-memory Qdrant, so
   they never download a model.
6. **Everything is traced.** Each run returns the node/tool path taken,
   which powers the CLI display, tests, and future LangSmith integration.

## State

`AgentState` (see `graph.py`) carries the question, classification,
retrieved chunks, tool results, confidence/risk assessment, approval
payload, final answer with citations, ticket, and trace. LangGraph
checkpointing (`InMemorySaver` here; Postgres in production) persists state
across the human-approval pause.

## Evaluation

`scripts/evaluate.py` runs labelled questions through retrieval and the full
graph, reporting retrieval hit-rate, routing accuracy, and citation
coverage. This catches regressions when chunking, thresholds, or prompts
change — the same discipline a production team would apply with larger
golden datasets and faithfulness scoring.

## Production roadmap

- Cross-encoder reranking; Qdrant payload filtering for multi-tenancy;
  incremental ingestion with document fingerprinting
- Durable Postgres checkpointer; authenticated, per-customer threads
- Real commerce/CRM/payment integrations behind the existing tool interface
- PII redaction, prompt-injection defences, and audit logging
- Streaming UI, LangSmith traces, and online feedback loops
- Supervisor + specialist multi-agent topology for larger support orgs
