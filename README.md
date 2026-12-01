# Web Idea Solution — AI Customer Support Agent

**Status: Milestones 1–5 (Backend, LLM Adapter, RAG Ingestion, RAG Retrieval, Agent Tools) substantially complete.**  
Core agent loop with knowledge retrieval, lead collection, complaint handling, and WhatsApp handoff is functional.

## What exists

### Milestone 1 — Backend Foundation ✅
- FastAPI app (`app/main.py`), Pydantic Settings, structured logging (structlog)
- SQLAlchemy 2 async models: `customers`, `visitor_sessions`, `conversations`, `messages`
- Alembic migration `0001` (enables `vector` extension on PostgreSQL)
- Anonymous sessions: opaque token returned once; only HMAC hash stored
- Conversation ownership enforced (other sessions get 404)
- Per-conversation `sequence_id`, idempotent `client_message_id`, cursor-based history

### Milestone 2 — LLM Adapter ✅
- Provider interface (`app/llm/base.py`) with `complete`, `stream`, `count_tokens`
- NVIDIA NIM provider (`app/llm/providers/nvidia_nim.py`) via OpenAI-compatible API
- Generic OpenAI-compatible provider (`app/llm/providers/openai_compatible.py`)
- Mock provider for testing
- Factory (`app/llm/factory.py`) for config-driven provider selection

### Milestone 3 — RAG Ingestion ✅
- Website crawler (`app/rag/crawler.py`) with boilerplate removal, link extraction
- Text chunker (`app/rag/chunker.py`) with heading-aware semantic splitting, FAQ Q&A preservation
- Embedding provider interface + NVIDIA NIM + mock implementation
- Ingestion pipeline (`app/rag/ingestion.py`) with idempotent upsert, versioning, approval workflow
- Knowledge models: `knowledge_documents`, `knowledge_chunks` (pgvector)
- Alembic migration `0002` for knowledge tables with HNSW index

### Milestone 4 — RAG Retrieval ✅
- Vector similarity retriever (`app/rag/retriever.py`) with metadata filtering
- PostgreSQL/pgvector backend; graceful fallback for SQLite tests
- Reranker interface (`app/rag/reranker.py`) with no-op and cross-encoder placeholders
- Configurable `top_k`, `final_k`, relevance thresholds

### Milestone 5 — Agent Tools & Orchestrator ✅
- **Tools** (`app/agent/tools/`):
  - `search_knowledge_base` — grounded RAG lookup
  - `collect_lead_information` / `save_lead` — conversational lead capture with validation
  - `create_complaint` — complaint recording with priority, category
  - `create_handoff` — WhatsApp escalation with conversation summary
- **Orchestrator** (`app/agent/orchestrator.py`):
  - Intent classification (10 categories)
  - Evidence-based response gating (min chunks, relevance score)
  - Escalation policies (legal keywords, repeated failures, explicit human request)
  - Structured output (`AgentOutput`) with Pydantic validation
  - Multi-language system prompts (EN, HI, BN)
- **Memory** (`app/agent/state.py`): recent messages, rolling summary, customer facts
- **Policies** (`app/agent/policies.py`): configurable thresholds, keyword lists

### Database Additions ✅
- `leads` — lead capture with deduplication
- `complaints` — complaint tracking with priority/status
- `handoffs` — escalation records with WhatsApp URL generation
- Alembic migration `0003` for new tables

## Run locally

```bash
uv sync
cp .env.example .env        # set APP_SECRET_KEY; DATABASE_URL defaults to local SQLite
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
uv run pytest
```

With PostgreSQL + pgvector (Supabase):
```bash
# Set DATABASE_URL to Supabase pooled connection string in .env
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

Docker (API on :8000):
```bash
docker compose up --build
```

## Supabase

Put the **pooled** connection string in `DATABASE_URL` using the `postgresql+asyncpg://` prefix, then run  
`uv run alembic upgrade head`. Keep credentials server-side only. Never commit `.env`.

## API (Milestones 1–5)

| Method | Path | Notes |
|---|---|---|
| GET | `/api/v1/health`, `/api/v1/health/ready` | liveness / DB readiness |
| POST | `/api/v1/conversations` | returns conversation + `session_token` |
| GET | `/api/v1/conversations/{id}` | `Authorization: Bearer <token>` |
| POST | `/api/v1/conversations/{id}/messages` | **persists user message + returns AI agent response** |
| GET | `/api/v1/conversations/{id}/messages?after_sequence_id=` | history / reconnect cursor |

### Agent Response Format (`POST /messages`)

```json
{
  "message_id": "uuid",
  "conversation_id": "uuid",
  "answer": "AI response text",
  "intent": "service_enquiry|pricing_question|...|human_request",
  "needs_clarification": false,
  "handoff": {"required": true, "whatsapp_url": "...", "handoff_id": "...", "reason": "..."} | null,
  "sources": [{"chunk_id": "...", "title": "..."}],
  "metadata": {"model_provider": "nvidia_nim", "model_name": "..."}
}
```

## Test scripts

```bash
# Ingest sample FAQ/services/policies (uses mock embeddings, SQLite)
uv run python -m scripts.ingest_faq

# Run agent end-to-end test (mock LLM + mock embeddings)
uv run python -m scripts.test_agent
```

## Configuration (.env)

Key settings (see `.env.example` for full list):

```env
# LLM (NVIDIA NIM)
LLM_PROVIDER=nvidia_nim
LLM_MODEL=<confirmed-model-id>        # e.g., nvidia/nemotron-3-super-120b-a12b
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_API_KEY=nvapi-...

# Embeddings (NVIDIA NIM)
EMBEDDING_PROVIDER=nvidia_nim
EMBEDDING_MODEL=<embedding-model-id>  # e.g., nvidia/nv-embedqa-e5-v5
EMBEDDING_DIMENSIONS=1024
EMBEDDING_BASE_URL=https://integrate.api.nvidia.com/v1
EMBEDDING_API_KEY=nvapi-...           # or reuse LLM_API_KEY

# RAG
RAG_TOP_K=10
RAG_FINAL_K=5
RAG_CHUNK_SIZE=700
RAG_CHUNK_OVERLAP=100
RAG_MIN_EVIDENCE_POLICY=conservative

# WhatsApp
WHATSAPP_NUMBER=917699753019
```

## Known limitations / Next steps

- **Vector search requires PostgreSQL + pgvector**. SQLite tests use mock embeddings and skip retrieval.
- **NVIDIA NIM embedding model availability**: The current `nvidia/nv-embedqa-e5-v5` returned HTTP 410 on `integrate.api.nvidia.com`. Confirm a working embedding model ID from the [NVIDIA NIM catalog](https://build.nvidia.com/) before production use.
- **Model selection**: Per the plan, benchmark available NIM models (Nemotron 3 Super/Nano, Qwen, Llama, DeepSeek V4.1 Flash, GPT-OSS) on your eval set before committing.
- **Rate limiting** (`RATE_LIMIT_PER_MINUTE`) configured but not enforced (Milestone 9).
- **Admin auth, FCM, WebSocket/SSE, WhatsApp Business API** are later milestones.
- **Evaluation suite** (RAGAS + golden dataset) not yet integrated.

## Needed from you (do not paste secrets in chat)

1. Confirmed **NVIDIA NIM chat model ID** that supports function calling and your target languages.
2. Confirmed **NVIDIA NIM embedding model ID** + dimensions that works on your endpoint.
3. Approved FAQ / service / pricing / policy content for ingestion.
4. Data retention / privacy policy decisions.
5. Supabase pooled `DATABASE_URL` for production.