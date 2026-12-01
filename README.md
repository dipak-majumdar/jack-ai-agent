# Web Idea Solution — AI Customer Support Agent

Status: **Milestone 1 (backend foundation)** complete. No LLM, RAG, or agent yet — see the plan's Milestones 2+.

## What exists
- FastAPI app (`app/main.py`), Pydantic Settings, structured logging (structlog)
- SQLAlchemy 2 async models: `customers`, `visitor_sessions`, `conversations`, `messages`
- Alembic migration `0001` (also enables the `vector` extension on PostgreSQL)
- Anonymous sessions: opaque token returned once; only an HMAC hash is stored
- Conversation ownership enforced (other sessions get 404)
- Per-conversation `sequence_id`, idempotent `client_message_id`, cursor-based history

## Run locally
```bash
uv sync
cp .env.example .env        # set APP_SECRET_KEY; DATABASE_URL defaults to local SQLite
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
uv run pytest
```
With PostgreSQL + pgvector: `docker compose up --build` (API on :8000).

## Supabase
Put the **pooled** connection string in `DATABASE_URL` using the `postgresql+asyncpg://` prefix, then run
`uv run alembic upgrade head`. Keep credentials server-side only. Never commit `.env`.

## API (Milestone 1)
| Method | Path | Notes |
|---|---|---|
| GET | `/api/v1/health`, `/api/v1/health/ready` | liveness / DB readiness |
| POST | `/api/v1/conversations` | returns conversation + `session_token` |
| GET | `/api/v1/conversations/{id}` | `Authorization: Bearer <token>` |
| POST | `/api/v1/conversations/{id}/messages` | persists the user message (no AI reply yet) |
| GET | `/api/v1/conversations/{id}/messages?after_sequence_id=` | history / reconnect cursor |

## Known limitations
- Tested on SQLite; PostgreSQL DDL verified by offline SQL rendering only. Run the migration against your Supabase/Postgres before relying on it.
- Rate limiting (`RATE_LIMIT_PER_MINUTE`) is configured but not yet enforced (Milestone 9).
- Admin auth, FCM, WebSocket, WhatsApp handoff, RAG and the agent are later milestones.

## Needed from you next (do not paste secrets in chat)
`DATABASE_URL` (Supabase), `LLM_API_KEY` + a confirmed NIM model ID, approved FAQ/service content, retention policy.
