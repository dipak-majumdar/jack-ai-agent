# Architecture (Milestone 1)
Modular monolith: `api/` (routes) → `services/` (logic) → `database/` (models). Database is the source of truth.
Sessions: random token → HMAC-SHA256(app_secret) stored in `visitor_sessions`. Conversations are scoped to the owning session.
Messages get a per-conversation `sequence_id` allocated under a row lock (`SELECT … FOR UPDATE` on PostgreSQL).
Only `user`/`assistant` messages are returned to customers.
