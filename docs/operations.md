# Operations
Migrations: `uv run alembic upgrade head`. Health: `/api/v1/health` (liveness), `/api/v1/health/ready` (DB).
Production requires a real `APP_SECRET_KEY` and a PostgreSQL `DATABASE_URL` (enforced at startup).
