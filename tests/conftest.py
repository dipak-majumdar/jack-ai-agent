import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.database.connection import make_session_factory
from app.database.models import Base
from app.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        app_env="test",
        app_secret_key="test-secret-key",
        database_url="sqlite+aiosqlite://",
        embedding_provider="mock",
        embedding_dimensions=384,
        llm_provider="mock",
        llm_model="mock-model",
    )


@pytest_asyncio.fixture
async def client(settings):
    engine = create_async_engine(settings.database_url, poolclass=StaticPool, connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    app = create_app(settings)
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    await engine.dispose()


async def new_conversation(client):
    r = await client.post("/api/v1/conversations")
    assert r.status_code == 201
    data = r.json()
    return data["conversation"]["id"], {"Authorization": f"Bearer {data['session_token']}"}
