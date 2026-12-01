import pytest

from app.config import Settings
from app.core.security import generate_session_token, hash_session_token


def test_token_hash_is_stable_and_secret_dependent():
    t = generate_session_token()
    assert hash_session_token(t, "a-secret-1") == hash_session_token(t, "a-secret-1")
    assert hash_session_token(t, "a-secret-1") != hash_session_token(t, "a-secret-2")
    assert t not in hash_session_token(t, "a-secret-1")


def test_production_requires_real_secret_and_postgres():
    with pytest.raises(ValueError):
        Settings(app_env="production", app_secret_key="replace-me", database_url="postgresql+asyncpg://x")
    with pytest.raises(ValueError):
        Settings(app_env="production", app_secret_key="a-real-secret", database_url="sqlite+aiosqlite://")


def test_retention_blank_is_none_and_cors_split():
    s = Settings(conversation_retention_days="", cors_allowed_origins="https://a.com, https://b.com")
    assert s.conversation_retention_days is None
    assert s.cors_origins == ["https://a.com", "https://b.com"]
