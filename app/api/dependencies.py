from collections.abc import AsyncIterator

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.database.models import VisitorSession
from app.services import conversation_service

# Declares the bearer scheme so Swagger UI shows an "Authorize" button.
bearer_scheme = HTTPBearer(auto_error=False, description="Paste the session_token returned by POST /conversations")


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        yield session


async def get_current_session(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> VisitorSession:
    token = credentials.credentials if credentials else None
    return await conversation_service.authenticate_session(db, settings, token)