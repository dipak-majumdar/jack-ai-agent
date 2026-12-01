import uuid

from fastapi import APIRouter, Depends, Header, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_session, get_db, get_settings_dep
from app.api.schemas import ConversationCreated, ConversationOut, MessageIn, MessageList, MessageOut
from app.config import Settings
from app.core.exceptions import AppError
from app.database.models import VisitorSession
from app.services import conversation_service as svc

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ConversationCreated, status_code=201)
async def create_conversation(
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
    user_agent: str | None = Header(default=None),
) -> ConversationCreated:
    conversation, token = await svc.create_conversation(db, settings, user_agent)
    return ConversationCreated(conversation=ConversationOut.model_validate(conversation), session_token=token)


@router.get("/{conversation_id}", response_model=ConversationOut)
async def get_conversation(
    conversation_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    session: VisitorSession = Depends(get_current_session),
) -> ConversationOut:
    conversation = await svc.get_owned_conversation(db, session, conversation_id)
    return ConversationOut.model_validate(conversation)


@router.post("/{conversation_id}/messages", response_model=MessageOut, status_code=201)
async def send_message(
    conversation_id: uuid.UUID,
    body: MessageIn,
    db: AsyncSession = Depends(get_db),
    session: VisitorSession = Depends(get_current_session),
    settings: Settings = Depends(get_settings_dep),
) -> MessageOut:
    """Milestone 1: persists the customer's message only. The agent reply arrives in later milestones."""
    content = body.message.strip()
    if not content:
        raise AppError("Message must not be empty")
    if len(content) > settings.max_message_chars:
        raise AppError(f"Message exceeds {settings.max_message_chars} characters")
    conversation = await svc.get_owned_conversation(db, session, conversation_id, lock=True)
    message, _ = await svc.add_message(db, conversation, "user", content, body.client_message_id)
    return MessageOut.model_validate(message)


@router.get("/{conversation_id}/messages", response_model=MessageList)
async def list_messages(
    conversation_id: uuid.UUID,
    after_sequence_id: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
    session: VisitorSession = Depends(get_current_session),
) -> MessageList:
    conversation = await svc.get_owned_conversation(db, session, conversation_id)
    messages = await svc.list_messages(db, conversation, after_sequence_id, limit)
    last = messages[-1].sequence_id if messages else after_sequence_id
    return MessageList(messages=[MessageOut.model_validate(m) for m in messages], last_sequence_id=last)
