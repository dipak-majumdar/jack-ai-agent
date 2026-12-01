import uuid

from fastapi import APIRouter, Depends, Header, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_session, get_db, get_settings_dep
from app.api.schemas import AgentResponse, ConversationCreated, ConversationOut, MessageIn, MessageList, MessageOut
from app.agent import create_agent_orchestrator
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


@router.post("/{conversation_id}/messages", response_model=AgentResponse, status_code=201)
async def send_message(
    conversation_id: uuid.UUID,
    body: MessageIn,
    db: AsyncSession = Depends(get_db),
    session: VisitorSession = Depends(get_current_session),
    settings: Settings = Depends(get_settings_dep),
) -> AgentResponse:
    """Send a message and get AI agent response."""
    content = body.message.strip()
    if not content:
        raise AppError("Message must not be empty")
    if len(content) > settings.max_message_chars:
        raise AppError(f"Message exceeds {settings.max_message_chars} characters")

    # Get conversation with lock for sequence allocation
    conversation = await svc.get_owned_conversation(db, session, conversation_id, lock=True)

    # Persist user message
    user_message, _ = await svc.add_message(db, conversation, "user", content, body.client_message_id)

    # Get recent messages for context
    recent_messages = await svc.get_recent_messages(db, conversation, limit=settings.memory_recent_messages)

    # Prepare customer context (could be extended with customer profile)
    customer_context = {
        "summary": conversation.summary,
        "facts": {},
    }

    # Create agent orchestrator and process message
    agent = await create_agent_orchestrator(db, settings)
    from app.agent.schemas import AgentInput

    agent_input = AgentInput(
        conversation_id=conversation_id,
        customer_message=content,
        customer_id=conversation.customer_id,
        session_id=conversation.visitor_session_id,
        language=conversation.language or "en",
        recent_messages=recent_messages,
        customer_context=customer_context,
    )

    agent_output = await agent.process_message(agent_input)

    # Persist assistant message
    assistant_message = await svc.add_assistant_message(
        db,
        conversation,
        content=agent_output.answer,
        metadata={
            "intent": agent_output.intent,
            "needs_clarification": agent_output.needs_clarification,
            "handoff_required": agent_output.handoff_required,
            "handoff_reason": agent_output.handoff_reason,
            "source_ids": agent_output.source_ids,
            "complaint_created": agent_output.complaint_created,
        },
        model_provider=agent.llm.model if hasattr(agent.llm, 'model') else settings.llm_provider,
        model_name=settings.llm_model,
    )

    # Build response
    handoff_data = None
    if agent_output.handoff_required:
        # Get the handoff URL from the latest handoff
        from app.database.models import Handoff
        from sqlalchemy import select
        handoff_result = await db.execute(
            select(Handoff)
            .where(Handoff.conversation_id == conversation_id)
            .order_by(Handoff.created_at.desc())
            .limit(1)
        )
        handoff = handoff_result.scalar_one_or_none()
        if handoff:
            handoff_data = {
                "required": True,
                "whatsapp_url": f"https://wa.me/{settings.whatsapp_number}?text=Hello",
                "handoff_id": str(handoff.id),
                "reason": handoff.reason,
            }

    return AgentResponse(
        message_id=assistant_message.id,
        conversation_id=conversation_id,
        answer=agent_output.answer,
        intent=agent_output.intent,
        needs_clarification=agent_output.needs_clarification,
        handoff=handoff_data,
        sources=[
            {"chunk_id": sid, "title": "Knowledge base"}
            for sid in agent_output.source_ids
        ],
        metadata={
            "model_provider": settings.llm_provider,
            "model_name": settings.llm_model,
        },
    )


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
