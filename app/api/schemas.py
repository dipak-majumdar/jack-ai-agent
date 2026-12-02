import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    status: str
    channel: str
    language: str | None
    last_message_at: datetime
    created_at: datetime


class ConversationCreated(BaseModel):
    conversation: ConversationOut
    session_token: str


class MessageIn(BaseModel):
    message: str = Field(min_length=1)
    client_message_id: str | None = Field(default=None, max_length=64)


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    conversation_id: uuid.UUID
    sequence_id: int
    role: str
    content: str
    status: str
    # metadata: dict[str, Any] | None = None
    # model_provider: str | None = None
    # model_name: str | None = None
    # input_tokens: int | None = None
    # output_tokens: int | None = None
    created_at: datetime

    @classmethod
    def model_validate(cls, obj, **kwargs):
        # Handle SQLAlchemy model where 'metadata' is the MetaData object
        if hasattr(obj, 'message_metadata'):
            # Create a dict with our metadata field
            data = {
                'id': obj.id,
                'conversation_id': obj.conversation_id,
                'sequence_id': obj.sequence_id,
                'role': obj.role,
                'content': obj.content,
                'status': obj.status,
                'metadata': obj.message_metadata,
                'model_provider': obj.model_provider,
                'model_name': obj.model_name,
                'input_tokens': obj.input_tokens,
                'output_tokens': obj.output_tokens,
                'created_at': obj.created_at,
            }
            return super().model_validate(data, **kwargs)
        return super().model_validate(obj, **kwargs)


class MessageList(BaseModel):
    messages: list[MessageOut]
    last_sequence_id: int


class AgentResponse(BaseModel):
    """Response from the AI agent."""
    message_id: uuid.UUID
    conversation_id: uuid.UUID
    answer: str
    intent: str
    needs_clarification: bool = False
    handoff: dict[str, Any] | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
