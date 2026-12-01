import uuid
from datetime import datetime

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
    created_at: datetime


class MessageList(BaseModel):
    messages: list[MessageOut]
    last_sequence_id: int
