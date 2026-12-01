"""Agent schemas for structured input/output."""

from pydantic import BaseModel, Field
from typing import Any
import uuid


class AgentInput(BaseModel):
    """Input to the agent."""

    conversation_id: uuid.UUID
    customer_message: str
    customer_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None
    language: str = "en"
    recent_messages: list[dict[str, Any]] = Field(default_factory=list)
    customer_context: dict[str, Any] = Field(default_factory=dict)


class AgentOutput(BaseModel):
    """Structured output from the agent."""

    answer: str = Field(..., description="Customer-facing response")
    intent: str = Field(..., description="Detected intent")
    needs_clarification: bool = Field(default=False)
    lead_fields_to_collect: list[str] = Field(default_factory=list)
    complaint_created: bool = Field(default=False)
    handoff_required: bool = Field(default=False)
    handoff_reason: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    language: str = "en"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class AgentState(BaseModel):
    """Agent state for tracking conversation flow."""

    conversation_id: uuid.UUID
    customer_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None
    current_message: str = ""
    recent_messages: list[dict[str, Any]] = Field(default_factory=list)
    customer_context: dict[str, Any] = Field(default_factory=dict)
    detected_intent: str | None = None
    lead_data: dict[str, Any] = Field(default_factory=dict)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    escalation_reason: str | None = None
    handoff_state: str | None = None
    response_status: str = "pending"
    language: str = "en"