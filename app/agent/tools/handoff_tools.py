"""Human handoff tool for the agent."""

import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.database.models import Handoff


class CreateHandoffInput(BaseModel):
    """Input for creating a handoff to human support."""

    reason: str = Field(..., description="Reason for handoff (e.g., 'customer_request', 'complex_issue', 'billing_dispute', 'legal_matter', 'escalation', 'unsupported_question')")
    summary: str = Field(..., description="Brief summary of the conversation and issue for the human agent")


class HandoffOutput(BaseModel):
    """Output for handoff operations."""

    handoff_id: str
    whatsapp_url: str
    message: str
    status: str


async def create_handoff(
    db: AsyncSession,
    settings: Settings,
    input_data: CreateHandoffInput,
    conversation_id: uuid.UUID,
    customer_id: uuid.UUID | None = None,
) -> HandoffOutput:
    """Create a handoff record and generate WhatsApp URL."""
    handoff = Handoff(
        conversation_id=conversation_id,
        reason=input_data.reason,
        summary=input_data.summary,
        destination="whatsapp",
        status="offered",
    )
    db.add(handoff)
    await db.commit()
    await db.refresh(handoff)

    # Generate WhatsApp click-to-chat URL
    whatsapp_number = settings.whatsapp_number
    prefilled_text = (
        f"Hello Web Idea Solution, I was chatting with your website assistant "
        f"and need help with my enquiry. Conversation reference: {conversation_id}. "
        f"My question: {input_data.summary}"
    )
    whatsapp_url = f"https://wa.me/{whatsapp_number}?text={quote(prefilled_text)}"

    return HandoffOutput(
        handoff_id=str(handoff.id),
        whatsapp_url=whatsapp_url,
        message=(
            "I don't have enough verified information to answer this confidently. "
            "Our support team can help you further on WhatsApp."
        ),
        status="offered",
    )


# Tool definition for LLM function calling
CREATE_HANDOFF_TOOL = {
    "name": "create_handoff",
    "description": "Create a handoff to human support via WhatsApp. Use when: customer explicitly asks for a human, the issue is complex/sensitive, you cannot answer from approved knowledge, or the customer is dissatisfied. Provide a clear summary of the issue.",
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Reason for handoff: customer_request, complex_issue, billing_dispute, legal_matter, escalation, unsupported_question",
            },
            "summary": {
                "type": "string",
                "description": "Brief summary of the conversation and customer's issue for the human agent",
            },
        },
        "required": ["reason", "summary"],
    },
}