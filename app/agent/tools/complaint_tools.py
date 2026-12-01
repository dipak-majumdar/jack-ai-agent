"""Complaint creation tool for the agent."""

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Complaint


class CreateComplaintInput(BaseModel):
    """Input for creating a complaint."""

    category: str | None = Field(
        default=None,
        description="Complaint category (e.g., 'billing', 'service_quality', 'delivery', 'communication', 'technical', 'other')",
    )
    description: str = Field(..., description="Detailed description of the complaint")
    priority: str = Field(
        default="normal",
        description="Priority level: low, normal, high, urgent",
    )


class ComplaintOutput(BaseModel):
    """Output for complaint operations."""

    complaint_id: str
    status: str
    message: str


async def create_complaint(
    db: AsyncSession,
    input_data: CreateComplaintInput,
    customer_id: uuid.UUID | None = None,
    conversation_id: uuid.UUID | None = None,
) -> ComplaintOutput:
    """Create a complaint record."""
    # Validate priority
    valid_priorities = ["low", "normal", "high", "urgent"]
    priority = input_data.priority if input_data.priority in valid_priorities else "normal"

    complaint = Complaint(
        customer_id=customer_id,
        conversation_id=conversation_id,
        category=input_data.category,
        description=input_data.description,
        priority=priority,
        status="new",
    )
    db.add(complaint)
    await db.commit()
    await db.refresh(complaint)

    return ComplaintOutput(
        complaint_id=str(complaint.id),
        status="created",
        message="Complaint recorded. Our team will review and get back to you.",
    )


# Tool definition for LLM function calling
CREATE_COMPLAINT_TOOL = {
    "name": "create_complaint",
    "description": "Create a complaint record when a customer expresses dissatisfaction, reports an issue, or wants to file a formal complaint. Capture the details accurately without making promises about resolution.",
    "parameters": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "description": "Complaint category (billing, service_quality, delivery, communication, technical, other)",
            },
            "description": {
                "type": "string",
                "description": "Detailed description of the complaint in customer's own words",
            },
            "priority": {
                "type": "string",
                "description": "Priority level: low, normal, high, urgent",
                "enum": ["low", "normal", "high", "urgent"],
            },
        },
        "required": ["description"],
    },
}