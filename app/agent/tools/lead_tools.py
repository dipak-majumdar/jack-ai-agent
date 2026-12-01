"""Lead collection and management tools for the agent."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Lead


class CollectLeadInput(BaseModel):
    """Input for collecting lead information conversationally."""

    name: str | None = Field(default=None, description="Customer's full name")
    email: EmailStr | None = Field(default=None, description="Customer's email address")
    phone: str | None = Field(default=None, description="Customer's phone number")
    company_name: str | None = Field(default=None, description="Customer's company or business name")
    service_interest: str | None = Field(default=None, description="Service the customer is interested in")
    requirements: str | None = Field(default=None, description="Project requirements or description")
    budget_range: str | None = Field(default=None, description="Budget range if mentioned")
    expected_timeline: str | None = Field(default=None, description="Expected project timeline")
    preferred_contact_method: str | None = Field(default=None, description="Preferred contact method (email, phone, whatsapp)")
    consent_to_contact: bool = Field(default=False, description="Whether customer consents to be contacted")

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, v):
        if v:
            # Basic phone validation - allow various formats
            digits = "".join(filter(str.isdigit, v))
            if len(digits) < 10:
                raise ValueError("Phone number too short")
        return v


class LeadOutput(BaseModel):
    """Output for lead operations."""

    lead_id: str
    status: str
    message: str
    missing_fields: list[str] = Field(default_factory=list)


@dataclass
class LeadData:
    """Internal lead data structure."""

    name: str | None = None
    email: str | None = None
    phone: str | None = None
    company_name: str | None = None
    service_interest: str | None = None
    requirements: str | None = None
    budget_range: str | None = None
    expected_timeline: str | None = None
    preferred_contact_method: str | None = None
    consent_to_contact: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "company_name": self.company_name,
            "service_interest": self.service_interest,
            "requirements": self.requirements,
            "budget_range": self.budget_range,
            "expected_timeline": self.expected_timeline,
            "preferred_contact_method": self.preferred_contact_method,
            "consent_to_contact": self.consent_to_contact,
        }

    def missing_required(self) -> list[str]:
        """Return list of missing required fields."""
        missing = []
        if not self.name:
            missing.append("name")
        if not self.email and not self.phone:
            missing.append("email_or_phone")
        if not self.service_interest:
            missing.append("service_interest")
        if not self.requirements:
            missing.append("requirements")
        return missing


async def collect_lead_information(
    current_data: LeadData,
    input_data: CollectLeadInput,
) -> LeadData:
    """Merge new lead information with existing data."""
    # Update fields that are provided
    if input_data.name:
        current_data.name = input_data.name
    if input_data.email:
        current_data.email = input_data.email
    if input_data.phone:
        current_data.phone = input_data.phone
    if input_data.company_name:
        current_data.company_name = input_data.company_name
    if input_data.service_interest:
        current_data.service_interest = input_data.service_interest
    if input_data.requirements:
        current_data.requirements = input_data.requirements
    if input_data.budget_range:
        current_data.budget_range = input_data.budget_range
    if input_data.expected_timeline:
        current_data.expected_timeline = input_data.expected_timeline
    if input_data.preferred_contact_method:
        current_data.preferred_contact_method = input_data.preferred_contact_method
    if input_data.consent_to_contact:
        current_data.consent_to_contact = True

    return current_data


async def save_lead(
    db: AsyncSession,
    lead_data: LeadData,
    customer_id: uuid.UUID | None = None,
    conversation_id: uuid.UUID | None = None,
) -> LeadOutput:
    """Save or update a lead in the database."""
    # Check for existing lead by email or phone
    existing_lead = None
    if lead_data.email:
        result = await db.execute(
            select(Lead).where(Lead.email == lead_data.email)
        )
        existing_lead = result.scalar_one_or_none()
    elif lead_data.phone and not existing_lead:
        result = await db.execute(
            select(Lead).where(Lead.phone == lead_data.phone)
        )
        existing_lead = result.scalar_one_or_none()

    if existing_lead:
        # Update existing lead
        existing_lead.name = lead_data.name or existing_lead.name
        existing_lead.company_name = lead_data.company_name or existing_lead.company_name
        existing_lead.service_interest = lead_data.service_interest or existing_lead.service_interest
        existing_lead.requirements = lead_data.requirements or existing_lead.requirements
        existing_lead.budget_range = lead_data.budget_range or existing_lead.budget_range
        existing_lead.expected_timeline = lead_data.expected_timeline or existing_lead.expected_timeline
        existing_lead.preferred_contact_method = lead_data.preferred_contact_method or existing_lead.preferred_contact_method
        existing_lead.consent_to_contact = lead_data.consent_to_contact or existing_lead.consent_to_contact
        existing_lead.updated_at = datetime.now(UTC)

        if customer_id and not existing_lead.customer_id:
            existing_lead.customer_id = customer_id
        if conversation_id and not existing_lead.conversation_id:
            existing_lead.conversation_id = conversation_id

        await db.commit()
        return LeadOutput(
            lead_id=str(existing_lead.id),
            status="updated",
            message="Lead information updated",
        )

    # Create new lead
    missing = lead_data.missing_required()
    if missing:
        return LeadOutput(
            lead_id="",
            status="incomplete",
            message=f"Missing required fields: {', '.join(missing)}",
            missing_fields=missing,
        )

    lead = Lead(
        customer_id=customer_id,
        conversation_id=conversation_id,
        name=lead_data.name,
        email=lead_data.email,
        phone=lead_data.phone,
        company_name=lead_data.company_name,
        service_interest=lead_data.service_interest,
        requirements=lead_data.requirements,
        budget_range=lead_data.budget_range,
        expected_timeline=lead_data.expected_timeline,
        preferred_contact_method=lead_data.preferred_contact_method,
        consent_to_contact=lead_data.consent_to_contact,
        status="new",
    )
    db.add(lead)
    await db.commit()
    await db.refresh(lead)

    return LeadOutput(
        lead_id=str(lead.id),
        status="created",
        message="Lead saved successfully",
    )


# Tool definitions for LLM function calling
COLLECT_LEAD_TOOL = {
    "name": "collect_lead_information",
    "description": "Collect lead information from the customer conversationally. Ask for one piece of information at a time. Do not ask for information already provided.",
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Customer's full name"},
            "email": {"type": "string", "description": "Customer's email address"},
            "phone": {"type": "string", "description": "Customer's phone number"},
            "company_name": {"type": "string", "description": "Customer's company or business name"},
            "service_interest": {"type": "string", "description": "Service the customer is interested in"},
            "requirements": {"type": "string", "description": "Project requirements or description"},
            "budget_range": {"type": "string", "description": "Budget range if mentioned"},
            "expected_timeline": {"type": "string", "description": "Expected project timeline"},
            "preferred_contact_method": {"type": "string", "description": "Preferred contact method"},
            "consent_to_contact": {"type": "boolean", "description": "Whether customer consents to be contacted"},
        },
    },
}

SAVE_LEAD_TOOL = {
    "name": "save_lead",
    "description": "Save the collected lead information to the database. Only call when you have enough information (at least name, contact, service interest, and requirements).",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}