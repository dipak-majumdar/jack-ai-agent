"""Agent policies and validation rules."""

from dataclasses import dataclass
from typing import Any


@dataclass
class AgentPolicies:
    """Configuration for agent behavior policies."""

    # Evidence requirements
    min_chunks_for_answer: int = 1
    min_relevance_score: float = 0.3
    require_approved_sources: bool = True

    # Escalation thresholds
    max_consecutive_failures: int = 3
    max_clarification_rounds: int = 2
    auto_escalate_on_complaint: bool = True
    auto_escalate_on_legal_keywords: bool = True

    # Lead collection
    required_lead_fields: list[str] = None  # Will be set in __post_init__
    ask_one_field_at_a_time: bool = True

    # Complaint handling
    complaint_keywords: list[str] = None  # Will be set in __post_init__
    escalation_keywords: list[str] = None  # Will be set in __post_init__

    # Language
    supported_languages: list[str] = None  # Will be set in __post_init__
    default_language: str = "en"

    # Token limits
    max_context_tokens: int = 8000
    max_response_tokens: int = 1000

    def __post_init__(self):
        if self.required_lead_fields is None:
            self.required_lead_fields = ["name", "email_or_phone", "service_interest", "requirements"]

        if self.complaint_keywords is None:
            self.complaint_keywords = [
                "complaint", "complain", "unhappy", "dissatisfied", "problem", "issue",
                "wrong", "bad", "terrible", "awful", "horrible", "disappointed",
                "frustrated", "angry", "upset", "refund", "cancel", "lawsuit",
                "legal", "lawyer", "court", "sue", "damages", "compensation",
                "शिकायत", "नाखुश", "समस्या", "गलत", "बुरा", "निराश",
                "शिकায়ত", "দুঃখিত", "সমস্যা", "ভুল", "খারাপ", "নিরাশ",
            ]

        if self.escalation_keywords is None:
            self.escalation_keywords = [
                "lawyer", "attorney", "legal action", "lawsuit", "court", "sue",
                "refund", "money back", "compensation", "damages",
                "data breach", "privacy", "gdpr", "personal data",
                "safety", "harm", "danger", "threat",
                "वकील", "कानूनी", "मुकदमा", "रिफंड", "पैसा वापस",
                "বকিল", "কানুন", "মামলা", "রিফান্ড", "পারিশোধিক",
            ]

        if self.supported_languages is None:
            self.supported_languages = ["en", "hi", "bn"]

    def should_escalate(self, message: str, consecutive_failures: int = 0) -> tuple[bool, str | None]:
        """Check if conversation should be escalated."""
        message_lower = message.lower()

        # Check for explicit human request
        human_request_keywords = ["human", "agent", "person", "real person", "talk to someone", "speak to someone"]
        if any(kw in message_lower for kw in human_request_keywords):
            return True, "customer_request"

        # Check for escalation keywords
        if self.auto_escalate_on_legal_keywords:
            if any(kw in message_lower for kw in self.escalation_keywords):
                return True, "sensitive_issue"

        # Check for consecutive failures
        if consecutive_failures >= self.max_consecutive_failures:
            return True, "repeated_failure"

        return False, None

    def is_complaint(self, message: str) -> bool:
        """Detect if message contains complaint language."""
        message_lower = message.lower()
        return any(kw in message_lower for kw in self.complaint_keywords)

    def get_system_prompt(self, language: str) -> str:
        """Get system prompt for language."""
        from app.agent.prompts import SYSTEM_PROMPT, HINDI_SYSTEM_PROMPT, BENGALI_SYSTEM_PROMPT

        if language == "hi":
            return HINDI_SYSTEM_PROMPT
        elif language == "bn":
            return BENGALI_SYSTEM_PROMPT
        return SYSTEM_PROMPT


# Default policies instance
DEFAULT_POLICIES = AgentPolicies()