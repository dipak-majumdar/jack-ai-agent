"""Agent state management."""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.agent.schemas import AgentState


@dataclass
class AgentRunState:
    """Runtime state for a single agent turn."""

    conversation_id: uuid.UUID
    customer_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None
    current_message: str = ""
    recent_messages: list[dict[str, Any]] = field(default_factory=list)
    customer_context: dict[str, Any] = field(default_factory=dict)
    detected_intent: str | None = None
    lead_data: dict[str, Any] = field(default_factory=dict)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    escalation_reason: str | None = None
    handoff_state: str | None = None
    response_status: str = "pending"
    language: str = "en"
    consecutive_failures: int = 0
    clarification_rounds: int = 0

    def to_schema(self) -> AgentState:
        """Convert to schema."""
        return AgentState(
            conversation_id=self.conversation_id,
            customer_id=self.customer_id,
            session_id=self.session_id,
            current_message=self.current_message,
            recent_messages=self.recent_messages,
            customer_context=self.customer_context,
            detected_intent=self.detected_intent,
            lead_data=self.lead_data,
            retrieved_chunks=self.retrieved_chunks,
            tool_calls=self.tool_calls,
            escalation_reason=self.escalation_reason,
            handoff_state=self.handoff_state,
            response_status=self.response_status,
            language=self.language,
        )

    @classmethod
    def from_schema(cls, schema: AgentState) -> "AgentRunState":
        """Create from schema."""
        return cls(
            conversation_id=schema.conversation_id,
            customer_id=schema.customer_id,
            session_id=schema.session_id,
            current_message=schema.current_message,
            recent_messages=schema.recent_messages,
            customer_context=schema.customer_context,
            detected_intent=schema.detected_intent,
            lead_data=schema.lead_data,
            retrieved_chunks=schema.retrieved_chunks,
            tool_calls=schema.tool_calls,
            escalation_reason=schema.escalation_reason,
            handoff_state=schema.handoff_state,
            response_status=schema.response_status,
            language=schema.language,
        )


class ConversationMemory:
    """Manage conversation memory and context."""

    def __init__(self, max_recent_messages: int = 15):
        self.max_recent_messages = max_recent_messages

    def build_context(
        self,
        recent_messages: list[dict[str, Any]],
        customer_context: dict[str, Any],
        current_message: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build message context for LLM."""
        messages = []

        # Add system prompt (will be added by orchestrator)

        # Add conversation summary if available
        if customer_context.get("summary"):
            messages.append(
                {
                    "role": "system",
                    "content": f"Conversation summary: {customer_context['summary']}",
                }
            )

        # Add relevant customer facts
        if customer_context.get("facts"):
            facts_str = "\n".join(f"- {k}: {v}" for k, v in customer_context["facts"].items())
            messages.append(
                {
                    "role": "system",
                    "content": f"Customer facts: {facts_str}",
                }
            )

        # Add recent messages (bounded)
        for msg in recent_messages[-self.max_recent_messages :]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        # Add retrieved knowledge
        if retrieved_chunks:
            knowledge_str = self._format_retrieved_chunks(retrieved_chunks)
            messages.append(
                {
                    "role": "system",
                    "content": f"Retrieved knowledge:\n{knowledge_str}",
                }
            )

        # Add current message
        messages.append({"role": "user", "content": current_message})

        return messages

    def _format_retrieved_chunks(self, chunks: list[dict[str, Any]]) -> str:
        """Format retrieved chunks for context."""
        lines = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("title", "Unknown")
            url = chunk.get("source_url", "")
            content = chunk.get("content", "")
            score = chunk.get("score", 0)
            lines.append(f"[{i}] {source} (score: {score:.2f})")
            if url:
                lines.append(f"    URL: {url}")
            lines.append(f"    {content[:500]}...")
        return "\n".join(lines)

    def extract_facts(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Extract structured facts from conversation history."""
        facts = {}
        # Simple extraction - in practice could use LLM
        for msg in messages:
            if msg["role"] == "user":
                content = msg["content"].lower()
                # Look for explicit mentions
                if "my name is" in content or "i'm " in content or "i am " in content:
                    # Could extract name with NLP
                    pass
                if "@" in content and "." in content:
                    # Could extract email
                    pass
        return facts

    def summarize_conversation(self, messages: list[dict[str, Any]]) -> str:
        """Generate a brief conversation summary."""
        if not messages:
            return ""

        user_messages = [m["content"] for m in messages if m["role"] == "user"]
        if not user_messages:
            return ""

        # Simple summary - first and last user messages
        topics = []
        for msg in user_messages[:3]:
            topics.append(msg[:100])
        if len(user_messages) > 3:
            topics.append("...")
            topics.append(user_messages[-1][:100])

        return " | ".join(topics)