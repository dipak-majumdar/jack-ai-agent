"""LLM provider interface and base classes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, Optional

from pydantic import BaseModel, Field, ValidationError


class LLMMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class LLMTool(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class LLMResponse:
    content: str
    usage: LLMUsage
    tool_calls: list[dict] | None = None
    model: str = ""
    finish_reason: str = "stop"


class AgentResponse(BaseModel):
    """Structured output schema for the support agent."""

    answer: str = Field(description="Customer-facing response")
    intent: str = Field(description="Detected intent category")
    needs_clarification: bool = Field(default=False, description="Whether clarification is needed")
    lead_fields_to_collect: list[str] = Field(default_factory=list, description="Lead fields to ask for")
    complaint_created: bool = Field(default=False, description="Whether a complaint was created")
    handoff_required: bool = Field(default=False, description="Whether human handoff is required")
    handoff_reason: str | None = Field(default=None, description="Reason for handoff if required")
    source_ids: list[str] = Field(default_factory=list, description="Source document IDs used")
    language: str = Field(default="en", description="Response language")


def validate_agent_response(content: str) -> AgentResponse:
    """Validate and parse agent response from JSON content.

    Args:
        content: Raw JSON string from LLM

    Returns:
        Validated AgentResponse

    Raises:
        ValueError: If content is not valid JSON or doesn't match schema
    """
    import json
    from pydantic import ValidationError as PydanticValidationError

    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in response: {e}")

    try:
        return AgentResponse.model_validate(data)
    except PydanticValidationError as e:
        raise ValueError(f"Response validation failed: {e}")


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key

    @abstractmethod
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[LLMTool] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict | None = None,
    ) -> LLMResponse:
        """Generate a completion."""
        pass

    @abstractmethod
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: list[LLMTool] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Stream a completion."""
        pass

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        pass


class MockLLMProvider(LLMProvider):
    """Mock provider for testing without external API calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._responses: list[str] = []
        self._index = 0

    def set_responses(self, responses: list[str]) -> None:
        self._responses = responses
        self._index = 0

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[LLMTool] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict | None = None,
    ) -> LLMResponse:
        if self._index < len(self._responses):
            content = self._responses[self._index]
        else:
            content = "Mock response"
        self._index += 1
        return LLMResponse(
            content=content,
            usage=LLMUsage(input_tokens=10, output_tokens=20),
            model=self.model,
        )

    async def stream(
        self,
        messages: list[LLMMessage],
        tools: list[LLMTool] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        content = "Mock streamed response"
        for chunk in content.split():
            yield chunk + " "

    def count_tokens(self, text: str) -> int:
        return len(text) // 4