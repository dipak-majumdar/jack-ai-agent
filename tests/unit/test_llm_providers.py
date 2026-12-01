"""Tests for LLM providers."""

import pytest

from app.config import Settings
from app.llm.base import LLMMessage, MockLLMProvider, AgentResponse, validate_agent_response
from app.llm.factory import create_llm_provider


def test_mock_provider_creation():
    """Test that mock provider can be created from factory."""
    settings = Settings(app_env="test", app_secret_key="test-secret", llm_provider="mock", llm_model="test-model")
    provider = create_llm_provider(settings)
    assert isinstance(provider, MockLLMProvider)
    assert provider.model == "test-model"


@pytest.mark.asyncio
async def test_mock_provider_complete():
    """Test mock provider completion."""
    provider = MockLLMProvider(model="test-model")
    provider.set_responses(["Test response 1", "Test response 2"])

    messages = [LLMMessage(role="user", content="Hello")]
    response = await provider.complete(messages)

    assert response.content == "Test response 1"
    assert response.model == "test-model"
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 20


@pytest.mark.asyncio
async def test_mock_provider_stream():
    """Test mock provider streaming."""
    provider = MockLLMProvider(model="test-model")

    messages = [LLMMessage(role="user", content="Hello")]
    chunks = []
    async for chunk in provider.stream(messages):
        chunks.append(chunk)

    assert len(chunks) > 0
    assert "Mock" in "".join(chunks)


@pytest.mark.asyncio
async def test_mock_provider_with_tools():
    """Test mock provider with tools."""
    provider = MockLLMProvider(model="test-model")

    from app.llm.base import LLMTool

    tools = [
        LLMTool(
            name="search_knowledge_base",
            description="Search the knowledge base",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        )
    ]

    messages = [LLMMessage(role="user", content="Search for something")]
    response = await provider.complete(messages, tools=tools)

    assert response.content == "Mock response"
    assert response.tool_calls is None  # Mock doesn't simulate tool calls


def test_mock_provider_count_tokens():
    """Test mock provider token counting."""
    provider = MockLLMProvider(model="test-model")
    count = provider.count_tokens("Hello world")
    assert count == len("Hello world") // 4


def test_unknown_provider_raises():
    """Test that unknown provider raises error."""
    settings = Settings(app_env="test", app_secret_key="test-secret", llm_provider="unknown")
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        create_llm_provider(settings)


def test_nvidia_nim_requires_api_key():
    """Test that NVIDIA NIM provider requires API key."""
    settings = Settings(
        app_env="test",
        app_secret_key="test-secret",
        llm_provider="nvidia_nim",
        llm_model="test-model",
        llm_api_key="",  # Explicitly empty to override .env
    )
    with pytest.raises(ValueError, match="LLM_API_KEY is required"):
        create_llm_provider(settings)


def test_nvidia_nim_requires_model():
    """Test that NVIDIA NIM provider requires model."""
    settings = Settings(
        app_env="test",
        app_secret_key="test-secret",
        llm_provider="nvidia_nim",
        llm_api_key="test-key",
        llm_model="",  # Explicitly empty to override .env
    )
    with pytest.raises(ValueError, match="LLM_MODEL is required"):
        create_llm_provider(settings)


def test_agent_response_schema_valid():
    """Test that valid agent response passes validation."""
    valid_json = """{
        "answer": "Hello! How can I help you?",
        "intent": "greeting",
        "needs_clarification": false,
        "lead_fields_to_collect": [],
        "complaint_created": false,
        "handoff_required": false,
        "handoff_reason": null,
        "source_ids": [],
        "language": "en"
    }"""
    response = validate_agent_response(valid_json)
    assert response.answer == "Hello! How can I help you?"
    assert response.intent == "greeting"
    assert response.needs_clarification is False
    assert response.language == "en"


def test_agent_response_schema_invalid_json():
    """Test that invalid JSON raises ValidationError."""
    with pytest.raises(Exception, match="Invalid JSON"):
        validate_agent_response("not valid json")


def test_agent_response_schema_missing_fields():
    """Test that missing required fields raises ValidationError."""
    invalid_json = """{"answer": "Hello"}"""
    with pytest.raises(Exception):
        validate_agent_response(invalid_json)


def test_agent_response_schema_extra_fields_allowed():
    """Test that extra fields are allowed (Pydantic default)."""
    json_with_extra = """{
        "answer": "Hello",
        "intent": "greeting",
        "needs_clarification": false,
        "lead_fields_to_collect": [],
        "complaint_created": false,
        "handoff_required": false,
        "handoff_reason": null,
        "source_ids": [],
        "language": "en",
        "extra_field": "ignored"
    }"""
    response = validate_agent_response(json_with_extra)
    assert response.answer == "Hello"