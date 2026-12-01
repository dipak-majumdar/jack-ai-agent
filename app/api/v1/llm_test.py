"""LLM test endpoints for development and debugging."""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm.base import LLMMessage, validate_agent_response
from app.llm.factory import create_llm_provider

router = APIRouter(prefix="/llm", tags=["llm-test"])


class TestCompletionRequest(BaseModel):
    """Request for test completion."""

    message: str
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    response_format: dict | None = None


class TestCompletionResponse(BaseModel):
    """Response for test completion."""

    content: str
    usage: dict
    model: str
    finish_reason: str
    structured_output: dict | None = None


@router.post("/test-completion", response_model=TestCompletionResponse)
async def test_completion(
    request: TestCompletionRequest,
    settings: Settings = Depends(get_settings),
) -> TestCompletionResponse:
    """Test LLM completion with current provider configuration.

    This endpoint is for development/testing only and should be disabled in production.
    """
    if settings.app_env == "production":
        raise HTTPException(status_code=404, detail="Not available in production")

    try:
        provider = create_llm_provider(settings)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"LLM provider not configured: {e}")

    messages = []
    if request.system_prompt:
        messages.append(LLMMessage(role="system", content=request.system_prompt))
    messages.append(LLMMessage(role="user", content=request.message))

    try:
        response = await provider.complete(
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            response_format=request.response_format,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")

    structured_output = None
    if request.response_format and request.response_format.get("type") == "json_object":
        try:
            structured_output = validate_agent_response(response.content).model_dump()
        except ValueError:
            # Response is JSON but not valid agent response schema
            import json
            try:
                structured_output = json.loads(response.content)
            except json.JSONDecodeError:
                pass

    return TestCompletionResponse(
        content=response.content,
        usage={
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.total_tokens,
        },
        model=response.model,
        finish_reason=response.finish_reason,
        structured_output=structured_output,
    )


@router.get("/provider-info")
async def provider_info(settings: Settings = Depends(get_settings)) -> dict:
    """Get information about the configured LLM provider."""
    return {
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "base_url": settings.llm_base_url,
        "has_api_key": bool(settings.llm_api_key),
    }