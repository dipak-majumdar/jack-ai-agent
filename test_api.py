"""Test the API endpoints."""
import httpx
import asyncio


async def test_health():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8001", timeout=30.0) as client:
        # Test health
        r = await client.get("/api/v1/health")
        print(f"Health: {r.status_code} - {r.json()}")

        # Test LLM provider info
        r = await client.get("/api/v1/llm/provider-info")
        print(f"LLM Provider Info: {r.status_code} - {r.json()}")

        # Test completion with mock
        r = await client.post(
            "/api/v1/llm/test-completion",
            json={"message": "Hello, how are you?", "system_prompt": "You are a helpful assistant."},
        )
        print(f"Test Completion: {r.status_code} - {r.json()}")

        # Test completion with structured output
        r = await client.post(
            "/api/v1/llm/test-completion",
            json={
                "message": "Hello, how are you?",
                "system_prompt": "You are a helpful assistant. Respond in JSON format.",
                "response_format": {"type": "json_object"},
            },
        )
        print(f"Test Completion (JSON): {r.status_code} - {r.json()}")

        # Test conversation creation
        r = await client.post("/api/v1/conversations")
        print(f"Create Conversation: {r.status_code} - {r.json()}")
        conversation_data = r.json()
        conversation_id = conversation_data["conversation"]["id"]
        session_token = conversation_data["session_token"]
        print(f"  Conversation ID: {conversation_id}")
        print(f"  Session Token: {session_token[:20]}...")

        # Test sending a message
        headers = {"Authorization": f"Bearer {session_token}"}
        r = await client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            json={"message": "I need help with website development", "client_message_id": "test-1"},
            headers=headers,
        )
        print(f"Send Message: {r.status_code} - {r.json()}")

        # Test listing messages
        r = await client.get(
            f"/api/v1/conversations/{conversation_id}/messages",
            headers=headers,
        )
        print(f"List Messages: {r.status_code} - {r.json()}")

        # Test getting conversation
        r = await client.get(
            f"/api/v1/conversations/{conversation_id}",
            headers=headers,
        )
        print(f"Get Conversation: {r.status_code} - {r.json()}")


if __name__ == "__main__":
    asyncio.run(test_health())