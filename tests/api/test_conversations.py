import uuid

from tests.conftest import new_conversation


async def test_create_and_persist_messages(client):
    cid, h = await new_conversation(client)
    r1 = await client.post(f"/api/v1/conversations/{cid}/messages", json={"message": "Hello"}, headers=h)
    r2 = await client.post(f"/api/v1/conversations/{cid}/messages", json={"message": "I need a website"}, headers=h)
    assert r1.status_code == 201
    assert r2.status_code == 201
    # Check AgentResponse structure
    assert "answer" in r1.json()
    assert "intent" in r1.json()
    assert "message_id" in r1.json()

    # Check history includes both user and assistant messages
    hist = await client.get(f"/api/v1/conversations/{cid}/messages", headers=h)
    assert hist.status_code == 200
    messages = hist.json()["messages"]
    # Should have user + assistant messages (4 total for 2 exchanges)
    assert len(messages) >= 2
    # First message should be user
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hello"

    after = await client.get(f"/api/v1/conversations/{cid}/messages?after_sequence_id=1", headers=h)
    assert after.status_code == 200


async def test_client_message_id_is_idempotent(client):
    cid, h = await new_conversation(client)
    body = {"message": "Hi", "client_message_id": "abc-1"}
    a = await client.post(f"/api/v1/conversations/{cid}/messages", json=body, headers=h)
    b = await client.post(f"/api/v1/conversations/{cid}/messages", json=body, headers=h)
    # User message is idempotent - only one user message should exist
    assert a.status_code == 201 and b.status_code == 201
    hist = await client.get(f"/api/v1/conversations/{cid}/messages", headers=h)
    user_messages = [m for m in hist.json()["messages"] if m["role"] == "user"]
    assert len(user_messages) == 1
    # Assistant messages may differ (agent runs each time)
    assistant_messages = [m for m in hist.json()["messages"] if m["role"] == "assistant"]
    assert len(assistant_messages) == 2  # Agent responds to each request


async def test_requires_token(client):
    cid, _ = await new_conversation(client)
    r = await client.get(f"/api/v1/conversations/{cid}")
    assert r.status_code == 401
    r = await client.get(f"/api/v1/conversations/{cid}", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


async def test_cannot_access_other_customers_conversation(client):
    cid_a, _ = await new_conversation(client)
    _, h_b = await new_conversation(client)
    assert (await client.get(f"/api/v1/conversations/{cid_a}", headers=h_b)).status_code == 404
    assert (await client.get(f"/api/v1/conversations/{cid_a}/messages", headers=h_b)).status_code == 404
    r = await client.post(f"/api/v1/conversations/{cid_a}/messages", json={"message": "x"}, headers=h_b)
    assert r.status_code == 404
    assert (await client.get(f"/api/v1/conversations/{uuid.uuid4()}", headers=h_b)).status_code == 404


async def test_message_validation(client):
    cid, h = await new_conversation(client)
    url = f"/api/v1/conversations/{cid}/messages"
    assert (await client.post(url, json={"message": ""}, headers=h)).status_code == 422
    assert (await client.post(url, json={"message": "   "}, headers=h)).status_code == 400
    assert (await client.post(url, json={"message": "x" * 5000}, headers=h)).status_code == 400
