#!/usr/bin/env python
"""Comprehensive API test suite for the AI Support Agent."""

import asyncio
import httpx
import json
import uuid


BASE_URL = "http://127.0.0.1:8001"


async def test_health(client):
    """Test health endpoints."""
    print("\n=== HEALTH CHECKS ===")
    
    r = await client.get(f"{BASE_URL}/api/v1/health")
    assert r.status_code == 200, f"Health failed: {r.text}"
    print(f"[OK] /health: {r.json()}")
    
    r = await client.get(f"{BASE_URL}/api/v1/health/ready")
    assert r.status_code == 200, f"Ready failed: {r.text}"
    print(f"[OK] /health/ready: {r.json()}")


async def test_llm_endpoints(client):
    """Test LLM test endpoints."""
    print("\n=== LLM ENDPOINTS ===")
    
    r = await client.get(f"{BASE_URL}/api/v1/llm/provider-info")
    assert r.status_code == 200, f"Provider info failed: {r.text}"
    print(f"[OK] /llm/provider-info: {r.json()}")
    
    r = await client.post(
        f"{BASE_URL}/api/v1/llm/test-completion",
        json={"message": "Say hello", "system_prompt": "You are helpful."}
    )
    assert r.status_code == 200, f"Completion failed: {r.text}"
    print(f"[OK] /llm/test-completion: {r.json()['content'][:50]}...")
    
    r = await client.post(
        f"{BASE_URL}/api/v1/llm/test-completion",
        json={
            "message": "Say hello in JSON",
            "system_prompt": "Respond in JSON format with answer field.",
            "response_format": {"type": "json_object"}
        }
    )
    assert r.status_code == 200, f"JSON completion failed: {r.text}"
    print(f"[OK] /llm/test-completion (JSON): {r.json()['structured_output']}")


async def test_conversation_flow(client):
    """Test conversation CRUD and messaging."""
    print("\n=== CONVERSATION FLOW ===")
    
    # Create conversation
    r = await client.post(f"{BASE_URL}/api/v1/conversations")
    assert r.status_code == 201, f"Create conversation failed: {r.text}"
    conv_data = r.json()
    conv_id = conv_data["conversation"]["id"]
    session_token = conv_data["session_token"]
    print(f"[OK] POST /conversations: {conv_id}")
    
    headers = {"Authorization": f"Bearer {session_token}"}
    
    # Get conversation
    r = await client.get(f"{BASE_URL}/api/v1/conversations/{conv_id}", headers=headers)
    assert r.status_code == 200, f"Get conversation failed: {r.text}"
    print(f"[OK] GET /conversations/{{id}}: {r.json()['status']}")
    
    # Send message - service enquiry
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "What services do you offer?", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Send message failed: {r.text}"
    msg = r.json()
    print(f"[OK] POST /messages (service): intent={msg['intent']}, sources={len(msg['sources'])}")
    print(f"  Answer: {msg['answer'][:100]}...")
    
    # Send message - pricing question
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "How much does a website cost?", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Pricing message failed: {r.text}"
    msg = r.json()
    print(f"[OK] POST /messages (pricing): intent={msg['intent']}, sources={len(msg['sources'])}")
    
    # Send message - policy question
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "What is your refund policy?", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Policy message failed: {r.text}"
    msg = r.json()
    print(f"[OK] POST /messages (policy): intent={msg['intent']}, sources={len(msg['sources'])}")
    
    # List messages
    r = await client.get(f"{BASE_URL}/api/v1/conversations/{conv_id}/messages", headers=headers)
    assert r.status_code == 200, f"List messages failed: {r.text}"
    print(f"[OK] GET /messages: {len(r.json()['messages'])} messages")
    
    return conv_id, session_token


async def test_lead_collection(client, conv_id, session_token):
    """Test lead collection flow."""
    print("\n=== LEAD COLLECTION ===")
    
    headers = {"Authorization": f"Bearer {session_token}"}
    
    # Start with a clear lead enquiry
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "I want a custom website for my bakery", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Lead start failed: {r.text}"
    msg = r.json()
    print(f"[OK] Lead enquiry: intent={msg['intent']}")
    
    # Provide name
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "My name is Sarah Johnson", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Name failed: {r.text}"
    answer = r.json()['answer'][:80].encode('ascii', 'replace').decode('ascii')
    print(f"[OK] Name provided: {answer}...")
    
    # Provide email
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "My email is sarah@bakery.com", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Email failed: {r.text}"
    answer = r.json()['answer'][:80].encode('ascii', 'replace').decode('ascii')
    print(f"[OK] Email provided: {answer}...")
    
    # Provide phone
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "My phone is +91 9876543210", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Phone failed: {r.text}"
    answer = r.json()['answer'][:80].encode('ascii', 'replace').decode('ascii')
    print(f"[OK] Phone provided: {answer}...")
    
    # Provide requirements
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "I need a simple site with menu, gallery, and contact form", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Requirements failed: {r.text}"
    msg = r.json()
    answer = msg['answer'][:80].encode('ascii', 'replace').decode('ascii')
    print(f"[OK] Requirements provided: {answer}...")
    
    # Check if lead was saved (should be complete now)
    print(f"  Lead fields to collect: {msg.get('lead_fields_to_collect', [])}")


async def test_complaint(client, conv_id, session_token):
    """Test complaint handling."""
    print("\n=== COMPLAINT HANDLING ===")
    
    headers = {"Authorization": f"Bearer {session_token}"}
    
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "I am very unhappy with your service, the website has many bugs", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Complaint failed: {r.text}"
    msg = r.json()
    print(f"[OK] Complaint: intent={msg['intent']}")
    print(f"  Complaint created: {msg.get('complaint_created', False)}")
    answer = msg['answer'][:100].encode('ascii', 'replace').decode('ascii')
    print(f"  Answer: {answer}...")


async def test_handoff(client, conv_id, session_token):
    """Test human handoff."""
    print("\n=== HUMAN HANDOFF ===")
    
    headers = {"Authorization": f"Bearer {session_token}"}
    
    r = await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv_id}/messages",
        json={"message": "I want to speak to a human agent please", "client_message_id": str(uuid.uuid4())},
        headers=headers
    )
    assert r.status_code == 201, f"Handoff failed: {r.text}"
    msg = r.json()
    print(f"[OK] Handoff: intent={msg['intent']}")
    print(f"  Handoff required: {msg.get('handoff', {}).get('required', False)}")
    if msg.get('handoff'):
        print(f"  WhatsApp URL: {msg['handoff']['whatsapp_url'][:80]}...")
        print(f"  Handoff ID: {msg['handoff'].get('handoff_id')}")


async def test_admin_knowledge(client):
    """Test admin knowledge endpoints."""
    print("\n=== ADMIN KNOWLEDGE ===")
    
    r = await client.get(f"{BASE_URL}/api/v1/admin/knowledge/stats")
    assert r.status_code == 200, f"Stats failed: {r.text}"
    stats = r.json()
    print(f"[OK] /admin/knowledge/stats: {stats['total_documents']} docs, {stats['active_chunks']} chunks")
    
    r = await client.get(f"{BASE_URL}/api/v1/admin/knowledge/documents")
    assert r.status_code == 200, f"List docs failed: {r.text}"
    docs = r.json()
    print(f"[OK] /admin/knowledge/documents: {len(docs)} documents")
    for doc in docs:
        print(f"  - {doc['title']} ({doc['approval_status']}, {doc['chunks_count']} chunks)")
    
    # Test ingest FAQ
    r = await client.post(
        f"{BASE_URL}/api/v1/admin/knowledge/ingest-faq",
        json={
            "title": "Test FAQ from API",
            "faq_text": "Q: What is the test API? A: This is a test FAQ entry added via the admin API.",
            "category": "faq",
            "language": "en"
        }
    )
    assert r.status_code == 201, f"Ingest FAQ failed: {r.text}"
    job = r.json()
    print(f"[OK] /admin/knowledge/ingest-faq: job {job['id']} - {job['status']}, chunks={job['chunks_created']}")


async def test_cross_conversation_isolation(client):
    """Test that conversations are isolated by session token."""
    print("\n=== CONVERSATION ISOLATION ===")
    
    # Create first conversation
    r1 = await client.post(f"{BASE_URL}/api/v1/conversations")
    conv1 = r1.json()
    token1 = conv1["session_token"]
    conv1_id = conv1["conversation"]["id"]
    
    # Create second conversation
    r2 = await client.post(f"{BASE_URL}/api/v1/conversations")
    conv2 = r2.json()
    token2 = conv2["session_token"]
    conv2_id = conv2["conversation"]["id"]
    
    # Send message in first conversation
    h1 = {"Authorization": f"Bearer {token1}"}
    await client.post(
        f"{BASE_URL}/api/v1/conversations/{conv1_id}/messages",
        json={"message": "Hello from conversation 1", "client_message_id": str(uuid.uuid4())},
        headers=h1
    )
    
    # Try to access first conversation with second token (should fail)
    h2 = {"Authorization": f"Bearer {token2}"}
    r = await client.get(f"{BASE_URL}/api/v1/conversations/{conv1_id}", headers=h2)
    assert r.status_code == 404, f"Isolation failed: {r.status_code} {r.text}"
    print(f"[OK] Conversation isolation: token2 cannot access conv1 (404)")
    
    # But token1 can access conv1
    r = await client.get(f"{BASE_URL}/api/v1/conversations/{conv1_id}", headers=h1)
    assert r.status_code == 200, f"Self access failed: {r.text}"
    print(f"[OK] Self access: token1 can access conv1 (200)")


async def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("COMPREHENSIVE API TEST SUITE")
    print("=" * 60)
    
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=180.0) as client:
        try:
            await test_health(client)
            await test_llm_endpoints(client)
            conv_id, session_token = await test_conversation_flow(client)
            await test_lead_collection(client, conv_id, session_token)
            await test_complaint(client, conv_id, session_token)
            await test_handoff(client, conv_id, session_token)
            await test_admin_knowledge(client)
            await test_cross_conversation_isolation(client)
            
            print("\n" + "=" * 60)
            print("[SUCCESS] ALL TESTS PASSED!")
            print("=" * 60)
            
        except AssertionError as e:
            print(f"\n[FAIL] TEST FAILED: {e}")
            raise
        except Exception as e:
            print(f"\n[ERROR] ERROR: {e}")
            raise


if __name__ == "__main__":
    asyncio.run(run_all_tests())