#!/usr/bin/env python
"""Test script to verify the AI agent works end-to-end with RAG."""

import asyncio
import uuid
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.database.connection import make_session_factory
from app.database.models import Base
from app.main import create_app
from app.agent import create_agent_orchestrator
from app.agent.schemas import AgentInput
from app.llm import MockLLMProvider
from app.rag.embeddings import MockEmbeddingProvider
from app.services import conversation_service as svc


async def test_agent():
    """Test the agent with a real conversation and RAG."""
    # Load settings from .env but override for testing
    settings = Settings(
        embedding_provider="mock",
        embedding_dimensions=384,
        llm_provider="mock",
        llm_model="mock-model",
        rag_top_k=5,
        rag_final_k=3,
    )

    # Create engine and tables (use SQLite for testing)
    engine = create_async_engine("sqlite+aiosqlite:///./test_agent.db", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = make_session_factory(engine)
    app = create_app(settings)
    app.state.engine = engine
    app.state.session_factory = session_factory

    async with session_factory() as db:
        # Create conversation
        conversation, token = await svc.create_conversation(db, settings, "test-agent")
        print(f"Created conversation: {conversation.id}")
        print(f"Session token: {token[:20]}...")

        # Create agent with mock providers
        mock_llm = MockLLMProvider(model="mock-model")
        # Set up mock responses for intent classification and final responses
        mock_llm.set_responses([
            # Message 1: service_enquiry
            "service_enquiry",
            "Based on our knowledge base, Web Idea Solution offers custom website development, e-commerce solutions, web application development, mobile app development, digital marketing (SEO, SEM, social media), UI/UX design, and software consulting. We build responsive, fast, and secure custom websites tailored to your brand and business needs. Could you tell me more about what specific type of website or application you're looking for?",
            # Message 2: pricing_question
            "pricing_question",
            "According to our information, website pricing varies based on project scope, complexity, features, and timeline. We provide customized quotes after understanding your requirements. A basic business website typically takes 4-6 weeks, while e-commerce sites take 8-12 weeks. We work on a milestone-based payment structure: 25% deposit to start, 50% at design approval/development midpoint, 25% at launch. For a detailed quote, I'd recommend speaking with our team.",
            # Message 3: complaint
            "complaint",
            "I'm sorry to hear about your experience. I've recorded your complaint and our team will review it. Our support policy includes 30 days of free bug fixes post-launch, with extended support plans available. Response times are: Critical - 4 hours, High - 8 hours, Normal - 24 hours. Is there anything else I can help with while you wait for our team to follow up?",
            # Message 4: human_request
            "human_request",
            "I don't have enough verified information to answer this confidently. Our support team can help you further on WhatsApp.",
        ])
        mock_embedding = MockEmbeddingProvider(dimensions=384)

        agent = await create_agent_orchestrator(db, settings, llm_provider=mock_llm)
        # Override embedding provider
        agent.embedding_provider = mock_embedding
        agent.retriever = agent.retriever.__class__(db, mock_embedding, settings.rag_top_k, settings.rag_final_k)

        # Test messages
        test_messages = [
            "Hello, I'm interested in your web development services",
            "What is your pricing for an e-commerce website?",
            "I want to file a complaint about a previous project",
            "Can I speak to a human?",
        ]

        for i, msg in enumerate(test_messages):
            print(f"\n--- Message {i+1}: {msg} ---")

            # Get conversation with lock
            session = await svc.authenticate_session(db, settings, token)
            conversation = await svc.get_owned_conversation(db, session, conversation.id, lock=True)

            # Add user message
            user_msg, _ = await svc.add_message(db, conversation, "user", msg, f"client-{i}")

            # Get recent messages
            recent = await svc.get_recent_messages(db, conversation)

            # Process with agent
            agent_input = AgentInput(
                conversation_id=conversation.id,
                customer_message=msg,
                customer_id=conversation.customer_id,
                session_id=conversation.visitor_session_id,
                language="en",
                recent_messages=recent,
                customer_context={"summary": conversation.summary, "facts": {}},
            )

            agent_output = await agent.process_message(agent_input)

            # Add assistant message
            await svc.add_assistant_message(
                db,
                conversation,
                content=agent_output.answer,
                metadata={
                    "intent": agent_output.intent,
                    "needs_clarification": agent_output.needs_clarification,
                    "handoff_required": agent_output.handoff_required,
                    "source_ids": agent_output.source_ids,
                },
                model_provider=settings.llm_provider,
                model_name=settings.llm_model,
            )

            print(f"Intent: {agent_output.intent}")
            print(f"Answer: {agent_output.answer}")
            print(f"Handoff required: {agent_output.handoff_required}")
            if agent_output.handoff_required:
                print(f"Handoff reason: {agent_output.handoff_reason}")
            print(f"Sources: {len(agent_output.source_ids)} chunks")

        # Print final conversation
        messages = await svc.list_messages(db, conversation)
        print("\n=== Full Conversation ===")
        for m in messages:
            print(f"[{m.role}] {m.content[:150]}...")

    await engine.dispose()
    print("\nAgent test completed successfully!")


if __name__ == "__main__":
    asyncio.run(test_agent())