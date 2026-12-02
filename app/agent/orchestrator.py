"""Agent orchestrator - main entry point for processing messages."""

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.policies import DEFAULT_POLICIES, AgentPolicies
from app.agent.prompts import INTENT_CLASSIFICATION_PROMPT, RESPONSE_GENERATION_PROMPT
from app.agent.schemas import AgentInput, AgentOutput
from app.agent.state import AgentRunState, ConversationMemory
from app.agent.tools.knowledge_search import SearchKnowledgeInput
from app.agent.tools import (
    CREATE_COMPLAINT_TOOL,
    CREATE_HANDOFF_TOOL,
    COLLECT_LEAD_TOOL,
    SAVE_LEAD_TOOL,
    SEARCH_KNOWLEDGE_TOOL,
    LeadData,
    collect_lead_information,
    create_complaint,
    create_handoff,
    save_lead,
    search_knowledge_base,
)
from app.config import Settings
from app.database.models import Conversation, Message
from app.llm import LLMMessage, LLMProvider, LLMTool, create_llm_provider
from app.rag.embeddings import create_embedding_provider
from app.rag.retriever import KnowledgeRetriever, create_retriever
from app.rag.reranker import create_reranker
from app.services.conversation_service import add_message


class AgentOrchestrator:
    """Orchestrate the support agent workflow."""

    def __init__(
        self,
        db: AsyncSession,
        settings: Settings,
        llm_provider: LLMProvider | None = None,
        policies: AgentPolicies | None = None,
    ):
        self.db = db
        self.settings = settings
        self.policies = policies or DEFAULT_POLICIES

        # Initialize LLM
        self.llm = llm_provider or create_llm_provider(settings)

        # Initialize embedding and retrieval
        self.embedding_provider = create_embedding_provider(settings)
        self.retriever = KnowledgeRetriever(
            db, self.embedding_provider, settings.rag_top_k, settings.rag_final_k
        )
        self.reranker = create_reranker(
            settings.reranker_provider, settings.reranker_model
        )

        # Initialize memory
        self.memory = ConversationMemory(max_recent_messages=settings.memory_recent_messages)

        # Tool definitions for LLM
        self.tools = [
            LLMTool(**SEARCH_KNOWLEDGE_TOOL),
            LLMTool(**COLLECT_LEAD_TOOL),
            LLMTool(**SAVE_LEAD_TOOL),
            LLMTool(**CREATE_COMPLAINT_TOOL),
            LLMTool(**CREATE_HANDOFF_TOOL),
        ]

        # Lead data state
        self.lead_data = LeadData()

    async def process_message(self, input_data: AgentInput) -> AgentOutput:
        """Process a customer message and generate a response."""
        # Initialize run state
        state = AgentRunState(
            conversation_id=input_data.conversation_id,
            customer_id=input_data.customer_id,
            session_id=input_data.session_id,
            current_message=input_data.customer_message,
            recent_messages=input_data.recent_messages,
            customer_context=input_data.customer_context,
            language=input_data.language,
        )

        # Step 1: Classify intent
        state.detected_intent = await self._classify_intent(state)

        # Step 2: Check for escalation
        should_escalate, escalation_reason = self.policies.should_escalate(
            state.current_message, state.consecutive_failures
        )
        if should_escalate:
            state.escalation_reason = escalation_reason
            return await self._handle_escalation(state)

        # Step 3: Check for complaint
        if self.policies.is_complaint(state.current_message):
            return await self._handle_complaint(state)

        # Step 4: Retrieve knowledge
        state.retrieved_chunks = await self._retrieve_knowledge(state)

        # Step 5: Check if we have enough evidence
        if not self._has_sufficient_evidence(state):
            return await self._handle_insufficient_evidence(state)

        # Step 6: Generate response (may involve tool calls)
        return await self._generate_response(state)

    async def _classify_intent(self, state: AgentRunState) -> str:
        """Classify the customer's intent."""
        messages = [
            LLMMessage(role="system", content=INTENT_CLASSIFICATION_PROMPT),
            LLMMessage(role="user", content=state.current_message),
        ]

        try:
            response = await self.llm.complete(messages, temperature=0.0, max_tokens=50)
            intent = response.content.strip().lower()
            # Validate intent
            valid_intents = [
                "service_enquiry",
                "pricing_question",
                "process_question",
                "policy_question",
                "lead_enquiry",
                "complaint",
                "human_request",
                "unsupported_question",
                "follow_up",
                "greeting",
            ]
            if intent in valid_intents:
                return intent
        except Exception:
            pass

        return "unsupported_question"

    async def _retrieve_knowledge(self, state: AgentRunState) -> list[dict[str, Any]]:
        """Retrieve relevant knowledge for the query."""
        # Expand query with context if it's a follow-up
        query = state.current_message
        if state.detected_intent == "follow_up" and state.recent_messages:
            # Use last user message for context
            last_user = next(
                (m["content"] for m in reversed(state.recent_messages) if m["role"] == "user"),
                "",
            )
            if last_user and last_user != state.current_message:
                query = f"{last_user} {state.current_message}"

        # Retrieve
        retrieved_chunks = await self.retriever.retrieve(
            query=query,
            language=state.language if state.language in self.policies.supported_languages else None,
        )

        # Convert RetrievedChunk objects to dicts
        chunks = [
            {
                "chunk_id": str(c.chunk_id),
                "document_id": str(c.document_id),
                "content": c.content,
                "heading_path": c.heading_path,
                "source_url": c.source_url,
                "title": c.title,
                "category": c.category,
                "language": c.language,
                "score": c.score,
                "metadata": c.metadata,
            }
            for c in retrieved_chunks
        ]

        # Rerank if available
        if self.reranker and chunks:
            from app.rag.retriever import RetrievedChunk

            rerank_chunks = [
                RetrievedChunk(
                    chunk_id=uuid.UUID(c["chunk_id"]),
                    document_id=uuid.UUID(c["document_id"]),
                    content=c["content"],
                    heading_path=c.get("heading_path"),
                    source_url=c.get("source_url"),
                    title=c["title"],
                    category=c.get("category"),
                    language=c.get("language"),
                    score=c["score"],
                    metadata=c.get("metadata", {}),
                )
                for c in chunks
            ]
            reranked = await self.reranker.rerank(query, rerank_chunks, self.settings.rag_final_k)
            chunks = [
                {
                    "chunk_id": str(c.chunk_id),
                    "document_id": str(c.document_id),
                    "content": c.content,
                    "heading_path": c.heading_path,
                    "source_url": c.source_url,
                    "title": c.title,
                    "category": c.category,
                    "language": c.language,
                    "score": c.score,
                    "metadata": c.metadata,
                }
                for c in reranked
            ]
        else:
            chunks = chunks[: self.settings.rag_final_k]

        return chunks

    def _has_sufficient_evidence(self, state: AgentRunState) -> bool:
        """Check if we have enough evidence to answer."""
        if not state.retrieved_chunks:
            return False

        if self.policies.require_approved_sources:
            # All chunks should be from approved sources (enforced by retriever)
            pass

        # Check minimum chunks
        if len(state.retrieved_chunks) < self.policies.min_chunks_for_answer:
            return False

        # Check relevance scores
        max_score = max(c.get("score", 0) for c in state.retrieved_chunks)
        if max_score < self.policies.min_relevance_score:
            return False

        return True

    async def _handle_insufficient_evidence(self, state: AgentRunState) -> AgentOutput:
        """Handle case where we don't have enough evidence."""
        state.consecutive_failures += 1

        # Check if we should escalate
        should_escalate, reason = self.policies.should_escalate(
            state.current_message, state.consecutive_failures
        )
        if should_escalate:
            state.escalation_reason = reason
            return await self._handle_escalation(state)

        # Ask for clarification
        clarification_prompts = {
            "en": "I want to make sure I give you accurate information. Could you clarify what specific aspect you'd like to know about?",
            "hi": "मैं यह सुनिश्चित करना चाहता हूँ कि आपको सही जानकारी दूँ। कृपया बताएं कि आप किस विशेष पहलू के बारे में जानना चाहते हैं?",
            "bn": "আমি নিশ্চিত করতে চাই যে আপনি সঠিক তথ্য পান। অনুগ্রহ করে বলুন আপনি কোন নির্দিষ্ট দিকের barne জানতে চান?",
        }
        prompt = clarification_prompts.get(state.language, clarification_prompts["en"])

        return AgentOutput(
            answer=prompt,
            intent=state.detected_intent or "unsupported_question",
            needs_clarification=True,
            language=state.language,
            confidence=0.0,
        )

    async def _handle_complaint(self, state: AgentRunState) -> AgentOutput:
        """Handle complaint intent."""
        # Create complaint record
        complaint_result = await create_complaint(
            self.db,
            input_data=type(
                "obj",
                (object,),
                {
                    "category": "general",
                    "description": state.current_message,
                    "priority": "normal",
                },
            )(),
            customer_id=state.customer_id,
            conversation_id=state.conversation_id,
        )

        # Acknowledge and offer help
        ack_messages = {
            "en": "I'm sorry to hear about your experience. I've recorded your complaint and our team will review it. Is there anything else I can help with while you wait for our team to follow up?",
            "hi": "आपके अनुभव के बारे में सुनकर दुख हुआ। मैंने आपकी शिकायत दर्ज कर ली है और हमारी टीम इसकी समीक्षा करेगी। जब तक हमारी टीम फॉलोअप करती है, क्या मैं और कुछ मदद कर सकता हूँ?",
            "bn": "আপনার অভিজ্ঞতা শুনে দুঃখ হল। আমি আপনার শিকায়ত রেকর্ড করেছি এবং আমাদের টিম এটি পর্যালোচনা করবে। আমাদের টিম ফলো-আপ করার انتظار ਵਿੱਚ আমি আর কিছু সাহায্য করতে পারি?",
        }
        ack = ack_messages.get(state.language, ack_messages["en"])

        return AgentOutput(
            answer=ack,
            intent="complaint",
            complaint_created=True,
            language=state.language,
            confidence=0.9,
        )

    async def _handle_escalation(self, state: AgentRunState) -> AgentOutput:
        """Handle escalation to human support."""
        # Create handoff
        summary = self.memory.summarize_conversation(state.recent_messages)
        summary += f" | Current issue: {state.current_message[:200]}"

        handoff_result = await create_handoff(
            self.db,
            self.settings,
            input_data=type(
                "obj",
                (object,),
                {"reason": state.escalation_reason or "unsupported_question", "summary": summary},
            )(),
            conversation_id=state.conversation_id,
            customer_id=state.customer_id,
        )

        state.handoff_state = "offered"

        return AgentOutput(
            answer=handoff_result.message,
            intent=state.detected_intent or "human_request",
            handoff_required=True,
            handoff_reason=state.escalation_reason,
            source_ids=[],
            language=state.language,
            confidence=0.0,
        )

    async def _generate_response(self, state: AgentRunState) -> AgentOutput:
        """Generate the final response using LLM with tools."""
        # Build context messages
        system_prompt = self.policies.get_system_prompt(state.language)
        context_messages = self.memory.build_context(
            state.recent_messages,
            state.customer_context,
            state.current_message,
            state.retrieved_chunks,
        )

        # Prepend system prompt
        full_messages = [LLMMessage(role="system", content=system_prompt)] + [
            LLMMessage(role=m["role"], content=m["content"]) for m in context_messages
        ]

        # Call LLM with tools
        response = await self.llm.complete(
            full_messages,
            tools=self.tools,
            temperature=0.3,
            max_tokens=self.policies.max_response_tokens,
        )

        # Process tool calls
        tool_results = []
        if response.tool_calls:
            for tool_call in response.tool_calls:
                result = await self._execute_tool(tool_call, state)
                tool_results.append(result)
                state.tool_calls.append(
                    {
                        "tool": tool_call["function"]["name"],
                        "arguments": tool_call["function"]["arguments"],
                        "result": result,
                    }
                )

            # If tools were called, generate final response with tool results
            if tool_results:
                tool_messages = full_messages + [
                    LLMMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                ]
                for i, (tool_call, result) in enumerate(zip(response.tool_calls, tool_results)):
                    tool_messages.append(
                        LLMMessage(
                            role="tool",
                            content=json.dumps(result),
                            tool_call_id=tool_call["id"],
                        )
                    )

                final_response = await self.llm.complete(
                    tool_messages,
                    temperature=0.3,
                    max_tokens=self.policies.max_response_tokens,
                )
                answer = final_response.content
            else:
                answer = response.content
        else:
            answer = response.content

        # Extract source IDs
        source_ids = [c["chunk_id"] for c in state.retrieved_chunks]

        return AgentOutput(
            answer=answer,
            intent=state.detected_intent or "service_enquiry",
            source_ids=source_ids,
            language=state.language,
            confidence=0.8 if state.retrieved_chunks else 0.3,
        )

    async def _execute_tool(self, tool_call: dict, state: AgentRunState) -> dict:
        """Execute a tool call and return result."""
        tool_name = tool_call["function"]["name"]
        arguments = json.loads(tool_call["function"]["arguments"])

        if tool_name == "search_knowledge_base":
            # Re-retrieve with specific parameters
            # Validate/default optional fields before the tool accesses them.
            input_data = SearchKnowledgeInput.model_validate(arguments)
            result = await search_knowledge_base(self.retriever, input_data)
            # Update state with new chunks
            state.retrieved_chunks = result.chunks
            return {"chunks_found": result.total_found}

        elif tool_name == "collect_lead_information":
            self.lead_data = await collect_lead_information(self.lead_data, type("obj", (object,), arguments)())
            missing = self.lead_data.missing_required()
            return {"collected": self.lead_data.to_dict(), "missing_fields": missing}

        elif tool_name == "save_lead":
            result = await save_lead(
                self.db,
                self.lead_data,
                customer_id=state.customer_id,
                conversation_id=state.conversation_id,
            )
            if result.status == "created":
                self.lead_data = LeadData()  # Reset after saving
            return result.model_dump()

        elif tool_name == "create_complaint":
            result = await create_complaint(
                self.db,
                type("obj", (object,), arguments)(),
                customer_id=state.customer_id,
                conversation_id=state.conversation_id,
            )
            return result.model_dump()

        elif tool_name == "create_handoff":
            result = await create_handoff(
                self.db,
                self.settings,
                type("obj", (object,), arguments)(),
                conversation_id=state.conversation_id,
                customer_id=state.customer_id,
            )
            state.handoff_state = "offered"
            return result.model_dump()

        return {"error": f"Unknown tool: {tool_name}"}


async def create_agent_orchestrator(
    db: AsyncSession,
    settings: Settings,
    llm_provider: LLMProvider | None = None,
) -> AgentOrchestrator:
    """Factory function to create an agent orchestrator."""
    return AgentOrchestrator(db, settings, llm_provider)
