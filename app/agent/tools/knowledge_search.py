"""Knowledge base search tool for the agent."""

from pydantic import BaseModel, Field
from typing import Any

from app.rag.retriever import KnowledgeRetriever, RetrievedChunk


class SearchKnowledgeInput(BaseModel):
    """Input for knowledge base search."""

    query: str = Field(..., description="The search query")
    category: str | None = Field(default=None, description="Optional category filter")
    language: str | None = Field(default=None, description="Optional language filter")
    source_type: str | None = Field(default=None, description="Optional source type filter")


class SearchKnowledgeOutput(BaseModel):
    """Output from knowledge base search."""

    chunks: list[dict[str, Any]] = Field(default_factory=list)
    total_found: int = 0


async def search_knowledge_base(
    retriever: KnowledgeRetriever,
    input_data: SearchKnowledgeInput,
) -> SearchKnowledgeOutput:
    """Search the knowledge base for relevant information."""
    chunks = await retriever.retrieve(
        query=input_data.query,
        category=input_data.category,
        language=input_data.language,
        source_type=input_data.source_type,
    )

    # Convert to serializable format
    chunk_data = []
    for chunk in chunks:
        chunk_data.append(
            {
                "chunk_id": str(chunk.chunk_id),
                "document_id": str(chunk.document_id),
                "content": chunk.content,
                "heading_path": chunk.heading_path,
                "source_url": chunk.source_url,
                "title": chunk.title,
                "category": chunk.category,
                "language": chunk.language,
                "score": chunk.score,
                "metadata": chunk.metadata,
            }
        )

    return SearchKnowledgeOutput(chunks=chunk_data, total_found=len(chunk_data))


# Tool definition for LLM function calling
SEARCH_KNOWLEDGE_TOOL = {
    "name": "search_knowledge_base",
    "description": "Search the company knowledge base for information about services, policies, pricing, processes, FAQs, and other approved content. Use this tool whenever you need to answer a question about Web Idea Solution's offerings, policies, or company information.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query. Be specific and include relevant keywords.",
            },
            "category": {
                "type": "string",
                "description": "Optional category filter (e.g., 'services', 'pricing', 'faq', 'processes', 'policies').",
            },
            "language": {
                "type": "string",
                "description": "Optional language filter (e.g., 'en', 'hi', 'bn').",
            },
            "source_type": {
                "type": "string",
                "description": "Optional source type filter (e.g., 'website', 'faq', 'document').",
            },
        },
        "required": ["query"],
    },
}