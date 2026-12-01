"""Text chunking for RAG ingestion."""

import re
from dataclasses import dataclass
from typing import Any

import tiktoken


@dataclass
class Chunk:
    """A text chunk with metadata."""

    content: str
    chunk_index: int
    heading_path: str | None = None
    token_count: int = 0
    content_hash: str = ""
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if not self.content_hash:
            import hashlib

            self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]


class TextChunker:
    """Split text into chunks respecting semantic boundaries."""

    def __init__(
        self,
        chunk_size: int = 700,
        chunk_overlap: int = 100,
        encoding_name: str = "cl100k_base",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def split_text(self, text: str, heading_path: str | None = None) -> list[Chunk]:
        """Split text into chunks, preserving heading structure where possible."""
        # First, split by headings to preserve semantic structure
        sections = self._split_by_headings(text)

        chunks = []
        chunk_index = 0

        for section_heading, section_content in sections:
            # Combine heading with content for context
            full_content = f"{section_heading}\n{section_content}".strip() if section_heading else section_content

            # If section is small enough, keep as one chunk
            if self.count_tokens(full_content) <= self.chunk_size:
                chunks.append(
                    Chunk(
                        content=full_content,
                        chunk_index=chunk_index,
                        heading_path=section_heading or heading_path,
                        token_count=self.count_tokens(full_content),
                    )
                )
                chunk_index += 1
            else:
                # Split large section into overlapping chunks
                sub_chunks = self._split_large_section(full_content, section_heading or heading_path)
                for sub_chunk in sub_chunks:
                    sub_chunk.chunk_index = chunk_index
                    chunks.append(sub_chunk)
                    chunk_index += 1

        return chunks

    def _split_by_headings(self, text: str) -> list[tuple[str | None, str]]:
        """Split text by markdown headings (##, ###, etc.)."""
        # Pattern to match markdown headings
        heading_pattern = r"^(#{1,6})\s+(.+)$"

        lines = text.split("\n")
        sections = []
        current_heading = None
        current_content = []

        for line in lines:
            match = re.match(heading_pattern, line, re.MULTILINE)
            if match:
                # Save previous section
                if current_content:
                    sections.append((current_heading, "\n".join(current_content).strip()))
                # Start new section
                current_heading = match.group(2).strip()
                current_content = [line]
            else:
                current_content.append(line)

        # Don't forget the last section
        if current_content:
            sections.append((current_heading, "\n".join(current_content).strip()))

        # If no headings found, return whole text as one section
        if len(sections) == 1 and sections[0][0] is None:
            return [(None, text)]

        return sections

    def _split_large_section(
        self, text: str, heading_path: str | None
    ) -> list[Chunk]:
        """Split a large section into overlapping token-based chunks."""
        tokens = self.encoding.encode(text)
        chunks = []

        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)

            chunks.append(
                Chunk(
                    content=chunk_text,
                    chunk_index=0,  # Will be set by caller
                    heading_path=heading_path,
                    token_count=len(chunk_tokens),
                )
            )

            if end == len(tokens):
                break
            start = end - self.chunk_overlap

        return chunks


def chunk_faq(text: str, chunk_size: int = 700, chunk_overlap: int = 100) -> list[Chunk]:
    """Special handling for FAQ: keep Q&A pairs together."""
    # Simple FAQ splitter - looks for Q: and A: patterns
    qa_pattern = r"(?:^|\n)(?:Q|Question)[:]\s*(.+?)(?:\n(?:A|Answer)[:]\s*(.+?))?(?=\n(?:Q|Question)[:]|\Z)"

    matches = list(re.finditer(qa_pattern, text, re.DOTALL | re.IGNORECASE))
    if not matches:
        # Fall back to regular chunking
        chunker = TextChunker(chunk_size, chunk_overlap)
        return chunker.split_text(text)

    chunks = []
    chunker = TextChunker(chunk_size, chunk_overlap)
    chunk_index = 0

    for match in matches:
        question = match.group(1).strip()
        answer = match.group(2).strip() if match.group(2) else ""
        qa_text = f"Q: {question}\nA: {answer}"

        if chunker.count_tokens(qa_text) <= chunk_size:
            chunks.append(
                Chunk(
                    content=qa_text,
                    chunk_index=chunk_index,
                    heading_path="FAQ",
                    token_count=chunker.count_tokens(qa_text),
                )
            )
        else:
            # Split large Q&A
            sub_chunks = chunker._split_large_section(qa_text, "FAQ")
            for sc in sub_chunks:
                sc.chunk_index = chunk_index
                chunks.append(sc)
        chunk_index += 1

    return chunks