"""
Text Chunking Module
====================
Splits documents into semantic chunks with configurable size and overlap.

Architecture Decision:
- Use recursive splitting to preserve semantic boundaries
- Chunk size: 200 tokens (compatible with all-MiniLM-L6-v2)
- Overlap: 40 tokens (preserves context between chunks)
- Track source document and position for retrieval context
- Prioritize sentence boundaries over token boundaries
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from config.settings import get_config
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TextChunk:
    """
    Represents a chunk of text with metadata.
    
    Attributes:
        content: The chunk text
        chunk_id: Unique identifier for the chunk
        source_document: Original document filename
        source_path: Path to original document
        chunk_index: Position in document (0-based)
        start_char: Character offset in original document
        end_char: Character offset in original document
        token_count: Approximate token count
        metadata: Additional metadata for context
    """
    
    content: str
    chunk_id: str
    source_document: str
    source_path: str
    chunk_index: int
    start_char: int
    end_char: int
    token_count: int
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "content": self.content,
            "chunk_id": self.chunk_id,
            "source_document": self.source_document,
            "source_path": str(self.source_path),
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "token_count": self.token_count,
            "metadata": self.metadata
        }
    
    def __repr__(self) -> str:
        return (
            f"TextChunk(id={self.chunk_id}, doc={self.source_document}, "
            f"index={self.chunk_index}, tokens={self.token_count})"
        )


class TextChunker:
    """
    Splits text into semantic chunks with configurable parameters.
    
    Chunking strategy (recursive):
    1. First try to split on paragraphs (double newlines)
    2. If chunks too large, split on sentences
    3. If still too large, split on words
    4. Apply overlap to preserve context
    
    Token counting:
    - Use simple heuristic: 1 token ≈ 4 characters
    - For precise token counting, use an actual tokenizer
    
    Design principles:
    - Preserve semantic boundaries (sentences > words)
    - Maintain context with overlap
    - Track position in original document
    - Generate unique chunk IDs for retrieval
    """
    
    # Sentence boundaries (various end markers)
    SENTENCE_END = re.compile(r'[.!?;:]+(?:\s+|$)')
    
    # Paragraph boundaries
    PARAGRAPH_SEP = "\n\n"
    
    def __init__(self, config=None):
        """
        Initialize chunker with configuration.
        
        Args:
            config: PipelineConfig instance. If None, uses get_config()
        """
        self.config = config or get_config()
        self.chunk_size = self.config.chunking.chunk_size
        self.chunk_overlap = self.config.chunking.chunk_overlap
        self.separator = self.config.chunking.separator
        self.max_chunk_size = self.config.chunking.max_chunk_size
        
        # Validate parameters
        if self.chunk_size > self.max_chunk_size:
            logger.warning(
                "chunk_size_exceeds_max",
                chunk_size=self.chunk_size,
                max_size=self.max_chunk_size
            )
        
        if self.chunk_overlap >= self.chunk_size:
            logger.warning(
                "overlap_too_large",
                overlap=self.chunk_overlap,
                chunk_size=self.chunk_size
            )
        
        logger.info(
            "chunker_initialized",
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
            max_chunk_size=self.max_chunk_size
        )
    
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Estimate token count using simple heuristic.
        
        Heuristic: 1 token ≈ 4 characters (average for English)
        This is reasonably accurate for general text.
        
        For precise counting with specific tokenizers:
        - GPT models: use tiktoken
        - BERT models: use AutoTokenizer from transformers
        - Sentence-Transformers: use model.tokenize()
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated token count
        """
        return max(1, len(text) // 4)
    
    def chunk_text(
        self,
        text: str,
        source_document: str,
        source_path: str,
        doc_index: int = 0
    ) -> List[TextChunk]:
        """
        Split text into chunks with overlap.
        
        Main entry point for chunking. Implements recursive splitting
        with overlap preservation.
        
        Args:
            text: Text to chunk
            source_document: Source document filename
            source_path: Source document path
            doc_index: Document index in batch (for unique IDs)
            
        Returns:
            List of TextChunk objects
        """
        logger.info(
            "chunking_started",
            document=source_document,
            text_length=len(text)
        )
        
        # Initial split by paragraphs
        chunks_text = self._split_by_separator(text, self.PARAGRAPH_SEP)
        
        # Further split if needed to respect chunk size
        final_chunks_text = []
        for chunk in chunks_text:
            if self.estimate_tokens(chunk) <= self.chunk_size:
                final_chunks_text.append(chunk)
            else:
                # Recursively split on sentences
                sub_chunks = self._split_by_sentences(chunk)
                for sub_chunk in sub_chunks:
                    if self.estimate_tokens(sub_chunk) <= self.chunk_size:
                        final_chunks_text.append(sub_chunk)
                    else:
                        # Last resort: split on words
                        word_chunks = self._split_by_words(sub_chunk)
                        final_chunks_text.extend(word_chunks)
        
        # Apply overlap and create TextChunk objects
        chunks_with_overlap = self._apply_overlap(final_chunks_text)
        
        # Create TextChunk objects with metadata
        text_chunks = []
        char_offset = 0
        
        for chunk_index, chunk_text in enumerate(chunks_with_overlap):
            # Find position in original text (approximate)
            start_char = text.find(chunk_text)
            if start_char == -1:
                start_char = char_offset
            end_char = start_char + len(chunk_text)
            char_offset = end_char
            
            chunk_id = f"{source_document.replace('.', '_')}_chunk_{doc_index}_{chunk_index}"
            
            chunk = TextChunk(
                content=chunk_text,
                chunk_id=chunk_id,
                source_document=source_document,
                source_path=str(source_path),
                chunk_index=chunk_index,
                start_char=start_char,
                end_char=end_char,
                token_count=self.estimate_tokens(chunk_text),
                metadata={
                    "chunk_strategy": "recursive_separator",
                    "separator_used": self.PARAGRAPH_SEP
                }
            )
            text_chunks.append(chunk)
        
        logger.info(
            "chunking_completed",
            document=source_document,
            chunks_created=len(text_chunks),
            avg_tokens=sum(c.token_count for c in text_chunks) // len(text_chunks) if text_chunks else 0
        )
        
        return text_chunks
    
    @staticmethod
    def _split_by_separator(text: str, separator: str) -> List[str]:
        """
        Split text by a string separator.
        
        Args:
            text: Text to split
            separator: Separator string (e.g., "\n\n" for paragraphs)
            
        Returns:
            List of text chunks
        """
        if separator not in text:
            return [text]
        
        return [chunk for chunk in text.split(separator) if chunk.strip()]
    
    def _split_by_sentences(self, text: str) -> List[str]:
        """
        Split text by sentence boundaries.
        
        Uses regex to find sentence endings (.!?;:)
        
        Args:
            text: Text to split
            
        Returns:
            List of sentence chunks
        """
        # Find all sentence boundaries
        sentences = []
        last_end = 0
        
        for match in self.SENTENCE_END.finditer(text):
            sentence = text[last_end:match.end()].strip()
            if sentence:
                sentences.append(sentence)
            last_end = match.end()
        
        # Add remaining text
        if last_end < len(text):
            remaining = text[last_end:].strip()
            if remaining:
                sentences.append(remaining)
        
        return sentences if sentences else [text]
    
    def _split_by_words(self, text: str, max_words: Optional[int] = None) -> List[str]:
        """
        Split text by words (last resort).
        
        Args:
            text: Text to split
            max_words: Maximum words per chunk (default: chunk_size in words)
            
        Returns:
            List of word-based chunks
        """
        if max_words is None:
            # Estimate words from token count: tokens * 1.3 ≈ words
            max_words = int(self.chunk_size * 1.3)
        
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), max_words):
            chunk = " ".join(words[i:i + max_words])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks if chunks else [text]
    
    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """
        Apply overlap between chunks.
        
        Overlap helps preserve context between chunks.
        Each chunk starts with the end of the previous chunk.
        
        Args:
            chunks: List of chunks
            
        Returns:
            List of chunks with overlap applied
        """
        if len(chunks) <= 1:
            return chunks
        
        # Convert to tokens for overlap calculation
        chunk_tokens = [self.estimate_tokens(c) for c in chunks]
        overlap_tokens = self.chunk_overlap
        
        overlapped = [chunks[0]]  # Keep first chunk as-is
        
        for i in range(1, len(chunks)):
            prev_chunk = overlapped[-1]
            current_chunk = chunks[i]
            
            # Calculate how many tokens of overlap
            overlap_text = self._get_overlap_text(prev_chunk, overlap_tokens)
            
            # Prepend overlap to current chunk
            combined = overlap_text + " " + current_chunk
            overlapped.append(combined.strip())
        
        return overlapped
    
    @staticmethod
    def _get_overlap_text(text: str, overlap_tokens: int) -> str:
        """
        Extract last N tokens from text for overlap.
        
        Args:
            text: Text to extract overlap from
            overlap_tokens: Number of tokens for overlap
            
        Returns:
            Tail of text representing overlap
        """
        # Tokens to characters conversion
        overlap_chars = overlap_tokens * 4
        
        if len(text) <= overlap_chars:
            return text
        
        return text[-overlap_chars:]


class ChunkingStats:
    """Statistics about chunking operation."""
    
    def __init__(self, chunks: List[TextChunk]):
        """
        Initialize with chunks.
        
        Args:
            chunks: List of chunks to analyze
        """
        self.chunks = chunks
        self.total_chunks = len(chunks)
        self.total_tokens = sum(c.token_count for c in chunks)
        self.min_tokens = min((c.token_count for c in chunks), default=0)
        self.max_tokens = max((c.token_count for c in chunks), default=0)
        self.avg_tokens = self.total_tokens // self.total_chunks if self.total_chunks else 0
    
    def __str__(self) -> str:
        return (
            f"ChunkingStats(chunks={self.total_chunks}, "
            f"total_tokens={self.total_tokens}, "
            f"avg_tokens={self.avg_tokens}, "
            f"min={self.min_tokens}, max={self.max_tokens})"
        )


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TEXT CHUNKER TEST")
    print("=" * 60 + "\n")
    
    chunker = TextChunker()
    
    # Test text
    test_text = """
Paragraph 1: Azure security best practices are essential for enterprise deployments.
Organizations should implement proper access controls and monitoring. Virtual Networks 
provide network isolation for resources.

Paragraph 2: Network Security Groups allow fine-grained control over traffic. 
Each rule specifies source, destination, protocol, and action. Administrators can 
update rules without downtime.

Paragraph 3: Private Endpoints provide private connectivity to Azure services.
They eliminate exposure to the public internet. This is critical for sensitive workloads.
Organizations can restrict access using Network Security Groups.
"""
    
    chunks = chunker.chunk_text(
        test_text,
        "enterprise_policy.txt",
        "/data/enterprise_policy.txt"
    )
    
    stats = ChunkingStats(chunks)
    print(f"Statistics: {stats}\n")
    
    for chunk in chunks:
        print(f"{chunk}")
        print(f"  Tokens: {chunk.token_count}")
        print(f"  Chars: {chunk.end_char - chunk.start_char}")
        print(f"  Content preview: {chunk.content[:60]}...\n")
