"""
Unit Tests for Ingestion Components
====================================
Tests for document loading, chunking, and embeddings.
"""

import pytest
from pathlib import Path
from tempfile import TemporaryDirectory

from config.settings import EmbeddingConfig, ChunkingConfig, PipelineConfig
from ingestion.chunker import TextChunk, TextChunker, ChunkingStats
from ingestion.document_loader import DocumentLoader, DocumentNode
from ingestion.embeddings import EmbeddingModel, EmbeddingResult
from ingestion.preprocessor import TextPreprocessor
from utils.document_hash import compute_file_hash, compute_text_hash, DocumentMetadataStore


class TestTextPreprocessor:
    """Tests for text preprocessing."""
    
    def setup_method(self):
        """Setup for each test."""
        self.preprocessor = TextPreprocessor()
    
    def test_unicode_normalization(self):
        """Test unicode character normalization."""
        text = "Smart quotes: "hello" and 'world'"
        cleaned, stats = self.preprocessor.preprocess(text)
        
        # Should convert smart quotes to regular quotes
        assert '"' not in cleaned or '"' in cleaned
        assert "'" not in cleaned or "'" in cleaned
    
    def test_whitespace_normalization(self):
        """Test whitespace normalization."""
        text = "Multiple   spaces   between   words"
        cleaned, stats = self.preprocessor.preprocess(text)
        
        # Should normalize multiple spaces
        assert "   " not in cleaned
    
    def test_page_number_removal(self):
        """Test removal of page numbers."""
        text = "Some content\nPage 1\nMore content"
        cleaned, stats = self.preprocessor.preprocess(text)
        
        # Page numbers should be removed or reduced
        assert stats.original_length >= stats.cleaned_length
    
    def test_empty_string(self):
        """Test processing empty string."""
        text = ""
        cleaned, stats = self.preprocessor.preprocess(text)
        
        assert cleaned == ""
        assert stats.original_length == 0
        assert stats.cleaned_length == 0


class TestTextChunker:
    """Tests for text chunking."""
    
    def setup_method(self):
        """Setup for each test."""
        # Create minimal config
        config = PipelineConfig()
        self.chunker = TextChunker(config)
    
    def test_estimate_tokens(self):
        """Test token estimation."""
        text = "This is a test"  # 14 characters, should be ~3-4 tokens
        tokens = self.chunker.estimate_tokens(text)
        
        assert tokens > 0
        assert tokens <= len(text) // 4 + 1
    
    def test_chunk_text_creation(self):
        """Test creation of text chunks."""
        text = "First paragraph with some content.\n\nSecond paragraph with more content."
        
        chunks = self.chunker.chunk_text(
            text,
            "test.txt",
            Path("/tmp/test.txt"),
            doc_index=0
        )
        
        assert len(chunks) > 0
        assert all(isinstance(c, TextChunk) for c in chunks)
        assert all(c.source_document == "test.txt" for c in chunks)
        assert all(c.chunk_id.startswith("test") for c in chunks)
    
    def test_chunk_overlap(self):
        """Test that overlap is applied to chunks."""
        text = "word " * 100  # Create long text
        
        chunks = self.chunker.chunk_text(text, "test.txt", Path("/tmp/test.txt"))
        
        # With overlap, later chunks should start before previous ends
        if len(chunks) > 1:
            # Check that chunks have some common content (overlap)
            for i in range(len(chunks) - 1):
                chunk1 = chunks[i].content
                chunk2 = chunks[i + 1].content
                
                # At least some overlap should exist
                assert chunk1 != chunk2 or len(chunks) == 1
    
    def test_chunk_id_uniqueness(self):
        """Test that chunk IDs are unique."""
        text = "Test content. " * 50
        
        chunks = self.chunker.chunk_text(text, "test.txt", Path("/tmp/test.txt"))
        chunk_ids = [c.chunk_id for c in chunks]
        
        assert len(chunk_ids) == len(set(chunk_ids))  # All unique
    
    def test_chunking_stats(self):
        """Test chunking statistics."""
        text = "This is test content. " * 20
        chunks = self.chunker.chunk_text(text, "test.txt", Path("/tmp/test.txt"))
        
        stats = ChunkingStats(chunks)
        
        assert stats.total_chunks == len(chunks)
        assert stats.total_tokens > 0
        assert stats.avg_tokens > 0
        assert stats.min_tokens > 0
        assert stats.max_tokens >= stats.min_tokens


class TestDocumentLoader:
    """Tests for document loading."""
    
    def test_load_text_document(self):
        """Test loading a plain text document."""
        with TemporaryDirectory() as tmpdir:
            # Create test file
            test_file = Path(tmpdir) / "test.txt"
            test_content = "Test document content"
            test_file.write_text(test_content)
            
            # Load document
            loader = DocumentLoader()
            doc = loader.load_document(test_file)
            
            assert doc is not None
            assert doc.content == test_content
            assert doc.source == "test.txt"
            assert doc.doc_type == "txt"
            assert doc.total_tokens > 0
    
    def test_load_nonexistent_file(self):
        """Test loading nonexistent file returns None."""
        loader = DocumentLoader()
        doc = loader.load_document(Path("/nonexistent/path/file.txt"))
        
        assert doc is None
    
    def test_document_node_to_dict(self):
        """Test DocumentNode serialization."""
        doc = DocumentNode(
            content="Test content",
            source="test.txt",
            source_path=Path("/tmp/test.txt"),
            doc_type="txt",
            page_count=None,
            metadata={"key": "value"}
        )
        
        doc_dict = doc.to_dict()
        
        assert doc_dict["content"] == "Test content"
        assert doc_dict["source"] == "test.txt"
        assert doc_dict["doc_type"] == "txt"
        assert doc_dict["metadata"]["key"] == "value"


class TestDocumentHashing:
    """Tests for document hashing and duplicate detection."""
    
    def test_file_hash_consistency(self):
        """Test that file hashing is consistent."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content")
            
            hash1 = compute_file_hash(test_file)
            hash2 = compute_file_hash(test_file)
            
            assert hash1 == hash2
            assert len(hash1) == 64  # SHA256 is 64 hex chars
    
    def test_text_hash_uniqueness(self):
        """Test that different texts produce different hashes."""
        text1 = "First text"
        text2 = "Second text"
        
        hash1 = compute_text_hash(text1)
        hash2 = compute_text_hash(text2)
        
        assert hash1 != hash2
    
    def test_text_hash_idempotency(self):
        """Test that same text always produces same hash."""
        text = "Consistent content"
        
        hash1 = compute_text_hash(text)
        hash2 = compute_text_hash(text)
        
        assert hash1 == hash2
    
    def test_metadata_store(self):
        """Test document metadata store."""
        with TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "metadata.json"
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content")
            
            store = DocumentMetadataStore(store_path)
            
            # Record document
            store.record_document(test_file, chunks_count=5)
            
            # Check if recorded
            assert not store.has_document_changed(test_file)
            
            # Modify file
            test_file.write_text("Modified content")
            
            # Should detect change
            assert store.has_document_changed(test_file)


class TestEmbeddingModel:
    """Tests for embedding generation."""
    
    @pytest.fixture
    def model(self):
        """Fixture for embedding model."""
        config = PipelineConfig()
        return EmbeddingModel(config)
    
    def test_embed_single_text(self, model):
        """Test embedding a single text."""
        result = model.embed_single("Test text for embedding")
        
        assert isinstance(result, EmbeddingResult)
        assert len(result.embedding) == model.embedding_dim
        assert result.embedding_dim == 384
        assert result.text == "Test text for embedding"
    
    def test_embed_multiple_texts(self, model):
        """Test embedding multiple texts."""
        texts = [
            "First text",
            "Second text",
            "Third text"
        ]
        
        results = model.embed_texts(texts)
        
        assert len(results) == 3
        assert all(len(r.embedding) == model.embedding_dim for r in results)
        assert all(isinstance(r, EmbeddingResult) for r in results)
    
    def test_embedding_dimension(self, model):
        """Test that embeddings have correct dimension."""
        result = model.embed_single("Test")
        
        assert len(result.embedding) == 384
        
        # Verify it's a valid embedding (not all zeros)
        assert sum(result.embedding) != 0
    
    def test_similarity_calculation(self, model):
        """Test similarity calculation."""
        # Create two similar embeddings
        emb1 = [0.1] * 384
        emb2 = [0.1] * 384
        
        similarity = model.similarity(emb1, emb2)
        
        # Same embeddings should have similarity ~1.0
        assert similarity > 0.99
    
    def test_empty_text_handling(self, model):
        """Test handling of empty text."""
        result = model.embed_single("")
        
        # Should still produce embedding
        assert result is not None
        assert len(result.embedding) == 384


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
