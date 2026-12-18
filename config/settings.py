"""
Configuration Management Module
=================================
Handles all application settings using Pydantic for validation.
Supports environment variables and default values.

Architecture Decision:
- Use Pydantic for type-safe configuration
- Separate environment-specific settings
- Support both .env files and system environment variables
- All paths are absolute to avoid confusion in batch processing
"""

import os
from pathlib import Path
from typing import Optional, List

from pydantic import BaseSettings, Field


class EmbeddingConfig(BaseSettings):
    """Embedding model configuration."""
    
    model_name: str = Field(
        default="all-MiniLM-L6-v2",
        description="HuggingFace model name for Sentence Transformers"
    )
    embedding_dim: int = Field(
        default=384,
        description="Dimension of embedding vectors (all-MiniLM-L6-v2 outputs 384-dim)"
    )
    device: str = Field(
        default="cpu",
        description="Device for embedding: 'cpu', 'cuda', or 'mps' (Apple Silicon)"
    )
    batch_size: int = Field(
        default=32,
        description="Batch size for embedding generation"
    )
    cache_folder: Optional[str] = Field(
        default=None,
        description="HuggingFace models cache directory"
    )
    
    class Config:
        env_prefix = "EMBEDDING_"


class ChunkingConfig(BaseSettings):
    """Text chunking configuration."""
    
    chunk_size: int = Field(
        default=200,
        description="Target chunk size in tokens (must respect embedding model's max_seq_length)"
    )
    chunk_overlap: int = Field(
        default=40,
        description="Overlap between chunks in tokens for context preservation"
    )
    separator: str = Field(
        default="\n\n",
        description="Primary separator for recursive splitting"
    )
    max_chunk_size: int = Field(
        default=512,
        description="Hard limit for chunk size (all-MiniLM-L6-v2 max_seq_length is 384)"
    )
    
    class Config:
        env_prefix = "CHUNKING_"


class ChromaDBConfig(BaseSettings):
    """ChromaDB vector store configuration."""
    
    persist_directory: Path = Field(
        default=Path(__file__).parent.parent / "storage" / "chroma_db",
        description="Local directory for ChromaDB persistence"
    )
    collection_name: str = Field(
        default="enterprise_documents",
        description="Name of ChromaDB collection"
    )
    is_persistent: bool = Field(
        default=True,
        description="Enable persistent storage"
    )
    
    class Config:
        env_prefix = "CHROMADB_"


class DocumentConfig(BaseSettings):
    """Document loading configuration."""
    
    data_directory: Path = Field(
        default=Path(__file__).parent.parent / "data",
        description="Root directory for input documents"
    )
    supported_formats: List[str] = Field(
        default=[".pdf", ".docx", ".txt"],
        description="Supported document formats"
    )
    max_file_size_mb: int = Field(
        default=100,
        description="Maximum file size in MB"
    )
    batch_size: int = Field(
        default=5,
        description="Number of documents to process in one batch"
    )
    
    class Config:
        env_prefix = "DOCUMENTS_"


class LoggingConfig(BaseSettings):
    """Logging configuration."""
    
    log_level: str = Field(
        default="INFO",
        description="Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL"
    )
    log_file: Path = Field(
        default=Path(__file__).parent.parent / "logs" / "pipeline.log",
        description="Path to log file"
    )
    log_format: str = Field(
        default="json",
        description="Log format: 'json' or 'text'"
    )
    enable_console: bool = Field(
        default=True,
        description="Enable console logging"
    )
    
    class Config:
        env_prefix = "LOGGING_"


class PipelineConfig(BaseSettings):
    """Overall pipeline configuration."""
    
    # Sub-configurations
    embedding: EmbeddingConfig = Field(
        default_factory=EmbeddingConfig,
        description="Embedding configuration"
    )
    chunking: ChunkingConfig = Field(
        default_factory=ChunkingConfig,
        description="Chunking configuration"
    )
    chromadb: ChromaDBConfig = Field(
        default_factory=ChromaDBConfig,
        description="ChromaDB configuration"
    )
    documents: DocumentConfig = Field(
        default_factory=DocumentConfig,
        description="Document loading configuration"
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Logging configuration"
    )
    
    # Pipeline behavior
    enable_duplicate_detection: bool = Field(
        default=True,
        description="Enable duplicate chunk detection using hashing"
    )
    enable_incremental_ingestion: bool = Field(
        default=True,
        description="Only ingest new/modified documents"
    )
    skip_existing_embeddings: bool = Field(
        default=True,
        description="Skip re-embedding already processed chunks"
    )
    
    @property
    def chroma_persist_dir(self) -> Path:
        """Get ChromaDB persistence directory, creating it if needed."""
        self.chromadb.persist_directory.mkdir(parents=True, exist_ok=True)
        return self.chromadb.persist_directory
    
    @property
    def data_dir(self) -> Path:
        """Get data directory, creating it if needed."""
        self.documents.data_directory.mkdir(parents=True, exist_ok=True)
        return self.documents.data_directory
    
    @property
    def log_dir(self) -> Path:
        """Get log directory, creating it if needed."""
        self.logging.log_file.parent.mkdir(parents=True, exist_ok=True)
        return self.logging.log_file.parent
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        env_nested_delimiter = "__"


# Global configuration instance
def get_config() -> PipelineConfig:
    """
    Load and return the global pipeline configuration.
    
    This follows a singleton pattern for the application lifecycle.
    Configuration is loaded from:
    1. .env file (highest priority)
    2. System environment variables
    3. Pydantic defaults (lowest priority)
    
    Returns:
        PipelineConfig: Validated configuration object
    """
    return PipelineConfig()


if __name__ == "__main__":
    # Test configuration loading
    config = get_config()
    print("=" * 60)
    print("RAG PIPELINE CONFIGURATION")
    print("=" * 60)
    print(f"\nEmbedding Model: {config.embedding.model_name}")
    print(f"Embedding Dimension: {config.embedding.embedding_dim}")
    print(f"Device: {config.embedding.device}")
    print(f"\nChunk Size: {config.chunking.chunk_size} tokens")
    print(f"Chunk Overlap: {config.chunking.chunk_overlap} tokens")
    print(f"\nData Directory: {config.data_dir}")
    print(f"ChromaDB Directory: {config.chroma_persist_dir}")
    print(f"Log File: {config.logging.log_file}")
    print("\n✓ Configuration loaded successfully!")
