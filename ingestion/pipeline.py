"""
RAG Ingestion Pipeline Orchestrator
====================================
Orchestrates the complete ingestion workflow:
document loading → preprocessing → chunking → embedding → vector storage.

Architecture Decision:
- Pipeline is modular: each stage can fail independently
- Batch processing for efficiency
- Detailed logging and metrics collection
- Support for incremental ingestion and updates
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from config.settings import get_config
from ingestion.chunker import TextChunk, TextChunker
from ingestion.document_loader import DocumentLoader, DocumentNode
from ingestion.embeddings import EmbeddingModel
from ingestion.preprocessor import TextPreprocessor
from ingestion.vector_store import ChromaVectorStore
from utils.document_hash import DocumentMetadataStore, DuplicateChunkDetector
from utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


@dataclass
class PipelineStats:
    """Statistics from pipeline execution."""
    
    start_time: datetime = field(default_factory=datetime.utcnow)
    end_time: Optional[datetime] = None
    
    documents_found: int = 0
    documents_loaded: int = 0
    documents_skipped: int = 0
    
    chunks_created: int = 0
    chunks_deduplicated: int = 0
    chunks_added_to_index: int = 0
    
    total_tokens: int = 0
    embeddings_generated: int = 0
    embeddings_cached: int = 0
    
    errors: List[str] = field(default_factory=list)
    
    @property
    def duration_seconds(self) -> float:
        """Calculate pipeline duration."""
        end = self.end_time or datetime.utcnow()
        return (end - self.start_time).total_seconds()
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate (loaded / found)."""
        if self.documents_found == 0:
            return 0.0
        return (self.documents_loaded / self.documents_found) * 100
    
    def __str__(self) -> str:
        return (
            f"Pipeline Stats:\n"
            f"  Duration: {self.duration_seconds:.2f}s\n"
            f"  Documents: {self.documents_loaded}/{self.documents_found} "
            f"({self.success_rate:.1f}% success)\n"
            f"  Chunks: {self.chunks_created} created, "
            f"{self.chunks_deduplicated} deduplicated, "
            f"{self.chunks_added_to_index} indexed\n"
            f"  Tokens: {self.total_tokens} total\n"
            f"  Embeddings: {self.embeddings_generated} generated, "
            f"{self.embeddings_cached} cached\n"
            f"  Errors: {len(self.errors)}"
        )


class RAGIngestionPipeline:
    """
    Complete ingestion pipeline for RAG system.
    
    Workflow:
    1. Scan data directory for documents
    2. Load each document (PDF, DOCX, TXT)
    3. Check for duplicates using metadata store
    4. Preprocess text (normalize, clean)
    5. Split into chunks with overlap
    6. Remove duplicate chunks
    7. Generate embeddings
    8. Store in ChromaDB with metadata
    9. Update metadata store
    
    Key features:
    - Incremental ingestion (skip unchanged documents)
    - Duplicate detection (content-based)
    - Batch processing (efficiency)
    - Comprehensive logging
    - Error handling and recovery
    """
    
    def __init__(self, config=None):
        """
        Initialize pipeline with all components.
        
        Args:
            config: PipelineConfig instance
        """
        self.config = config or get_config()
        
        # Initialize logging
        setup_logging(self.config)
        
        logger.info("initializing_pipeline")
        
        # Initialize components
        self.loader = DocumentLoader(self.config)
        self.preprocessor = TextPreprocessor()
        self.chunker = TextChunker(self.config)
        self.embeddings_model = EmbeddingModel(self.config)
        self.vector_store = ChromaVectorStore(self.config)
        
        # Initialize tracking
        self.metadata_store = DocumentMetadataStore()
        self.duplicate_detector = DuplicateChunkDetector()
        
        # Statistics
        self.stats = PipelineStats()
        
        logger.info("pipeline_initialized")
    
    def ingest_documents(
        self,
        documents_path: Optional[Path] = None,
        incremental: bool = True,
        batch_size: Optional[int] = None
    ) -> PipelineStats:
        """
        Ingest documents from directory.
        
        Main entry point for the pipeline.
        
        Args:
            documents_path: Path to documents directory
            incremental: Only process changed documents
            batch_size: Number of documents per batch
            
        Returns:
            PipelineStats with execution details
        """
        if documents_path is None:
            documents_path = self.config.data_dir
        
        if batch_size is None:
            batch_size = self.config.documents.batch_size
        
        logger.info(
            "pipeline_start",
            path=str(documents_path),
            incremental=incremental,
            batch_size=batch_size
        )
        
        self.stats = PipelineStats()
        
        try:
            # Step 1: Scan directory
            all_docs = self.loader.load_documents_from_directory(documents_path)
            self.stats.documents_found = len(all_docs)
            
            if not all_docs:
                logger.warning("no_documents_found", path=str(documents_path))
                self.stats.end_time = datetime.utcnow()
                return self.stats
            
            # Step 2: Filter by change status (incremental mode)
            if incremental and self.config.enable_incremental_ingestion:
                docs_to_process = []
                for doc in all_docs:
                    if self.metadata_store.has_document_changed(doc.source_path):
                        docs_to_process.append(doc)
                    else:
                        logger.debug("document_unchanged", source=doc.source)
                        self.stats.documents_skipped += 1
                
                logger.info(
                    "incremental_filtering",
                    total=self.stats.documents_found,
                    to_process=len(docs_to_process),
                    skipped=self.stats.documents_skipped
                )
            else:
                docs_to_process = all_docs
            
            # Step 3: Process documents in batches
            for batch_start in range(0, len(docs_to_process), batch_size):
                batch = docs_to_process[batch_start:batch_start + batch_size]
                self._process_batch(batch)
            
            # Step 4: Finalize
            self.stats.end_time = datetime.utcnow()
            
            logger.info(
                "pipeline_complete",
                documents_loaded=self.stats.documents_loaded,
                chunks_indexed=self.stats.chunks_added_to_index,
                total_tokens=self.stats.total_tokens,
                duration_s=self.stats.duration_seconds
            )
            
        except Exception as e:
            self.stats.end_time = datetime.utcnow()
            error_msg = f"Pipeline failed: {str(e)}"
            logger.error("pipeline_failed", error=str(e))
            self.stats.errors.append(error_msg)
        
        return self.stats
    
    def _process_batch(self, documents: List[DocumentNode]) -> None:
        """
        Process a batch of documents.
        
        Args:
            documents: List of DocumentNode objects
        """
        logger.info("processing_batch", count=len(documents))
        
        all_chunks = []
        all_embeddings = []
        
        for doc_index, doc in enumerate(documents):
            try:
                # Preprocess
                cleaned_text, prep_stats = self.preprocessor.preprocess(doc.content)
                logger.debug(
                    "document_preprocessed",
                    source=doc.source,
                    original_len=prep_stats.original_length,
                    cleaned_len=prep_stats.cleaned_length
                )
                
                # Chunk
                chunks = self.chunker.chunk_text(
                    cleaned_text,
                    doc.source,
                    doc.source_path,
                    doc_index=doc_index
                )
                
                # Dedup chunks (by content)
                chunks_to_embed = []
                for chunk in chunks:
                    if self.config.enable_duplicate_detection:
                        if self.duplicate_detector.is_duplicate(chunk.content):
                            logger.debug("duplicate_chunk_skipped", id=chunk.chunk_id)
                            self.stats.chunks_deduplicated += 1
                            continue
                    
                    chunks_to_embed.append(chunk)
                
                self.stats.chunks_created += len(chunks)
                
                # Generate embeddings
                chunk_texts = [c.content for c in chunks_to_embed]
                embeddings_results = self.embeddings_model.embed_texts(chunk_texts)
                
                embeddings = [er.embedding for er in embeddings_results]
                self.stats.embeddings_generated += len(embeddings)
                self.stats.total_tokens += sum(c.token_count for c in chunks_to_embed)
                
                # Collect for batch storage
                all_chunks.extend(chunks_to_embed)
                all_embeddings.extend(embeddings)
                
                # Update metadata
                self.metadata_store.record_document(
                    doc.source_path,
                    chunks_count=len(chunks),
                    metadata={"preprocessed_tokens": sum(c.token_count for c in chunks)}
                )
                
                self.stats.documents_loaded += 1
                
                logger.info(
                    "document_processed",
                    source=doc.source,
                    chunks=len(chunks),
                    tokens=sum(c.token_count for c in chunks)
                )
                
            except Exception as e:
                error_msg = f"Failed to process {doc.source}: {str(e)}"
                logger.error("document_processing_failed", source=doc.source, error=str(e))
                self.stats.errors.append(error_msg)
                continue
        
        # Store all chunks in one batch
        if all_chunks:
            added = self.vector_store.add_chunks(all_chunks, all_embeddings)
            self.stats.chunks_added_to_index += added
            logger.info("batch_stored_in_chromadb", chunks_added=added)
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the current index.
        
        Returns:
            Dict with index statistics
        """
        return self.vector_store.get_collection_stats()
    
    def search(
        self,
        query_text: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search the index with a query.
        
        Args:
            query_text: Query text
            top_k: Number of results to return
            
        Returns:
            List of matching chunks with scores
        """
        logger.info("search_query", query_len=len(query_text), top_k=top_k)
        
        try:
            # Embed query
            query_result = self.embeddings_model.embed_single(query_text)
            
            # Search
            results = self.vector_store.search(query_result.embedding, top_k=top_k)
            
            logger.info("search_complete", results_count=len(results))
            return results
            
        except Exception as e:
            logger.error("search_failed", query=query_text[:50], error=str(e))
            return []


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("RAG INGESTION PIPELINE TEST")
    print("=" * 60 + "\n")
    
    # Initialize pipeline
    pipeline = RAGIngestionPipeline()
    
    print("✓ Pipeline initialized")
    print(f"  Data directory: {pipeline.config.data_dir}")
    print(f"  ChromaDB directory: {pipeline.config.chroma_persist_dir}\n")
    
    # Ingest documents
    print("Starting ingestion...")
    stats = pipeline.ingest_documents()
    
    print("\n" + str(stats))
    
    # Get index stats
    index_stats = pipeline.get_index_stats()
    print(f"\nIndex Statistics: {index_stats}")
