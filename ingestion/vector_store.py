"""
Vector Store Module
===================
Manages ChromaDB for storing embeddings and metadata.

Architecture Decision:
- Use ChromaDB for local vector database
- Persistent storage in storage/chroma_db/
- Store embeddings, text, metadata, and unique IDs
- Support incremental updates
- Provide query/search interface

ChromaDB Benefits:
- Pure Python, no external databases needed
- SQL+Vector query language
- Automatic persistence
- In-memory and persistent modes
- Perfect for local development
"""

from typing import List, Optional, Dict, Any

import chromadb
from chromadb.config import Settings

from config.settings import get_config
from ingestion.chunker import TextChunk
from utils.logger import get_logger

logger = get_logger(__name__)


class ChromaVectorStore:
    """
    Vector store using ChromaDB.
    
    Stores:
    - Embeddings (384-dimensional vectors)
    - Original text
    - Chunk metadata (source, position, etc.)
    - Document-level metadata
    
    Provides:
    - Add/update/delete operations
    - Similarity search
    - Metadata filtering
    """
    
    def __init__(self, config=None):
        """
        Initialize ChromaDB vector store.
        
        Args:
            config: PipelineConfig instance. If None, uses get_config()
        """
        self.config = config or get_config()
        
        logger.info(
            "initializing_chromadb",
            persist_dir=str(self.config.chroma_persist_dir)
        )
        
        # Create persistent ChromaDB client (older API uses Client with Settings)
        settings = Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=str(self.config.chroma_persist_dir),
            anonymized_telemetry=False
        )
        self.client = chromadb.Client(settings)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.config.chromadb.collection_name,
            metadata={"hnsw:space": "cosine"}  # Cosine distance for embeddings
        )
        
        logger.info(
            "chromadb_initialized",
            collection=self.config.chromadb.collection_name,
            persist_dir=str(self.config.chroma_persist_dir)
        )
    
    def add_chunks(
        self,
        chunks: List[TextChunk],
        embeddings: List[List[float]],
        skip_duplicates: bool = True
    ) -> int:
        """
        Add chunks with their embeddings to ChromaDB.
        
        Args:
            chunks: List of TextChunk objects
            embeddings: List of embedding vectors (must match chunks length)
            skip_duplicates: Skip chunks that already exist
            
        Returns:
            Number of chunks added
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks and embeddings length mismatch: "
                f"{len(chunks)} vs {len(embeddings)}"
            )
        
        if not chunks:
            logger.info("add_chunks_empty", skipped=True)
            return 0
        
        logger.info(
            "adding_chunks",
            count=len(chunks),
            skip_duplicates=skip_duplicates
        )
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        embeddings_list = []
        metadatas = []
        
        existing_ids = set(self.collection.get(include=[])["ids"]) if skip_duplicates else set()
        
        added_count = 0
        
        for chunk, embedding in zip(chunks, embeddings):
            if skip_duplicates and chunk.chunk_id in existing_ids:
                logger.debug(
                    "chunk_already_exists",
                    chunk_id=chunk.chunk_id
                )
                continue
            
            ids.append(chunk.chunk_id)
            documents.append(chunk.content)
            embeddings_list.append(embedding)
            
            # Metadata for filtering and context
            metadata = {
                "source_document": chunk.source_document,
                "source_path": chunk.source_path,
                "chunk_index": str(chunk.chunk_index),
                "start_char": str(chunk.start_char),
                "end_char": str(chunk.end_char),
                "token_count": str(chunk.token_count),
            }
            # Add additional metadata
            metadata.update(chunk.metadata)
            metadatas.append(metadata)
            
            added_count += 1
        
        if ids:
            # Batch add to ChromaDB
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings_list,
                metadatas=metadatas
            )
            
            logger.info(
                "chunks_added_to_chromadb",
                count=added_count,
                total_attempted=len(chunks)
            )
        
        return added_count
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        where_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using embedding similarity.
        
        Args:
            query_embedding: Query embedding vector (384-dim)
            top_k: Number of results to return
            where_filter: Optional metadata filter (ChromaDB where syntax)
            
        Returns:
            List of dicts with:
            - id: chunk ID
            - document: original text
            - metadata: chunk metadata
            - distance: distance score (0 = identical, 2 = opposite)
        """
        logger.debug(
            "searching_chromadb",
            top_k=top_k,
            has_filter=(where_filter is not None)
        )
        
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"]
            )
            
            if not results or not results["ids"] or len(results["ids"]) == 0:
                logger.debug("search_no_results")
                return []
            
            # Format results
            formatted_results = []
            ids = results["ids"][0]  # First (only) query
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]
            
            for chunk_id, doc, meta, distance in zip(ids, documents, metadatas, distances):
                # Convert distance to similarity (cosine distance -> similarity)
                similarity = 1 - distance  # For cosine distance in ChromaDB
                
                formatted_results.append({
                    "id": chunk_id,
                    "document": doc,
                    "metadata": meta,
                    "similarity": float(similarity),
                    "distance": float(distance)
                })
            
            logger.debug(
                "search_complete",
                results_count=len(formatted_results),
                top_similarity=formatted_results[0]["similarity"] if formatted_results else None
            )
            
            return formatted_results
            
        except Exception as e:
            logger.error("search_failed", error=str(e))
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dict with:
            - total_chunks: Total chunks in collection
            - collection_name: Name of collection
            - embedding_model: Model used for embeddings
        """
        try:
            count = self.collection.count()
            
            stats = {
                "total_chunks": count,
                "collection_name": self.config.chromadb.collection_name,
                "persist_dir": str(self.config.chroma_persist_dir),
            }
            
            logger.info("collection_stats", **stats)
            return stats
            
        except Exception as e:
            logger.error("stats_retrieval_failed", error=str(e))
            return {}
    
    def delete_by_source(self, source_document: str) -> int:
        """
        Delete all chunks from a specific source document.
        
        Useful for updating documents.
        
        Args:
            source_document: Source document filename
            
        Returns:
            Number of chunks deleted
        """
        logger.info("deleting_by_source", source=source_document)
        
        try:
            # Query all chunks from this source
            results = self.collection.get(
                where={"source_document": source_document},
                include=[]
            )
            
            if results and results["ids"]:
                chunk_ids = results["ids"]
                self.collection.delete(ids=chunk_ids)
                
                logger.info(
                    "chunks_deleted",
                    source=source_document,
                    count=len(chunk_ids)
                )
                
                return len(chunk_ids)
            
            return 0
            
        except Exception as e:
            logger.error("delete_failed", source=source_document, error=str(e))
            raise
    
    def clear_all(self) -> None:
        """
        Clear all chunks from collection (use with caution!).
        
        WARNING: This deletes all data in the collection.
        """
        logger.warning(
            "clearing_collection",
            collection=self.config.chromadb.collection_name
        )
        
        try:
            # Get all IDs
            results = self.collection.get(include=[])
            if results and results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.warning("collection_cleared")
        except Exception as e:
            logger.error("clear_failed", error=str(e))
            raise
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific chunk by ID.
        
        Args:
            chunk_id: Unique chunk identifier
            
        Returns:
            Chunk data or None if not found
        """
        try:
            results = self.collection.get(
                ids=[chunk_id],
                include=["documents", "metadatas", "embeddings"]
            )
            
            if results and results["ids"]:
                return {
                    "id": results["ids"][0],
                    "document": results["documents"][0],
                    "metadata": results["metadatas"][0],
                    "embedding": results["embeddings"][0]
                }
            
            return None
            
        except Exception as e:
            logger.error("get_chunk_failed", chunk_id=chunk_id, error=str(e))
            return None


class VectorStoreMetrics:
    """Metrics for vector store operations."""
    
    def __init__(self):
        """Initialize metrics."""
        self.chunks_added = 0
        self.chunks_updated = 0
        self.chunks_deleted = 0
        self.queries_executed = 0
        self.query_avg_time_ms = 0.0
    
    def __str__(self) -> str:
        return (
            f"VectorStoreMetrics(added={self.chunks_added}, "
            f"updated={self.chunks_updated}, deleted={self.chunks_deleted}, "
            f"queries={self.queries_executed})"
        )


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("CHROMADB VECTOR STORE TEST")
    print("=" * 60 + "\n")
    
    from ingestion.chunker import TextChunk
    
    # Initialize store
    store = ChromaVectorStore()
    
    # Create test chunks
    test_chunks = [
        TextChunk(
            content="Azure security best practices for enterprise",
            chunk_id="chunk-001",
            source_document="policy.txt",
            source_path="/data/policy.txt",
            chunk_index=0,
            start_char=0,
            end_char=50,
            token_count=10,
            metadata={"page": "1"}
        ),
        TextChunk(
            content="Network security groups control traffic flow",
            chunk_id="chunk-002",
            source_document="policy.txt",
            source_path="/data/policy.txt",
            chunk_index=1,
            start_char=50,
            end_char=100,
            token_count=9,
            metadata={"page": "1"}
        ),
    ]
    
    # Create dummy embeddings
    test_embeddings = [
        [0.1] * 384,  # Dummy 384-dim vector
        [0.2] * 384,  # Dummy 384-dim vector
    ]
    
    # Add chunks
    added = store.add_chunks(test_chunks, test_embeddings)
    print(f"✓ Added {added} chunks to ChromaDB")
    
    # Get stats
    stats = store.get_collection_stats()
    print(f"✓ Collection stats: {stats}")
    
    # Search
    query_embedding = [0.1] * 384
    results = store.search(query_embedding, top_k=2)
    print(f"✓ Search returned {len(results)} results")
    for result in results:
        print(f"  - {result['id']}: similarity={result['similarity']:.4f}")
