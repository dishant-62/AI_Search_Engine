#!/usr/bin/env python3
"""
Validation and Search Script
=============================
Validates the populated vector index and demonstrates similarity search.

Usage:
    python validate_index.py                    # Show index statistics
    python validate_index.py --query "question" # Execute search query
    python validate_index.py --show-chunks      # Show all chunks in index
    python validate_index.py --verify            # Run validation checks
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

from config.settings import get_config
from ingestion.embeddings import EmbeddingModel
from ingestion.vector_store import ChromaVectorStore
from utils.logger import setup_logging, get_logger

logger = get_logger(__name__)


class IndexValidator:
    """Validates the RAG index."""
    
    def __init__(self):
        """Initialize validator."""
        self.config = get_config()
        self.vector_store = ChromaVectorStore(self.config)
        self.embeddings_model = EmbeddingModel(self.config)
    
    def show_statistics(self) -> None:
        """Display index statistics."""
        stats = self.vector_store.get_collection_stats()
        
        print("\n" + "=" * 60)
        print("INDEX STATISTICS")
        print("=" * 60)
        
        for key, value in stats.items():
            print(f"{key}: {value}")
    
    def execute_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Execute similarity search on the index.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            
        Returns:
            List of search results with similarity scores
        """
        print("\n" + "=" * 60)
        print(f"SIMILARITY SEARCH: '{query}'")
        print("=" * 60)
        
        try:
            # Embed query
            query_result = self.embeddings_model.embed_single(query)
            
            if query_result is None:
                print("✗ Failed to embed query")
                return []
            
            print(f"\nQuery embedding dimension: {query_result.embedding_dim}")
            print(f"Query tokens: {query_result.input_tokens}")
            
            # Search
            results = self.vector_store.search(query_result.embedding, top_k=top_k)
            
            # Display results
            if results:
                print(f"\n✓ Found {len(results)} similar documents:\n")
                
                for rank, result in enumerate(results, 1):
                    print(f"\nRank {rank}")
                    print("-" * 60)
                    print(f"Similarity Score: {result['similarity']:.6f}")
                    print(f"Distance: {result['distance']:.6f}")
                    print(f"Chunk ID: {result['id']}")
                    print(f"Source Document: {result['metadata'].get('source_document', 'Unknown')}")
                    print(f"Chunk Index: {result['metadata'].get('chunk_index', 'N/A')}")
                    print(f"Token Count: {result['metadata'].get('token_count', 'N/A')}")
                    
                    # Show document preview
                    doc_text = result['document'][:200]
                    if len(result['document']) > 200:
                        doc_text += "..."
                    print(f"\nDocument Preview:")
                    print(f"  {doc_text}")
                    
            else:
                print("✗ No matching documents found in index")
            
            return results
            
        except Exception as e:
            logger.error("search_error", error=str(e))
            print(f"✗ Search failed: {str(e)}")
            return []
    
    def show_all_chunks(self) -> None:
        """Display all chunks in the index."""
        print("\n" + "=" * 60)
        print("ALL CHUNKS IN INDEX")
        print("=" * 60)
        
        try:
            # Get all chunks
            results = self.vector_store.collection.get(
                include=["documents", "metadatas"]
            )
            
            if not results or not results["ids"]:
                print("\n✗ Index is empty")
                return
            
            print(f"\nTotal chunks: {len(results['ids'])}\n")
            
            # Group by source document
            by_source: Dict[str, List] = {}
            for chunk_id, doc, metadata in zip(
                results["ids"],
                results["documents"],
                results["metadatas"]
            ):
                source = metadata.get("source_document", "Unknown")
                if source not in by_source:
                    by_source[source] = []
                by_source[source].append({
                    "id": chunk_id,
                    "doc": doc,
                    "metadata": metadata
                })
            
            # Display by source
            for source, chunks in sorted(by_source.items()):
                print(f"\n{source} ({len(chunks)} chunks)")
                print("-" * 60)
                
                for chunk in chunks:
                    metadata = chunk["metadata"]
                    print(f"  ID: {chunk['id']}")
                    print(f"  Index: {metadata.get('chunk_index', 'N/A')}")
                    print(f"  Tokens: {metadata.get('token_count', 'N/A')}")
                    
                    doc_preview = chunk["doc"][:60]
                    if len(chunk["doc"]) > 60:
                        doc_preview += "..."
                    print(f"  Preview: {doc_preview}")
                    print()
                    
        except Exception as e:
            logger.error("show_chunks_error", error=str(e))
            print(f"✗ Failed to show chunks: {str(e)}")
    
    def verify_index(self) -> bool:
        """
        Run validation checks on the index.
        
        Checks:
        - Index is not empty
        - All chunks have required metadata
        - Embedding dimension matches configuration
        - No corrupted data
        """
        print("\n" + "=" * 60)
        print("INDEX VALIDATION")
        print("=" * 60)
        
        all_valid = True
        
        try:
            # Check 1: Index not empty
            stats = self.vector_store.get_collection_stats()
            total_chunks = stats.get("total_chunks", 0)
            
            if total_chunks == 0:
                print("\n✗ Index is empty - no chunks found")
                return False
            
            print(f"\n✓ Index contains {total_chunks} chunks")
            
            # Check 2: Get sample chunks and verify structure
            results = self.vector_store.collection.get(
                limit=5,
                include=["documents", "metadatas", "embeddings"]
            )
            
            if results and results["ids"]:
                for chunk_id, doc, metadata, embedding in zip(
                    results["ids"],
                    results["documents"],
                    results["metadatas"],
                    results.get("embeddings", [])
                ):
                    # Verify content
                    if not doc or not doc.strip():
                        print(f"✗ Empty document in chunk {chunk_id}")
                        all_valid = False
                        continue
                    
                    # Verify metadata
                    required_fields = ["source_document", "chunk_index", "token_count"]
                    missing_fields = [
                        f for f in required_fields
                        if f not in metadata or metadata[f] is None
                    ]
                    
                    if missing_fields:
                        print(f"✗ Chunk {chunk_id} missing metadata: {missing_fields}")
                        all_valid = False
                    
                    # Verify embedding dimension
                    if embedding and len(embedding) != self.config.embedding.embedding_dim:
                        print(
                            f"✗ Chunk {chunk_id} has wrong embedding dimension: "
                            f"{len(embedding)} (expected {self.config.embedding.embedding_dim})"
                        )
                        all_valid = False
                
                if all_valid:
                    print("✓ Sample chunks have valid structure and metadata")
            
            # Check 3: Verify index is searchable
            test_query = "security policy"
            test_embedding = self.embeddings_model.embed_single(test_query)
            test_results = self.vector_store.search(test_embedding.embedding, top_k=1)
            
            if test_results:
                print(f"✓ Index is searchable (test query returned {len(test_results)} result)")
            else:
                print("⚠ Index exists but search returned no results (may be expected)")
            
            # Check 4: Verify storage
            storage_path = self.config.chroma_persist_dir
            if storage_path.exists():
                print(f"✓ Persistent storage exists at {storage_path}")
            else:
                print(f"✗ Persistent storage not found at {storage_path}")
                all_valid = False
            
            # Summary
            if all_valid:
                print("\n✓ ALL VALIDATION CHECKS PASSED")
            else:
                print("\n⚠ SOME VALIDATION CHECKS FAILED")
            
            return all_valid
            
        except Exception as e:
            logger.error("validation_error", error=str(e))
            print(f"✗ Validation failed with error: {str(e)}")
            return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Validate and query RAG index",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python validate_index.py                      # Show statistics
  python validate_index.py --query "Azure"      # Search for "Azure"
  python validate_index.py --show-chunks        # Show all chunks
  python validate_index.py --verify              # Run validation checks
        """
    )
    
    parser.add_argument(
        "--query",
        type=str,
        help="Execute similarity search with this query"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return for search (default: 5)"
    )
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Display all chunks in the index"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run validation checks on index"
    )
    
    args = parser.parse_args()
    
    # Initialize
    config = get_config()
    setup_logging(config)
    
    logger.info("Index validation started")
    
    validator = IndexValidator()
    
    # Execute requested actions
    if args.verify:
        success = validator.verify_index()
        return 0 if success else 1
    
    if args.show_chunks:
        validator.show_all_chunks()
    
    if args.query:
        validator.execute_search(args.query, top_k=args.top_k)
    
    if not args.verify and not args.show_chunks and not args.query:
        validator.show_statistics()
    
    logger.info("Index validation completed")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nValidation interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error("unexpected_error", error=str(e))
        print(f"\nUnexpected error: {str(e)}")
        sys.exit(1)
