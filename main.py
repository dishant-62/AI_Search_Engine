#!/usr/bin/env python3
"""
Main Ingestion Script
====================
Entry point for the RAG ingestion pipeline.

Usage:
    python main.py                    # Incremental ingestion
    python main.py --full             # Full re-ingestion
    python main.py --search "query"   # Search after ingestion

This script orchestrates the complete workflow:
1. Load configuration
2. Initialize all components
3. Ingest documents
4. Display results and statistics
"""

import argparse
import sys
from pathlib import Path

from config.settings import get_config
from ingestion.pipeline import RAGIngestionPipeline
from utils.logger import setup_logging, get_logger

logger = get_logger(__name__)


def main():
    """Main entry point."""
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="RAG Enterprise AI Ingestion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                # Incremental ingestion (default)
  python main.py --full                         # Full re-ingestion (clear and reload)
  python main.py --search "Azure security"      # Ingest then search
  python main.py --data /path/to/docs           # Ingest from custom directory
  python main.py --batch-size 10 --data /docs   # Custom batch size and directory
        """
    )
    
    parser.add_argument(
        "--full",
        action="store_true",
        help="Perform full re-ingestion (clear existing index and reload all documents)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to documents directory (default: config.data_directory)"
    )
    parser.add_argument(
        "--search",
        type=str,
        default=None,
        help="Search query to execute after ingestion"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Number of documents to process per batch (default: 5)"
    )
    
    args = parser.parse_args()
    
    # Initialize configuration
    config = get_config()
    setup_logging(config)
    
    logger.info("=" * 60)
    logger.info("RAG ENTERPRISE AI INGESTION PIPELINE")
    logger.info("=" * 60)
    
    # Print configuration
    print("\n" + "=" * 60)
    print("CONFIGURATION")
    print("=" * 60)
    print(f"Model: {config.embedding.model_name}")
    print(f"Embedding Dimension: {config.embedding.embedding_dim}")
    print(f"Chunk Size: {config.chunking.chunk_size} tokens")
    print(f"Chunk Overlap: {config.chunking.chunk_overlap} tokens")
    print(f"Data Directory: {config.data_dir}")
    print(f"ChromaDB Directory: {config.chroma_persist_dir}")
    print(f"Device: {config.embedding.device}")
    
    # Initialize pipeline
    try:
        pipeline = RAGIngestionPipeline(config)
        print("\n✓ Pipeline initialized successfully")
        
    except Exception as e:
        logger.error("pipeline_initialization_failed", error=str(e))
        print(f"\n✗ Failed to initialize pipeline: {str(e)}")
        return 1
    
    # Get document path
    if args.data:
        documents_path = Path(args.data)
    else:
        documents_path = config.data_dir
    
    # Clear index if full re-ingestion requested
    if args.full:
        print("\n" + "=" * 60)
        print("CLEARING EXISTING INDEX")
        print("=" * 60)
        try:
            pipeline.vector_store.clear_all()
            pipeline.metadata_store.clear()
            print("✓ Index cleared")
        except Exception as e:
            logger.error("clear_failed", error=str(e))
            print(f"✗ Failed to clear index: {str(e)}")
            return 1
    
    # Ingest documents
    print("\n" + "=" * 60)
    print("STARTING INGESTION")
    print("=" * 60)
    
    try:
        incremental = not args.full
        batch_size = args.batch_size
        
        stats = pipeline.ingest_documents(
            documents_path=documents_path,
            incremental=incremental,
            batch_size=batch_size
        )
        
        # Display results
        print("\n" + "=" * 60)
        print("INGESTION RESULTS")
        print("=" * 60)
        print(stats)
        
        # Get index statistics
        index_stats = pipeline.get_index_stats()
        print("\n" + "=" * 60)
        print("INDEX STATISTICS")
        print("=" * 60)
        for key, value in index_stats.items():
            print(f"{key}: {value}")
        
    except Exception as e:
        logger.error("ingestion_failed", error=str(e))
        print(f"\n✗ Ingestion failed: {str(e)}")
        return 1
    
    # Optionally search
    if args.search:
        print("\n" + "=" * 60)
        print(f"SEARCHING: '{args.search}'")
        print("=" * 60)
        
        try:
            results = pipeline.search(args.search, top_k=5)
            
            if results:
                print(f"\n✓ Found {len(results)} matching documents:\n")
                for i, result in enumerate(results, 1):
                    print(f"{i}. Similarity: {result['similarity']:.4f}")
                    print(f"   Chunk ID: {result['id']}")
                    print(f"   Source: {result['metadata'].get('source_document', 'Unknown')}")
                    print(f"   Document Preview: {result['document'][:100]}...")
                    print()
            else:
                print("\n✗ No matching documents found")
                
        except Exception as e:
            logger.error("search_failed", error=str(e), query=args.search)
            print(f"\n✗ Search failed: {str(e)}")
            return 1
    
    print("=" * 60)
    print("✓ PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    logger.info("pipeline_completed_successfully")
    
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error("unexpected_error", error=str(e))
        print(f"\nUnexpected error: {str(e)}")
        sys.exit(1)
