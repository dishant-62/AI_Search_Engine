"""
Document Hashing Module
========================
Provides utilities for detecting duplicate documents and tracking changes.

Architecture Decision:
- Use SHA256 for file hashing (content integrity)
- Track both file hash and modification time
- Store document metadata for incremental ingestion
- Support document update detection
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)


def compute_file_hash(file_path: Path) -> str:
    """
    Compute SHA256 hash of a file.
    
    This is used to detect if a document has been modified.
    Hash is computed on actual file content, so any change
    to the document will produce a different hash.
    
    Args:
        file_path: Path to the file
        
    Returns:
        Hexadecimal hash string (64 chars for SHA256)
        
    Raises:
        FileNotFoundError: If file doesn't exist
        IOError: If file cannot be read
        
    Example:
        >>> hash1 = compute_file_hash(Path("document.pdf"))
        >>> hash2 = compute_file_hash(Path("document.pdf"))
        >>> assert hash1 == hash2  # Same content = same hash
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    sha256_hash = hashlib.sha256()
    
    # Read file in chunks to handle large files efficiently
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256_hash.update(chunk)
    
    return sha256_hash.hexdigest()


def compute_text_hash(text: str) -> str:
    """
    Compute SHA256 hash of text content.
    
    Used to detect duplicate chunks and identical content
    even if filenames differ.
    
    Args:
        text: Text content to hash
        
    Returns:
        Hexadecimal hash string
        
    Example:
        >>> chunk_text = "Important security policy..."
        >>> hash_val = compute_text_hash(chunk_text)
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DocumentMetadataStore:
    """
    Persistent store for document metadata.
    
    Tracks:
    - File hashes for change detection
    - Ingestion timestamps
    - Metadata versions
    
    This enables incremental ingestion: only process documents
    that are new or have been modified since last ingestion.
    
    Storage Format:
        {
            "documents": {
                "file.pdf": {
                    "hash": "abc123...",
                    "ingested_at": "2024-01-15T10:30:00Z",
                    "chunks_count": 15,
                    "metadata_version": 1
                }
            }
        }
    """
    
    def __init__(self, store_path: Optional[Path] = None):
        """
        Initialize metadata store.
        
        Args:
            store_path: Path to store metadata JSON file.
                       Defaults to storage/document_metadata.json
        """
        if store_path is None:
            store_path = Path(__file__).parent.parent / "storage" / "document_metadata.json"
        
        self.store_path = store_path
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._data = self._load()
    
    def _load(self) -> Dict:
        """Load metadata from file or initialize empty store."""
        if self.store_path.exists():
            try:
                with open(self.store_path, "r") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                logger.warning("metadata_store_corrupted", path=str(self.store_path))
                return {"documents": {}}
        return {"documents": {}}
    
    def _save(self) -> None:
        """Persist metadata to file."""
        with open(self.store_path, "w") as f:
            json.dump(self._data, f, indent=2)
        logger.debug("metadata_saved", path=str(self.store_path))
    
    def get_document_hash(self, file_path: Path) -> Optional[str]:
        """
        Get stored hash for a document.
        
        Args:
            file_path: Path to document
            
        Returns:
            Stored hash if exists, None otherwise
        """
        rel_path = str(file_path.name)
        return self._data["documents"].get(rel_path, {}).get("hash")
    
    def has_document_changed(self, file_path: Path) -> bool:
        """
        Check if document has been modified since last ingestion.
        
        Args:
            file_path: Path to document
            
        Returns:
            True if document is new or has changed, False if unchanged
        """
        current_hash = compute_file_hash(file_path)
        stored_hash = self.get_document_hash(file_path)
        
        if stored_hash is None:
            logger.info("document_new", filename=file_path.name)
            return True
        
        changed = current_hash != stored_hash
        if changed:
            logger.info("document_modified", filename=file_path.name)
        
        return changed
    
    def record_document(
        self,
        file_path: Path,
        chunks_count: int,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Record a document as ingested.
        
        Args:
            file_path: Path to document
            chunks_count: Number of chunks created from this document
            metadata: Optional additional metadata to store
        """
        rel_path = str(file_path.name)
        
        self._data["documents"][rel_path] = {
            "hash": compute_file_hash(file_path),
            "ingested_at": datetime.utcnow().isoformat() + "Z",
            "chunks_count": chunks_count,
            "metadata_version": 1,
            "size_bytes": file_path.stat().st_size,
            **(metadata or {})
        }
        
        self._save()
        logger.info(
            "document_recorded",
            filename=file_path.name,
            chunks=chunks_count
        )
    
    def get_all_documents(self) -> Dict:
        """Get metadata for all ingested documents."""
        return self._data.get("documents", {})
    
    def clear(self) -> None:
        """Clear all metadata (use with caution)."""
        self._data = {"documents": {}}
        self._save()
        logger.warning("metadata_store_cleared")


class DuplicateChunkDetector:
    """
    Detects duplicate text chunks using hashing.
    
    Maintains in-memory and persistent cache of chunk hashes.
    Useful for:
    - Detecting duplicate content across documents
    - Avoiding redundant embeddings
    - Deduplication before vector store insertion
    """
    
    def __init__(self, cache_path: Optional[Path] = None):
        """
        Initialize duplicate detector.
        
        Args:
            cache_path: Path to persist chunk hashes
        """
        if cache_path is None:
            cache_path = Path(__file__).parent.parent / "storage" / "chunk_hashes.json"
        
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._hashes: Dict[str, bool] = self._load_cache()
    
    def _load_cache(self) -> Dict[str, bool]:
        """Load chunk hashes from persistent cache."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                logger.warning("chunk_cache_corrupted", path=str(self.cache_path))
        return {}
    
    def _save_cache(self) -> None:
        """Persist chunk hashes."""
        with open(self.cache_path, "w") as f:
            json.dump(self._hashes, f)
    
    def is_duplicate(self, text: str) -> bool:
        """
        Check if chunk text has been seen before.
        
        Args:
            text: Chunk text
            
        Returns:
            True if duplicate, False if new
        """
        text_hash = compute_text_hash(text)
        is_dup = text_hash in self._hashes
        
        if not is_dup:
            self._hashes[text_hash] = True
            self._save_cache()
        
        return is_dup
    
    def register_chunk(self, text: str) -> str:
        """
        Register a chunk and return its hash.
        
        Args:
            text: Chunk text
            
        Returns:
            Hash of the chunk
        """
        text_hash = compute_text_hash(text)
        if text_hash not in self._hashes:
            self._hashes[text_hash] = True
            self._save_cache()
        return text_hash
    
    def get_cache_size(self) -> int:
        """Return number of unique chunks in cache."""
        return len(self._hashes)
    
    def clear(self) -> None:
        """Clear duplicate detection cache."""
        self._hashes = {}
        self._save_cache()
        logger.warning("duplicate_cache_cleared")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TESTING DOCUMENT HASHING")
    print("=" * 60 + "\n")
    
    # Test file hashing
    test_file = Path("/tmp/test_document.txt")
    test_file.write_text("Sample document for hashing test")
    
    hash1 = compute_file_hash(test_file)
    hash2 = compute_file_hash(test_file)
    print(f"File Hash (run 1): {hash1}")
    print(f"File Hash (run 2): {hash2}")
    print(f"✓ Hashes match: {hash1 == hash2}\n")
    
    # Test text hashing
    chunk1 = "Security policy for enterprise access"
    chunk2 = "Security policy for enterprise access"
    chunk3 = "Different content"
    
    h1 = compute_text_hash(chunk1)
    h2 = compute_text_hash(chunk2)
    h3 = compute_text_hash(chunk3)
    
    print(f"Chunk Hash 1: {h1}")
    print(f"Chunk Hash 2: {h2} (same text)")
    print(f"Chunk Hash 3: {h3} (different text)")
    print(f"✓ Same text produces same hash: {h1 == h2}")
    print(f"✓ Different text produces different hash: {h1 != h3}\n")
    
    # Test metadata store
    store = DocumentMetadataStore()
    store.record_document(test_file, chunks_count=5, metadata={"source": "test"})
    
    print(f"✓ Document recorded in metadata store")
    print(f"✓ Changed flag for same file: {store.has_document_changed(test_file)}")
    
    # Test duplicate detector
    detector = DuplicateChunkDetector()
    text = "Important security information"
    
    is_dup_1 = detector.is_duplicate(text)
    is_dup_2 = detector.is_duplicate(text)
    
    print(f"✓ First occurrence (duplicate): {is_dup_1}")
    print(f"✓ Second occurrence (is duplicate): {is_dup_2}")
    print(f"✓ Cache size: {detector.get_cache_size()} chunks")
    
    test_file.unlink()
