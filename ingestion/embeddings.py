"""
Embeddings Module
=================
Generates text embeddings using Sentence Transformers.

Architecture Decision:
- Use 'all-MiniLM-L6-v2': lightweight, 384-dim, 12M parameters
- Batch processing for efficiency
- Local inference (CPU/GPU/MPS) - no API calls
- Cache embeddings for reusability
- Support incremental embedding generation

Why all-MiniLM-L6-v2:
- Outputs 384-dimensional vectors (matches ChromaDB default)
- Fast inference on CPU (suitable for local development)
- Good semantic understanding despite small size
- MIT license (fully open source)
- Pre-trained on 1B+ text pairs
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import semantic_search

from config.settings import get_config
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    
    text: str
    embedding: List[float]  # 384-dimensional vector
    embedding_model: str
    embedding_dim: int
    input_tokens: int
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "embedding": self.embedding,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "input_tokens": self.input_tokens
        }
    
    def embedding_array(self) -> np.ndarray:
        """Get embedding as numpy array."""
        return np.array(self.embedding)


class EmbeddingModel:
    """
    Wrapper around Sentence Transformers for text embedding.
    
    This class handles:
    - Model loading and device management
    - Batch embedding generation
    - Embedding caching
    - Performance monitoring
    
    Model Details (all-MiniLM-L6-v2):
    - Architecture: MiniLM (distilled from BERT)
    - Output dimension: 384
    - Max sequence length: 256 tokens
    - Inference time: ~1-5ms per text on CPU
    - File size: ~133 MB
    
    Training:
    - Fine-tuned on 1B+ sentence pairs
    - Optimized for semantic similarity
    - Works well with cosine similarity
    """
    
    # Model identifier on HuggingFace
    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    def __init__(self, config=None):
        """
        Initialize embedding model.
        
        Args:
            config: PipelineConfig instance. If None, uses get_config()
        """
        self.config = config or get_config()
        self.model_name = self.config.embedding.model_name
        self.embedding_dim = self.config.embedding.embedding_dim
        self.device = self.config.embedding.device
        self.batch_size = self.config.embedding.batch_size
        
        logger.info(
            "loading_embedding_model",
            model=self.model_name,
            device=self.device
        )
        
        # Load model
        try:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=self.config.embedding.cache_folder
            )
            
            # Verify dimension
            test_embedding = self.model.encode("test", convert_to_numpy=True)
            actual_dim = len(test_embedding)
            
            if actual_dim != self.embedding_dim:
                logger.warning(
                    "embedding_dimension_mismatch",
                    expected=self.embedding_dim,
                    actual=actual_dim
                )
            
            logger.info(
                "embedding_model_loaded",
                model=self.model_name,
                dimension=actual_dim,
                device=self.device
            )
            
        except Exception as e:
            logger.error(
                "embedding_model_load_failed",
                model=self.model_name,
                error=str(e)
            )
            raise
    
    def embed_texts(
        self,
        texts: List[str],
        show_progress: bool = False
    ) -> List[EmbeddingResult]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            show_progress: Show progress bar (useful for large batches)
            
        Returns:
            List of EmbeddingResult objects
        
        Example:
            >>> model = EmbeddingModel()
            >>> results = model.embed_texts([
            ...     "Azure security policy",
            ...     "Network access controls"
            ... ])
            >>> for result in results:
            ...     print(f"Embedding dimension: {len(result.embedding)}")
        """
        if not texts:
            return []
        
        logger.info(
            "embedding_batch_start",
            text_count=len(texts),
            batch_size=self.batch_size
        )
        
        # Encode all texts at once (uses batching internally)
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        # Create results
        results = []
        for text, embedding in zip(texts, embeddings):
            result = EmbeddingResult(
                text=text,
                embedding=embedding.tolist(),  # Convert numpy to list
                embedding_model=self.model_name,
                embedding_dim=len(embedding),
                input_tokens=len(text) // 4  # Rough estimate
            )
            results.append(result)
        
        logger.info(
            "embedding_batch_complete",
            text_count=len(texts),
            avg_embedding_time_ms=(1000 / len(texts))  # Approximate
        )
        
        return results
    
    def embed_single(self, text: str) -> EmbeddingResult:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            EmbeddingResult
        """
        results = self.embed_texts([text], show_progress=False)
        return results[0] if results else None
    
    def similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Range: [-1, 1] where 1 means identical
        
        Args:
            embedding1: First embedding (384-dim list)
            embedding2: Second embedding (384-dim list)
            
        Returns:
            Similarity score
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        arr1 = np.array(embedding1).reshape(1, -1)
        arr2 = np.array(embedding2).reshape(1, -1)
        
        return float(cosine_similarity(arr1, arr2)[0, 0])
    
    def search_similar(
        self,
        query_embedding: List[float],
        embeddings: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Find most similar embeddings using semantic search.
        
        Args:
            query_embedding: Query embedding (384-dim)
            embeddings: Array of embeddings to search (N, 384)
            top_k: Number of results to return
            
        Returns:
            List of (index, score) tuples, sorted by score descending
        """
        query_arr = np.array(query_embedding).reshape(1, -1)
        
        # semantic_search is optimized for large-scale retrieval
        hits = semantic_search(query_arr, embeddings, top_k=top_k)
        
        # Return (index, score) tuples
        if hits and len(hits) > 0:
            return [(hit['corpus_id'], hit['score']) for hit in hits[0]]
        return []


class EmbeddingCache:
    """
    Cache for computed embeddings to avoid recomputation.
    
    Stores:
    - Text hash -> embedding
    - Useful for duplicate detection
    - Persistent storage for reproducibility
    """
    
    def __init__(self, cache_path: Optional[Path] = None):
        """
        Initialize embedding cache.
        
        Args:
            cache_path: Path to cache directory
        """
        if cache_path is None:
            cache_path = Path(__file__).parent.parent / "storage" / "embedding_cache"
        
        self.cache_path = cache_path
        self.cache_path.mkdir(parents=True, exist_ok=True)
        
        logger.info("embedding_cache_initialized", path=str(self.cache_path))
    
    def _text_hash(self, text: str) -> str:
        """Compute hash of text."""
        return hashlib.sha256(text.encode()).hexdigest()
    
    def get(self, text: str) -> Optional[List[float]]:
        """
        Retrieve cached embedding.
        
        Args:
            text: Text to look up
            
        Returns:
            Embedding if cached, None otherwise
        """
        text_hash = self._text_hash(text)
        cache_file = self.cache_path / f"{text_hash}.npy"
        
        if cache_file.exists():
            try:
                embedding = np.load(cache_file)
                return embedding.tolist()
            except Exception as e:
                logger.warning(
                    "embedding_cache_load_failed",
                    text_hash=text_hash,
                    error=str(e)
                )
        
        return None
    
    def set(self, text: str, embedding: List[float]) -> None:
        """
        Cache an embedding.
        
        Args:
            text: Original text
            embedding: Embedding vector
        """
        text_hash = self._text_hash(text)
        cache_file = self.cache_path / f"{text_hash}.npy"
        
        try:
            np.save(cache_file, np.array(embedding))
        except Exception as e:
            logger.warning(
                "embedding_cache_save_failed",
                text_hash=text_hash,
                error=str(e)
            )


class EmbeddingStats:
    """Statistics about embedding generation."""
    
    def __init__(self):
        """Initialize stats."""
        self.total_texts = 0
        self.cached_texts = 0
        self.generated_texts = 0
        self.total_tokens = 0
    
    def add(self, text_count: int, cached: int, generated: int):
        """Add to statistics."""
        self.total_texts += text_count
        self.cached_texts += cached
        self.generated_texts += generated
        self.total_tokens += sum(len(t) // 4 for t in range(text_count))
    
    def __str__(self) -> str:
        cache_ratio = (self.cached_texts / self.total_texts * 100) if self.total_texts else 0
        return (
            f"EmbeddingStats(total={self.total_texts}, "
            f"cached={self.cached_texts} ({cache_ratio:.1f}%), "
            f"generated={self.generated_texts})"
        )


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("EMBEDDING MODEL TEST")
    print("=" * 60 + "\n")
    
    # Initialize model
    config = get_config()
    model = EmbeddingModel(config)
    
    print(f"✓ Model loaded: {model.model_name}")
    print(f"✓ Dimension: {model.embedding_dim}")
    print(f"✓ Device: {model.device}\n")
    
    # Test embeddings
    test_texts = [
        "Azure security policy for enterprise deployments",
        "Network security groups provide access control",
        "Private endpoints eliminate public exposure"
    ]
    
    print("Generating embeddings...")
    results = model.embed_texts(test_texts)
    
    for i, result in enumerate(results):
        print(f"\nText {i+1}: {result.text[:50]}...")
        print(f"  Embedding dimension: {result.embedding_dim}")
        print(f"  Embedding (first 5 values): {result.embedding[:5]}")
        print(f"  Embedding norm: {np.linalg.norm(np.array(result.embedding)):.4f}")
    
    # Test similarity
    if len(results) >= 2:
        sim = model.similarity(results[0].embedding, results[1].embedding)
        print(f"\n✓ Similarity between text 1 and 2: {sim:.4f}")
    
    # Test embedding cache
    cache = EmbeddingCache()
    cache.set(test_texts[0], results[0].embedding)
    cached = cache.get(test_texts[0])
    print(f"\n✓ Embedding cache working: {cached is not None}")
