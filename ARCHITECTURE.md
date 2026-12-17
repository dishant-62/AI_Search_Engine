# RAG Enterprise AI - System Architecture

## Overview

This document details the architecture of the RAG (Retrieval-Augmented Generation) ingestion pipeline and explains how each component transforms raw documents into searchable embeddings.

## High-Level Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                     INPUT: RAW DOCUMENTS                         │
│              (PDF, DOCX, TXT files in data/ directory)          │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│                   DOCUMENT LOADER                                │
│  • Extracts text from PDF, DOCX, TXT                            │
│  • Preserves metadata (pages, author, etc.)                      │
│  • Returns DocumentNode objects with content + metadata          │
│  Module: ingestion/document_loader.py                           │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│               METADATA & CHANGE DETECTION                        │
│  • Compute file hash (SHA256)                                    │
│  • Check if document changed since last ingestion                │
│  • Skip unchanged documents (incremental mode)                   │
│  Module: utils/document_hash.py                                 │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│                TEXT PREPROCESSOR                                 │
│  • Normalize unicode (smart quotes → regular)                    │
│  • Remove page numbers and headers/footers                       │
│  • Fix encoding issues (mojibake, control chars)                 │
│  • Normalize whitespace                                          │
│  Module: ingestion/preprocessor.py                              │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│                   TEXT CHUNKER                                   │
│  • Recursive splitting (paragraphs → sentences → words)          │
│  • Target: 200 tokens per chunk                                  │
│  • Apply 40-token overlap for context preservation               │
│  • Create TextChunk objects with metadata                        │
│  Module: ingestion/chunker.py                                   │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│            DUPLICATE CHUNK DETECTION                             │
│  • Compute SHA256 hash of chunk content                          │
│  • Skip duplicate chunks                                         │
│  • Maintain persistent hash cache                                │
│  Module: utils/document_hash.py (DuplicateChunkDetector)        │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│            EMBEDDING GENERATOR                                   │
│  • Model: sentence-transformers/all-MiniLM-L6-v2                │
│  • Output: 384-dimensional vectors                               │
│  • Batch processing (32 texts per batch)                         │
│  • Optional caching for identical texts                          │
│  Module: ingestion/embeddings.py                                │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│                 VECTOR STORE (ChromaDB)                          │
│  • Store embeddings (384-dimensional)                            │
│  • Store original text and metadata                              │
│  • Support similarity search with cosine distance                │
│  • Persistent storage in storage/chroma_db/                      │
│  Module: ingestion/vector_store.py                              │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────────────┐
│                 OUTPUT: SEARCHABLE INDEX                         │
│  • Ready for similarity search queries                           │
│  • 384-dimensional embeddings enable semantic search             │
│  • Metadata enables filtering and context retrieval              │
└──────────────────────────────────────────────────────────────────┘
```

## Module Responsibilities

### 1. Configuration Module (`config/settings.py`)

**Purpose**: Centralized, type-safe configuration management using Pydantic.

**Key Classes**:
- `PipelineConfig`: Root configuration object
- `EmbeddingConfig`: Embedding model settings
- `ChunkingConfig`: Text splitting parameters
- `ChromaDBConfig`: Vector store settings
- `DocumentConfig`: Document loading settings
- `LoggingConfig`: Structured logging setup

**Design Decisions**:
- Use Pydantic for type validation
- Support .env file + environment variable overrides
- All paths are absolute (avoid working directory issues)
- Lazy initialization (paths created on first access)

### 2. Document Loader (`ingestion/document_loader.py`)

**Purpose**: Extract text from PDF, DOCX, and TXT files.

**Key Classes**:
- `DocumentNode`: Data class representing a document
- `DocumentLoader`: Loads documents from disk

**Processing Steps**:
1. Validate file exists and is readable
2. Check file size (max 100 MB by default)
3. Route to appropriate handler based on file extension
4. Extract text and metadata
5. Return DocumentNode with ~1391 tokens

**PDF Processing**:
- Use PyPDF2 to extract text from each page
- Mark page boundaries in extracted text (`[Page 1]`, `[Page 2]`, etc.)
- Extract metadata (title, author, subject, creator)
- Track total page count

**DOCX Processing**:
- Use python-docx to parse Word documents
- Extract text from all paragraphs
- Extract tables (formatted as text)
- Preserve document properties (title, author, dates)

**TXT Processing**:
- Read plain text with UTF-8 encoding
- Fallback to latin-1 if UTF-8 fails
- Simple metadata with encoding info

### 3. Text Preprocessor (`ingestion/preprocessor.py`)

**Purpose**: Clean and normalize text for optimal embedding quality.

**Key Classes**:
- `TextPreprocessor`: Main preprocessing class
- `PreprocessingStats`: Tracks preprocessing metrics
- `DomainTermPreserver`: Protects domain-specific terms

**Processing Pipeline**:

```
Input: Raw text from document
  ↓
1. Unicode Normalization
   - Convert smart quotes (" " '' '') to regular quotes (" ' )
   - Normalize combining diacritical marks (NFC → NFKD)
  ↓
2. Remove Page Numbers
   - Regex pattern: `(?:^|\n)\s*(?:Page\s+)?\d+\s*(?:\n|$)`
   - Preserves document structure
  ↓
3. Remove Headers/Footers
   - Remove lines with common boilerplate
   - Pattern: "Copyright", "©", "Confidential", "Proprietary"
  ↓
4. Fix Encoding Issues
   - Remove null bytes and control characters
   - Handle mojibake (incorrect UTF-8 interpretation)
  ↓
5. Normalize Whitespace
   - Replace 2+ consecutive spaces with single space
   - Replace 3+ newlines with double newline
   - Remove trailing whitespace from lines
  ↓
6. Final Strip
   - Remove leading/trailing whitespace
  ↓
Output: Cleaned text with preprocessing statistics
```

**Design Decisions**:
- Be conservative: preserve semantic information
- Don't remove stop words or lemmatize
- Maintain sentence structure and capitalization
- Domain-specific terms are preserved

**Domain Terms Protected** (example):
- "Azure", "AWS", "Azure SQL Database", "Virtual Network", etc.

### 4. Text Chunker (`ingestion/chunker.py`)

**Purpose**: Split text into semantic chunks with overlap.

**Key Classes**:
- `TextChunk`: Represents a chunk with metadata
- `TextChunker`: Performs recursive splitting
- `ChunkingStats`: Tracks chunking metrics

**Chunking Strategy** (Recursive):

```
Input: Preprocessed text (~5200 characters)
  ↓
Level 1: Split by Paragraphs (separator: "\n\n")
  → If chunk < 200 tokens, DONE
  → If chunk > 200 tokens, continue to Level 2
  ↓
Level 2: Split by Sentences (regex: "[.!?;:]+")
  → If chunk < 200 tokens, DONE
  → If chunk > 200 tokens, continue to Level 3
  ↓
Level 3: Split by Words
  → Force word-based splitting if still too large
  ↓
Final: Apply overlap (40 tokens)
  → Each chunk starts with tail of previous chunk
  → Preserves context between chunks
  ↓
Output: List of TextChunk objects with metadata
```

**Token Counting Heuristic**:
- 1 token ≈ 4 characters (English average)
- More accurate: use specific tokenizer for embedding model
- Example: "Security policy" (14 chars) ≈ 3.5 tokens

**Chunk Metadata** (preserved for later retrieval):
- `chunk_id`: Unique identifier (e.g., "policy_chunk_0_1")
- `source_document`: Original filename
- `source_path`: Full path to original
- `chunk_index`: Position in document (0-based)
- `start_char`: Character offset in original
- `end_char`: Character offset in original
- `token_count`: Estimated tokens in chunk

### 5. Duplicate Detector (`utils/document_hash.py`)

**Purpose**: Detect document changes and duplicate chunks.

**Key Classes**:
- `DocumentMetadataStore`: Tracks document metadata
- `DuplicateChunkDetector`: Tracks chunk hashes

**Document-Level Deduplication**:

```
On second run:
1. Compute file hash (SHA256) of document
2. Compare with stored hash in document_metadata.json
3. If unchanged: SKIP processing
4. If changed: RE-PROCESS document
   - Delete old chunks from vector store
   - Create new chunks
   - Re-compute embeddings
```

**Chunk-Level Deduplication**:

```
For each chunk created:
1. Compute content hash (SHA256)
2. Check if hash exists in chunk_hashes.json
3. If duplicate: SKIP embedding and storage
4. If new: Generate embedding and store
```

**Benefits**:
- Avoid re-embedding unchanged documents
- Prevent duplicate content in index
- Track document history

### 6. Embedding Generator (`ingestion/embeddings.py`)

**Purpose**: Generate 384-dimensional embeddings using Sentence Transformers.

**Model Details**:
- **Name**: `sentence-transformers/all-MiniLM-L6-v2`
- **Architecture**: Distilled MiniLM-L6 from BERT
- **Output Dimension**: 384 (fixed)
- **Max Sequence Length**: 256 tokens (we use 200 to be safe)
- **Model Size**: ~133 MB
- **Performance**: ~1-5ms per text on CPU
- **Training**: Fine-tuned on 1B+ sentence pairs
- **Similarity Metric**: Cosine distance

**Key Classes**:
- `EmbeddingModel`: Wrapper around SentenceTransformer
- `EmbeddingResult`: Result of single embedding
- `EmbeddingCache`: Optional caching layer

**Embedding Generation**:

```
Input: List of text chunks
  ↓
1. Tokenize each chunk
   - SentenceTransformer handles tokenization
   - Pads/truncates to max_seq_length
  ↓
2. Pass through encoder
   - 6-layer BERT with 128 hidden dimension
   - 12M parameters
   - ~50-100 texts/min on CPU
  ↓
3. Pool to single vector
   - Mean pooling over token embeddings
   - Result: 1 × 384 vector per text
  ↓
4. L2-normalize
   - All embeddings normalized to unit norm
   - Enables cosine distance = 1 - cosine_similarity
  ↓
Output: List of 384-dimensional embedding vectors
```

**Similarity Calculation**:

```python
# Cosine similarity
similarity(A, B) = (A · B) / (||A|| × ||B||)
                 = dot_product(A, B)  # Since normalized

# Range: [-1, 1]
# 1.0 = identical
# 0.0 = orthogonal (no similarity)
# -1.0 = opposite

# ChromaDB uses cosine distance:
distance = 1 - similarity
```

**Batch Processing**:
- Process 32 texts per batch (configurable)
- Uses GPU if available (CUDA/MPS)
- Falls back to CPU

### 7. Vector Store (`ingestion/vector_store.py`)

**Purpose**: Store embeddings and enable similarity search.

**ChromaDB Benefits**:
- Pure Python (no external database)
- SQL+Vector query language
- Automatic persistence
- In-memory + persistent modes
- 1KB of overhead per vector on disk

**Key Classes**:
- `ChromaVectorStore`: ChromaDB wrapper
- `VectorStoreMetrics`: Tracks operations

**Storage Structure**:

```
ChromaDB Collection "enterprise_documents"
│
├── Chunk 1
│   ├── ID: policy_chunk_0_1
│   ├── Embedding: [0.023, -0.145, 0.089, ...] (384 values)
│   ├── Document: "Azure security best practices..."
│   └── Metadata:
│       ├── source_document: "azure_security_policy.txt"
│       ├── chunk_index: "0"
│       ├── start_char: "0"
│       ├── end_char: "247"
│       └── token_count: "247"
│
├── Chunk 2
│   ├── ID: policy_chunk_0_2
│   ├── Embedding: [0.045, -0.123, 0.156, ...] (384 values)
│   ├── Document: "Organizations should implement..."
│   └── Metadata: ...
│
└── Chunk N
    └── ...
```

**Similarity Search**:

```python
# Query: "What security controls should organizations implement?"
query_embedding = embedding_model.embed(query_text)  # 384-dim

# Search
results = vector_store.search(
    query_embedding,
    top_k=5,
    where_filter=None  # Optional metadata filtering
)

# Results (top 5 most similar chunks):
# 1. similarity=0.8234, chunk_id=policy_chunk_0_2
# 2. similarity=0.7856, chunk_id=policy_chunk_0_1
# 3. similarity=0.7124, chunk_id=sop_chunk_1_3
# ...
```

**Persistent Storage**:
- Location: `storage/chroma_db/`
- Format: SQLite database + embedding files
- Automatically persisted on each add/update
- Survives application restart

### 8. Pipeline Orchestrator (`ingestion/pipeline.py`)

**Purpose**: Coordinate all components for complete ingestion workflow.

**Key Classes**:
- `RAGIngestionPipeline`: Main orchestrator
- `PipelineStats`: Execution metrics

**Workflow**:

```
1. Configuration Load
   ↓
2. Component Initialization
   - DocumentLoader
   - TextPreprocessor
   - TextChunker
   - EmbeddingModel
   - ChromaVectorStore
   - DocumentMetadataStore
   - DuplicateChunkDetector
   ↓
3. Document Scanning
   ↓
4. Incremental Filtering (optional)
   - Skip unchanged documents
   ↓
5. Batch Processing Loop
   For each batch:
     ├─ For each document:
     │  ├─ Load document
     │  ├─ Preprocess text
     │  ├─ Create chunks
     │  ├─ Detect duplicates
     │  └─ Collect chunks and embeddings
     │
     ├─ Generate embeddings (batch)
     ├─ Store chunks in ChromaDB
     └─ Update metadata
   ↓
6. Statistics Collection
   ↓
7. Report Generation
```

**Batch Processing Benefits**:
- Memory efficient (don't load everything)
- Can interrupt and resume
- Easier error recovery
- Progress tracking

### 9. Logging System (`utils/logger.py`)

**Purpose**: Structured JSON logging for observability.

**Key Classes**:
- `LogContextManager`: Context-aware logging
- Structured logging with structlog

**Log Output Example**:

```json
{
  "timestamp": "2024-12-17T14:30:00Z",
  "level": "INFO",
  "logger": "ingestion.pipeline",
  "message": "document_processed",
  "source": "azure_security_policy.txt",
  "chunks": 7,
  "tokens": 1391,
  "duration_seconds": 1.234
}
```

**Logging Context**:

```python
# Context automatically propagated through scope
with LogContextManager(logger, batch_id="batch-001", doc_count=5):
    logger.info("batch_started")
    
    for doc in documents:
        with LogContextManager(logger, doc_id=doc.id):
            logger.info("processing")
```

## Data Flow Example: Complete Walkthrough

### Input Document

```
File: azure_security_policy.txt
Size: 5564 characters
Raw content: "Azure Security Policy and Best Practices
            [Headers, page numbers, etc.]
            Content about security..."
```

### After Document Loading

```
DocumentNode:
  content: "Azure Security Policy and Best Practices\n\n1. INTRODUCTION\n\nThis document..."
  source: "azure_security_policy.txt"
  total_tokens: 1391
  metadata: {"doc_type": "txt", "encoding": "utf-8"}
```

### After Preprocessing

```
Cleaned text: "Azure Security Policy and Best Practices\n\n1. INTRODUCTION\n\nThis..."
Statistics:
  original_length: 5564
  cleaned_length: 5200  
  removed_chars: 364
  reduction_ratio: 6.5%
```

### After Chunking

```
7 TextChunk objects created:

Chunk 0:
  content: "Azure Security Policy and Best Practices\n\n1. INTRODUCTION\n\nThis document..."
  chunk_id: "azure_security_policy_chunk_0_0"
  token_count: 247
  
Chunk 1:
  content: "Organizations must comply with these policies..."
  chunk_id: "azure_security_policy_chunk_0_1"  
  token_count: 198
  
... (5 more chunks)
```

### After Embedding

```
7 × 384-dimensional embedding vectors

Chunk 0 embedding: [-0.023, 0.145, -0.089, ..., 0.056] (384 values)
Chunk 1 embedding: [-0.034, 0.167, -0.112, ..., 0.078] (384 values)
...
```

### In ChromaDB

```
Collection: enterprise_documents
├─ policy_chunk_0_0
│  ├─ embedding: 384-dim vector
│  ├─ document: "Azure Security Policy..."
│  └─ metadata: {source_document, chunk_index, tokens, ...}
├─ policy_chunk_0_1
│  ├─ embedding: 384-dim vector
│  ├─ document: "Organizations must comply..."
│  └─ metadata: {...}
...
```

### Search Example

```
Query: "What security controls should organizations implement?"
↓
Query embedding: 384-dim vector [-0.012, 0.089, -0.045, ...]
↓
Top Results (by similarity):
1. policy_chunk_0_2 (similarity: 0.823)
   "Organizations should implement proper access controls..."
   
2. policy_chunk_0_1 (similarity: 0.785)
   "Organizations must comply with these policies..."
   
3. sop_chunk_1_3 (similarity: 0.712)
   "Implementation steps for access control..."
```

## Design Patterns

### 1. Modularity

Each component has a single responsibility:
- DocumentLoader: Extract text
- TextPreprocessor: Clean text
- TextChunker: Split text
- EmbeddingModel: Generate vectors
- ChromaVectorStore: Store and search

Can be replaced without affecting others.

### 2. Batch Processing

Large operations (embedding, storage) processed in batches:
- Reduces memory usage
- Enables progress tracking
- Improves fault tolerance
- Allows parallelization (future)

### 3. Incremental Processing

Don't repeat work:
- Track document hashes
- Skip unchanged documents
- Skip duplicate chunks
- Optional caching of embeddings

### 4. Structured Logging

Every important operation logged with context:
- Errors include full traceback
- Metrics collected for monitoring
- Structured JSON for parsing
- Timestamps for correlation

### 5. Configuration as Code

Pydantic for type-safe, validated configuration:
- Environment variable overrides
- Automatic path creation
- Validation on load
- IDE autocomplete support

## Azure Migration Path

The architecture is designed for Azure migration:

| Local | Azure |
|-------|-------|
| File system → `data/` | Azure Blob Storage |
| ChromaDB local | Azure AI Search (vector index) |
| Sentence Transformers | Azure OpenAI Embeddings API |
| CPU/GPU inference | Azure Compute (GPU VMs) |
| structlog files | Azure Monitor Logs |
| DocumentNode (in-memory) | Azure Cosmos DB (optional) |

**Key abstraction**: Replace vector store and embedding model implementations while keeping pipeline logic unchanged.

---

## Performance Characteristics

| Operation | Performance | Notes |
|-----------|-------------|-------|
| Document Loading | ~100 KB/s | Depends on format |
| Preprocessing | ~1 MB/s | Text processing |
| Chunking | ~500 KB/s | Recursive splitting |
| Embedding (CPU) | 50-100 texts/min | Per CPU core |
| Embedding (GPU) | 1000+ texts/min | With CUDA |
| Similarity Search | 1-5 ms | Per query |
| Index Size | ~1 KB/chunk | In ChromaDB |

---

## Conclusion

This architecture provides a robust, production-grade RAG ingestion pipeline that is easy to understand, modify, and migrate to cloud platforms. Each component is independently testable and can be swapped with cloud alternatives during Azure migration.
