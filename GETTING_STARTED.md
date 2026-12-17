# Getting Started with RAG Enterprise AI Pipeline

## 🎯 What This Project Does

This is a **complete, production-ready local RAG (Retrieval-Augmented Generation) ingestion pipeline** that:

1. **Loads** enterprise documents (PDF, DOCX, TXT)
2. **Cleans** text using intelligent preprocessing
3. **Chunks** documents with overlap for semantic preservation
4. **Embeds** chunks using Sentence Transformers (384-dimensional vectors)
5. **Indexes** everything in ChromaDB for similarity search
6. **Validates** the results with comprehensive testing

Perfect for understanding RAG systems before building production implementations.

---

## 🚀 5-Minute Quick Start

### Step 1: Setup Environment

```bash
# Navigate to project
cd rag_enterprise_ai

# Create Python 3.11+ virtual environment
python3.11 -m venv venv

# Activate it
source venv/bin/activate    # macOS/Linux
# or
venv\Scripts\activate       # Windows
```

### Step 2: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# This downloads:
# - LangChain and text processing libraries
# - Sentence Transformers (embedding model ~133 MB, cached)
# - ChromaDB for vector storage
# - PyTest for testing
# - And more...
```

### Step 3: Run Pipeline

```bash
# Start ingestion (this will take 1-2 minutes on first run)
python main.py

# Output:
# ✓ 3 documents loaded
# ✓ 21 chunks created
# ✓ 21 embeddings generated
# ✓ Stored in ChromaDB
```

### Step 4: Search the Index

```bash
# Search with a question
python validate_index.py --query "What is a network security group?"

# Output:
# Found 5 matching documents:
# 1. Similarity: 0.8234
#    "Network Security Groups allow fine-grained control over traffic..."
# 2. Similarity: 0.7856
#    "NSGs provide network isolation for resources..."
```

**Done!** ✅ You now have a working RAG system.

---

## 📚 Understanding the System

### Where do documents come from?

```
data/ directory (3 sample documents included)
├── azure_security_policy.txt      (5564 chars, enterprise security guidelines)
├── private_endpoint_sop.txt       (6633 chars, implementation procedures)
└── network_guidelines.txt         (6706 chars, network security standards)
```

Add your own documents here (PDF, DOCX, or TXT).

### What does the pipeline create?

```
storage/chroma_db/                              (Auto-created)
├── 11b8f2d1f5a3e8d9/...                       (ChromaDB internal structure)
└── [Contains: embeddings, text, metadata]

storage/document_metadata.json                   (Auto-created)
└── Tracks which documents have been processed

storage/chunk_hashes.json                       (Auto-created)
└── Prevents duplicate chunks

logs/pipeline.log                               (Auto-created)
└── Detailed JSON logging of pipeline execution
```

### How big is the index?

For the 3 sample documents:
- **Documents**: 3
- **Chunks**: 21
- **Tokens**: ~2500 total
- **Index Size**: ~20 KB (very small!)
- **Embeddings**: 21 × 384-dimensional vectors

---

## 🔄 Complete Example: What Happens Step-by-Step

### INPUT FILE

```
File: azure_security_policy.txt
Content (excerpt):
  "Azure Security Policy and Best Practices
   
   2. IDENTITY AND ACCESS MANAGEMENT
   
   2.1 Role-Based Access Control (RBAC)
   - Implement principle of least privilege
   - Use Azure RBAC roles to control access to resources
   - Never use Owner role for routine operations..."
```

### STEP 1: Document Loading

```python
# Load document
document = loader.load_document("azure_security_policy.txt")

# Result
DocumentNode(
    content="Azure Security Policy...[full text]...Security is a continuous process",
    source="azure_security_policy.txt",
    doc_type="txt",
    total_tokens=1391,  # Estimated
    metadata={"encoding": "utf-8"}
)
```

### STEP 2: Text Preprocessing

```
Before: "Azure   Security    Policy...  Page 1  ... Copyright © 2024"
              ↓ Remove extra spaces
              ↓ Remove page numbers
              ↓ Normalize unicode
After:  "Azure Security Policy... Security is a continuous process"

Reduction: 6.5% (removed boilerplate, normalized formatting)
```

### STEP 3: Text Chunking

```
Document split into 7 chunks:

Chunk 0 (247 tokens):
  "Azure Security Policy and Best Practices...
   1. INTRODUCTION
   This document outlines Azure security best practices..."

Chunk 1 (198 tokens):
  "Organizations must adhere to these guidelines...
   The Azure platform provides multiple security layers..."

... [5 more chunks]
```

### STEP 4: Embedding Generation

```python
# Embed each chunk using Sentence Transformers
embeddings = model.embed_texts([
    chunk0_text,  # 247 tokens
    chunk1_text,  # 198 tokens
    # ... chunk 2-6
])

# Result for Chunk 0:
{
    "text": "Azure Security Policy...",
    "embedding": [0.023, -0.145, 0.089, ..., 0.056],  # 384 dimensions
    "model": "all-MiniLM-L6-v2",
    "tokens": 247
}
```

### STEP 5: Vector Storage

```python
# Store in ChromaDB
vector_store.add_chunks(chunks, embeddings)

# ChromaDB stores:
{
    "id": "policy_chunk_0_0",
    "embedding": [0.023, -0.145, 0.089, ...],  # 384-dim vector
    "document": "Azure Security Policy...",
    "metadata": {
        "source_document": "azure_security_policy.txt",
        "chunk_index": "0",
        "token_count": "247",
        "start_char": "0",
        "end_char": "247"
    }
}
```

### STEP 6: Similarity Search

```
Query: "What security controls should organizations implement?"

1. Query is embedded to 384-dimensional vector
2. ChromaDB finds most similar chunks using cosine distance
3. Results ranked by similarity score (0-1, where 1 is identical)

Top Results:
  1. policy_chunk_0_2: similarity=0.8234
     "Organizations should implement proper access controls..."
  
  2. policy_chunk_0_1: similarity=0.7856
     "Organizations must comply with these policies..."
  
  3. policy_chunk_0_0: similarity=0.7124
     "Azure security best practices require proper controls..."
```

---

## 🎓 Key Concepts Explained

### Tokens

Approximate units of text (1 token ≈ 4 characters):

```
"Azure security"
 ↓
14 characters / 4 = 3.5 tokens

Our target: 200 tokens per chunk
Our overlap: 40 tokens (preserves context)
Model max: 384 tokens (all-MiniLM-L6-v2 max_seq_length)
```

### Embeddings

Numerical representations of text meaning:

```
Text: "Azure security policy"
         ↓ (Sentence Transformers)
Embedding: [0.023, -0.145, 0.089, ..., 0.056]
           └─────────────────────────────────┘
              384 numbers (dimensions)

Properties:
- Normalized (length = 1)
- Numbers encode semantic meaning
- Similar texts have similar embeddings
- Enables similarity search
```

### Chunking with Overlap

Splits large documents while preserving context:

```
Original text:
  Paragraph A (100 tokens) | Paragraph B (100 tokens) | Paragraph C (100 tokens)

Chunks (200 tokens each, 40-token overlap):
  Chunk 0: Paragraph A + first 100 tokens of Paragraph B
  Chunk 1: Last 40 tokens of Paragraph A + Paragraph B + first 40 tokens of Paragraph C
  Chunk 2: Last 40 tokens of Paragraph B + Paragraph C

Benefit: Each chunk has context from previous and next chunks
```

### Duplicate Detection

Avoids processing the same content multiple times:

```
Step 1: First run with document.txt
  - File hash: abc123...
  - Chunks created: 10
  - Embeddings generated: 10 (no duplicates)
  
Step 2: Second run (no changes to document)
  - File hash: abc123... (same!)
  - Action: SKIP (unchanged)
  - Chunks: 0 new (reused from previous)
  - Embeddings: 0 new (cached)
  
Step 3: Second run (document was modified)
  - File hash: def456... (different!)
  - Action: RE-PROCESS
  - Delete old chunks from index
  - Create new chunks
  - Generate new embeddings
```

---

## 🔧 Configuration Deep Dive

### Default Settings

```python
# In config/settings.py

# Embedding model
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
DEVICE = "cpu"  # or "cuda", "mps"

# Text chunking
CHUNK_SIZE = 200  # tokens
CHUNK_OVERLAP = 40  # tokens

# Features
ENABLE_DUPLICATE_DETECTION = True
ENABLE_INCREMENTAL_INGESTION = True  # Skip unchanged docs
```

### Customizing Configuration

**Option 1: Environment Variables**

```bash
# .env file
EMBEDDING__MODEL_NAME=all-MiniLM-L6-v2
EMBEDDING__DEVICE=cuda  # Use GPU
CHUNKING__CHUNK_SIZE=100  # Smaller chunks
CHUNKING__CHUNK_OVERLAP=20
```

**Option 2: Python Code**

```python
from config.settings import get_config

config = get_config()
config.embedding.device = "cuda"
config.chunking.chunk_size = 100

pipeline = RAGIngestionPipeline(config)
```

---

## 📊 Monitoring Pipeline Execution

### Real-Time Logs

```bash
# Watch logs as pipeline runs
tail -f logs/pipeline.log | jq '.'

# Example log entry:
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

### Statistics After Ingestion

```python
from ingestion.pipeline import RAGIngestionPipeline

pipeline = RAGIngestionPipeline()
stats = pipeline.ingest_documents()

print(stats)
# Output:
# Documents: 3 found, 3 loaded, 0 skipped
# Chunks: 21 created, 0 deduplicated, 21 indexed
# Tokens: 2500 total
# Embeddings: 21 generated
# Duration: 125.34 seconds
```

### Index Statistics

```bash
python validate_index.py

# Output:
# INDEX STATISTICS
# ================
# total_chunks: 21
# collection_name: enterprise_documents
# persist_dir: storage/chroma_db
```

---

## 🧪 Testing

### Run Unit Tests

```bash
# All tests
pytest tests/ -v

# Specific test file
pytest tests/test_loader.py -v

# With coverage report
pytest tests/ --cov=ingestion --cov=utils --cov-report=html
```

### Test Coverage Areas

```
✓ Text Preprocessing
  - Unicode normalization
  - Whitespace cleanup
  - Page number removal

✓ Text Chunking
  - Recursive splitting
  - Overlap application
  - Unique chunk IDs

✓ Document Loading
  - Text file reading
  - Metadata extraction
  - Error handling

✓ Embeddings
  - Model loading
  - Embedding generation
  - Similarity calculation

✓ Vector Store
  - Chunk insertion
  - Similarity search
  - Metadata filtering
```

---

## 🔄 Workflow Examples

### Scenario 1: Initial Ingestion

```bash
# First time: ingest all documents
python main.py

# Output:
# Documents found: 3
# Documents loaded: 3
# Chunks created: 21
# Embeddings generated: 21
# Success rate: 100%
```

### Scenario 2: Add New Document

```bash
# Add new_document.txt to data/

# Run pipeline again
python main.py

# Output:
# Documents found: 4
# Documents loaded: 1 (new)
# Documents skipped: 3 (unchanged)
# Chunks created: 5 (from new doc only)
# Embeddings generated: 5
```

### Scenario 3: Modify Existing Document

```bash
# Edit azure_security_policy.txt

# Run pipeline
python main.py

# Output:
# Documents found: 4
# Documents loaded: 1 (modified)
# Documents skipped: 3 (unchanged)
# Old chunks deleted: 7
# Chunks created: 8 (new version)
# Embeddings generated: 8
```

### Scenario 4: Search After Ingestion

```bash
python main.py --search "What is RBAC?"

# Output:
# [Ingestion completes...]
# 
# SEARCHING: 'What is RBAC?'
# 
# Found 5 matching documents:
# 1. Similarity: 0.8945
#    Chunk ID: policy_chunk_0_1
#    "Role-Based Access Control allows organizations to..."

# 2. Similarity: 0.8234
#    Chunk ID: policy_chunk_0_3
#    "RBAC roles include Owner, Contributor, Reader..."
```

---

## 🚨 Troubleshooting

### "Module not found" Error

```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade --force-reinstall

# Verify installation
python -c "import chromadb; from sentence_transformers import SentenceTransformer; print('OK')"
```

### "CUDA out of memory" Error

```python
# Reduce batch size in .env
EMBEDDING__BATCH_SIZE=8  # Was 32

# Or reduce chunk size
CHUNKING__CHUNK_SIZE=100  # Was 200
```

### "ChromaDB not found" Error

```bash
# ChromaDB persists to: storage/chroma_db/
# If corrupted, delete and reingest:
rm -rf storage/chroma_db/
python main.py --full  # Full re-ingestion
```

### Slow Embedding (First Run Only)

```
First run: Downloads embedding model (~133 MB)
           Caches it locally (~/.cache/huggingface/hub/)
           Takes 1-2 minutes
           
Subsequent runs: Uses cached model
                 Instant startup
```

---

## 🏆 What You've Built

Congratulations! You now have:

✅ **Document Ingestion** - Load PDF, DOCX, TXT  
✅ **Text Processing** - Clean and normalize  
✅ **Smart Chunking** - Semantic text splitting  
✅ **Embeddings** - 384-dimensional vectors  
✅ **Vector Search** - Similarity-based retrieval  
✅ **Persistent Storage** - ChromaDB index  
✅ **Duplicate Detection** - Avoid redundant processing  
✅ **Incremental Updates** - Only process changes  
✅ **Comprehensive Logging** - JSON structured logs  
✅ **Unit Tests** - pytest coverage  
✅ **Production Ready** - Error handling, batching, metrics  

---

## 🚀 Next Steps

### Learn More

- Read [ARCHITECTURE.md](ARCHITECTURE.md) for deep technical details
- Review [README.md](README.md) for complete API documentation
- Explore source code comments for inline explanations

### Extend the System

- Add support for more document formats (XLSX, PPT)
- Implement multi-language support
- Add custom similarity metrics
- Create a REST API wrapper
- Build a web UI for search

### Migrate to Azure

Replace local components with Azure services:
- ChromaDB → Azure AI Search
- Sentence Transformers → Azure OpenAI Embeddings
- Local storage → Azure Blob Storage
- CPU → Azure GPU compute

The modular design makes this straightforward!

---

## 📞 Getting Help

1. **Check Logs** - Most issues logged in `logs/pipeline.log`
2. **Run Tests** - `pytest tests/ -v` to verify components
3. **Validate Index** - `python validate_index.py --verify`
4. **Review Config** - `python config/settings.py`

---

**Happy RAGing! 🎉**

Built for learning and production enterprise RAG systems.
