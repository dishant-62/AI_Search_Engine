# RAG Enterprise AI - Local Ingestion Pipeline

A production-grade **Retrieval-Augmented Generation (RAG)** ingestion pipeline built in Python for processing enterprise documents and creating searchable vector embeddings.

**Purpose**: Build and validate a complete local RAG system before migrating to Azure cloud infrastructure.

## 🎯 Key Features

- ✅ **Multi-Format Document Loading**: PDF, DOCX, TXT with metadata extraction
- ✅ **Intelligent Text Processing**: Preprocessing, cleaning, normalization
- ✅ **Semantic Chunking**: Recursive text splitting with configurable overlap (200 tokens, 40-token overlap)
- ✅ **Local Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`) - no API calls needed
- ✅ **Vector Database**: ChromaDB with persistent local storage
- ✅ **Duplicate Detection**: Content-based deduplication using SHA256 hashing
- ✅ **Incremental Ingestion**: Smart document change detection
- ✅ **Comprehensive Logging**: Structured JSON logging for observability
- ✅ **Production-Ready**: Error handling, batch processing, metrics collection

## 🏗️ Architecture

```
Raw Documents (PDF, DOCX, TXT)
           ↓
    Document Loader
           ↓
   Text Preprocessor
           ↓
    Text Chunker (200 tokens, 40-token overlap)
           ↓
  Duplicate Detector
           ↓
 Embedding Generator (Sentence Transformers)
           ↓
    ChromaDB Vector Store
           ↓
  Similarity Search Results
```

## 📦 Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Document Loading** | PyPDF2, python-docx | Parse PDFs, Word docs, TXT |
| **Text Splitting** | Custom recursive chunker | Semantic text splitting |
| **Embeddings** | Sentence Transformers | 384-dimensional embeddings |
| **Vector Database** | ChromaDB | Persistent vector storage |
| **Configuration** | Pydantic | Type-safe settings |
| **Logging** | structlog | Structured JSON logging |
| **Testing** | pytest | Unit tests |

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the project
cd rag_enterprise_ai

# Create Python 3.11+ environment
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Add Documents

Place your documents in the `data/` directory:

```bash
data/
├── azure_security_policy.txt      # Already included
├── private_endpoint_sop.txt        # Already included
└── network_guidelines.txt          # Already included
```

Supported formats:
- `.pdf` - PDF documents (extracted via PyPDF2)
- `.docx` - Microsoft Word documents
- `.txt` - Plain text files

### 3. Run Ingestion Pipeline

```bash
# Incremental ingestion (only new/modified documents)
python main.py

# Full re-ingestion (clear and reload)
python main.py --full

# Ingest from custom directory
python main.py --data /path/to/documents

# Ingest with custom batch size
python main.py --batch-size 10 --data /docs

# Ingest then search
python main.py --search "Azure security policy"
```

### 4. Validate Index

```bash
# Show index statistics
python validate_index.py

# Execute similarity search
python validate_index.py --query "What is a network security group?"

# Display all chunks
python validate_index.py --show-chunks

# Run validation checks
python validate_index.py --verify
```

## 📂 Project Structure

```
rag_enterprise_ai/
│
├── config/
│   ├── __init__.py
│   └── settings.py                 # Configuration management
│
├── ingestion/
│   ├── __init__.py
│   ├── document_loader.py           # Load PDF, DOCX, TXT
│   ├── preprocessor.py              # Text cleaning and normalization
│   ├── chunker.py                   # Recursive text splitting
│   ├── embeddings.py                # Sentence Transformers integration
│   ├── vector_store.py              # ChromaDB integration
│   └── pipeline.py                  # Orchestration
│
├── utils/
│   ├── __init__.py
│   ├── logger.py                    # Structured logging
│   └── document_hash.py             # Hashing and duplicate detection
│
├── storage/
│   └── chroma_db/                   # ChromaDB persistent storage (auto-created)
│
├── data/
│   ├── azure_security_policy.txt    # Sample document
│   ├── private_endpoint_sop.txt      # Sample document
│   └── network_guidelines.txt        # Sample document
│
├── tests/
│   ├── __init__.py
│   └── test_loader.py               # Unit tests
│
├── main.py                          # Entry point for ingestion
├── validate_index.py                # Validation and search
├── requirements.txt                 # Dependencies
├── .env.example                     # Environment template
├── .gitignore                       # Git ignore rules
└── README.md                        # This file
```

## 🔧 Configuration

Configuration is managed via `config/settings.py` using Pydantic.

### Key Settings

```python
# Embedding model
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
EMBEDDING_DEVICE = "cpu"  # or "cuda", "mps"

# Chunking
CHUNK_SIZE = 200  # tokens
CHUNK_OVERLAP = 40  # tokens

# ChromaDB
CHROMA_COLLECTION_NAME = "enterprise_documents"
CHROMA_PERSIST_DIR = "storage/chroma_db"

# Features
ENABLE_DUPLICATE_DETECTION = True
ENABLE_INCREMENTAL_INGESTION = True
```

Override via environment variables in `.env`:

```bash
cp .env.example .env
# Edit .env as needed
```

## 📊 Data Flow Example

### Input: Raw Document

```
Document: "azure_security_policy.txt"
Content: 5564 characters, ~1391 tokens
```

### After Preprocessing

```
Cleaned: 5200 characters (removed headers, normalized whitespace)
Reduction: 6.5%
```

### After Chunking

```
Chunks: 7 chunks created
Chunk 1: "Azure security best practices..." (247 tokens)
Chunk 2: "Organizations should implement..." (198 tokens)
...
Chunk 7: "Security is a continuous process..." (156 tokens)
```

### After Embedding

```
Embeddings: 7 × 384-dimensional vectors
Stored in: ChromaDB collection "enterprise_documents"
Total tokens indexed: 1391
```

### Search Query

```
Query: "What security controls should organizations implement?"
↓
Embedding: [0.023, -0.145, 0.089, ...] (384 dimensions)
↓
Similarity Search Results:
  1. Chunk 2: similarity=0.8234
  2. Chunk 1: similarity=0.7856
  3. Chunk 4: similarity=0.7124
```

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_loader.py -v

# Run with coverage
pytest tests/ --cov=ingestion --cov=utils
```

## 📝 Logging

Logs are written to both console and file:

```
logs/pipeline.log
```

Structured JSON logging includes:

```json
{
  "timestamp": "2024-12-17T10:30:00Z",
  "level": "INFO",
  "logger": "ingestion.pipeline",
  "message": "document_processed",
  "source": "azure_security_policy.txt",
  "chunks": 7,
  "tokens": 1391
}
```

View logs:

```bash
# Real-time log monitoring
tail -f logs/pipeline.log

# Pretty-print JSON logs
cat logs/pipeline.log | jq '.'
```

## 🔄 Incremental Ingestion

The pipeline automatically detects document changes:

1. **First Run**: All documents are processed
2. **Subsequent Runs**: Only changed documents are re-processed
3. **Deduplication**: Duplicate chunks are skipped

Metadata is stored in `storage/document_metadata.json`:

```json
{
  "documents": {
    "azure_security_policy.txt": {
      "hash": "abc123...",
      "ingested_at": "2024-12-17T10:30:00Z",
      "chunks_count": 7
    }
  }
}
```

## 🔍 Search Examples

### Basic Search

```bash
python validate_index.py --query "Azure security"
```

### Complex Queries

```bash
python validate_index.py --query "What are Network Security Groups?"
python validate_index.py --query "How should we implement Multi-Factor Authentication?"
python validate_index.py --query "Private endpoints eliminate public exposure"
```

### Batch Search

```bash
python validate_index.py --query "RBAC" --top-k 10
```

## 📈 Performance Characteristics

| Operation | Performance | Notes |
|-----------|-------------|-------|
| Document Loading | ~100 KB/s | Depends on format |
| Preprocessing | ~1 MB/s | Text normalization |
| Chunking | ~500 KB/s | Recursive splitting |
| Embedding (CPU) | ~50-100 texts/min | 384-dim vectors |
| Similarity Search | ~1-5 ms | Per query |
| Index Size | ~1 KB/chunk | In ChromaDB |

## 🛠️ Troubleshooting

### Issue: Import errors

```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade

# Verify installation
python -c "import chromadb; print(chromadb.__version__)"
```

### Issue: Out of memory on embedding

```bash
# Reduce batch size in config
EMBEDDING_BATCH_SIZE = 8  # Instead of default 32

# Or reduce chunk size
CHUNK_SIZE = 100  # Instead of 200
```

### Issue: ChromaDB not found

```bash
# ChromaDB persists to: storage/chroma_db/
# If corrupted, delete and re-ingest:
rm -rf storage/chroma_db/
python main.py --full
```

### Issue: Slow on first run

```bash
# First run downloads embedding model (~133 MB)
# Subsequent runs use cached model
# Check ~/.cache/huggingface/hub/
```

## 🚀 Next Steps: Azure Migration

This local pipeline is designed for easy Azure migration:

### Local → Azure Components

| Local | Azure | 
|-------|-------|
| File system documents | Azure Blob Storage |
| ChromaDB local storage | Azure AI Search |
| Sentence Transformers | Azure OpenAI Embeddings |
| CPU inference | GPU compute |
| structlog files | Azure Monitor Logs |

The modular architecture allows swapping components without changing the pipeline logic.

## 📚 Architecture Deep Dive

### Document Loader

Extracts text and metadata from multiple formats:

- **PDF**: Page numbers, text content, document properties
- **DOCX**: Paragraphs, tables, document metadata
- **TXT**: Plain text with encoding detection

### Text Preprocessor

Cleans text for optimal embedding quality:

1. Unicode normalization (smart quotes → regular)
2. Page number removal
3. Whitespace normalization
4. Encoding issue fixing
5. Domain term preservation

### Text Chunker

Implements recursive splitting strategy:

1. Try paragraph boundaries (double newlines)
2. If too large, split on sentences
3. If still too large, split on words
4. Apply overlap (40 tokens) for context

Target: 200 tokens per chunk (compatible with `all-MiniLM-L6-v2`)

### Embedding Model

Uses `all-MiniLM-L6-v2`:

- **Dimension**: 384
- **Training**: 1B+ sentence pairs
- **Performance**: ~1-5ms per text on CPU
- **Model Size**: ~133 MB
- **License**: MIT (fully open source)

Similarity search uses cosine distance.

### Vector Store

ChromaDB provides:

- In-memory and persistent modes
- SQL+Vector query language
- Automatic persistence
- Metadata filtering
- No external database needed

## 📄 License

This project is built for educational and enterprise use.

## 🤝 Contributing

Contributions welcome! Areas for enhancement:

- [ ] Support for more document formats (XLSX, PPT)
- [ ] Multi-language support
- [ ] Advanced deduplication strategies
- [ ] Performance optimizations
- [ ] Additional embedding models

## 📞 Support

For issues or questions:

1. Check logs: `tail -f logs/pipeline.log`
2. Run validation: `python validate_index.py --verify`
3. Review configuration: `python config/settings.py`

---

**Built with ❤️ for enterprise RAG systems**
# AI_Search_Engine
