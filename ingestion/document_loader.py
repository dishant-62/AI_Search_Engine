"""
Document Loader Module
======================
Loads documents in multiple formats (PDF, DOCX, TXT) and extracts text + metadata.

Architecture Decision:
- Use PyPDF2 for PDFs (extract text and page info)
- Use python-docx for DOCX (preserve structure)
- Use plain text for TXT files
- Return structured DocumentNode objects with metadata
- Track source filename and page numbers for retrieval context
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from docx import Document as DocxDocument
from PyPDF2 import PdfReader

from config.settings import get_config
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentNode:
    """
    Represents a document with its metadata.
    
    This is the fundamental unit of data in our ingestion pipeline.
    Each DocumentNode will eventually be split into chunks and embedded.
    
    Attributes:
        content: Extracted text from the document
        source: Original filename
        source_path: Full path to the original file
        doc_type: File format (pdf, docx, txt)
        page_count: Total pages (for PDFs), None for other formats
        total_tokens: Approximate token count using simple heuristic
        metadata: Additional metadata (page ranges, sections, etc.)
    """
    
    content: str
    source: str
    source_path: Path
    doc_type: str
    page_count: Optional[int] = None
    total_tokens: int = 0
    metadata: dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Calculate token count after initialization."""
        # Simple heuristic: average 4 chars per token
        # (GPT/LLM models use ~4 chars per token on average)
        self.total_tokens = len(self.content) // 4
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "content": self.content,
            "source": self.source,
            "source_path": str(self.source_path),
            "doc_type": self.doc_type,
            "page_count": self.page_count,
            "total_tokens": self.total_tokens,
            "metadata": self.metadata
        }
    
    def __repr__(self) -> str:
        return (
            f"DocumentNode(source={self.source}, doc_type={self.doc_type}, "
            f"tokens={self.total_tokens}, pages={self.page_count})"
        )


class DocumentLoader:
    """
    Loads documents from disk in multiple formats.
    
    Supported formats:
    - PDF (.pdf)
    - Microsoft Word (.docx)
    - Plain Text (.txt)
    
    Design principles:
    - Each document is loaded completely (not streamed)
    - Metadata is extracted and preserved
    - Errors are logged but don't stop processing
    - Returns DocumentNode objects with structured data
    """
    
    def __init__(self, config=None):
        """
        Initialize document loader.
        
        Args:
            config: PipelineConfig instance. If None, uses get_config()
        """
        self.config = config or get_config()
        self.supported_formats = set(self.config.documents.supported_formats)
        self.max_file_size = self.config.documents.max_file_size_mb * 1024 * 1024
        
        logger.info(
            "loader_initialized",
            formats=list(self.supported_formats),
            max_size_mb=self.config.documents.max_file_size_mb
        )
    
    def load_document(self, file_path: Path) -> Optional[DocumentNode]:
        """
        Load a single document from disk.
        
        This is the main entry point. It:
        1. Validates file exists and is readable
        2. Checks file size
        3. Routes to appropriate format handler
        4. Returns structured DocumentNode
        
        Args:
            file_path: Path to document file
            
        Returns:
            DocumentNode if successful, None if loading failed
        """
        try:
            # Validate file
            if not file_path.exists():
                logger.error("file_not_found", path=str(file_path))
                return None
            
            if not file_path.is_file():
                logger.error("not_a_file", path=str(file_path))
                return None
            
            file_size = file_path.stat().st_size
            if file_size > self.max_file_size:
                logger.error(
                    "file_too_large",
                    path=str(file_path),
                    size_mb=file_size / 1024 / 1024
                )
                return None
            
            # Route to appropriate handler
            suffix = file_path.suffix.lower()
            
            if suffix == ".pdf":
                return self._load_pdf(file_path)
            elif suffix == ".docx":
                return self._load_docx(file_path)
            elif suffix == ".txt":
                return self._load_txt(file_path)
            else:
                logger.error("unsupported_format", path=str(file_path), format=suffix)
                return None
                
        except Exception as e:
            logger.error(
                "document_load_failed",
                path=str(file_path),
                error=str(e)
            )
            return None
    
    def _load_pdf(self, file_path: Path) -> Optional[DocumentNode]:
        """
        Load PDF document using PyPDF2.
        
        Extracts:
        - Text from all pages
        - Page count
        - Metadata from PDF properties
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            DocumentNode with PDF content and metadata
        """
        try:
            reader = PdfReader(file_path)
            page_count = len(reader.pages)
            
            # Extract text from all pages
            content_parts = []
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text:
                    # Mark page boundaries for context preservation
                    content_parts.append(f"[Page {page_num}]\n{text}")
            
            content = "\n\n".join(content_parts)
            
            # Extract PDF metadata
            metadata = {}
            if reader.metadata:
                metadata = {
                    "title": reader.metadata.get("/Title"),
                    "author": reader.metadata.get("/Author"),
                    "subject": reader.metadata.get("/Subject"),
                    "creator": reader.metadata.get("/Creator"),
                }
                # Remove None values
                metadata = {k: v for k, v in metadata.items() if v}
            
            metadata["page_count"] = page_count
            
            logger.info(
                "pdf_loaded",
                filename=file_path.name,
                pages=page_count,
                size_bytes=file_path.stat().st_size
            )
            
            return DocumentNode(
                content=content,
                source=file_path.name,
                source_path=file_path,
                doc_type="pdf",
                page_count=page_count,
                metadata=metadata
            )
            
        except Exception as e:
            logger.error(
                "pdf_load_error",
                filename=file_path.name,
                error=str(e)
            )
            return None
    
    def _load_docx(self, file_path: Path) -> Optional[DocumentNode]:
        """
        Load DOCX document using python-docx.
        
        Extracts:
        - Text from all paragraphs
        - Core properties (title, author, etc.)
        
        Args:
            file_path: Path to DOCX file
            
        Returns:
            DocumentNode with DOCX content and metadata
        """
        try:
            doc = DocxDocument(file_path)
            
            # Extract text from all paragraphs
            content_parts = []
            for para in doc.paragraphs:
                if para.text.strip():
                    content_parts.append(para.text)
            
            # Extract tables as text
            for table in doc.tables:
                table_text = []
                for row in table.rows:
                    row_text = " | ".join(cell.text for cell in row.cells)
                    table_text.append(row_text)
                content_parts.append("\n".join(table_text))
            
            content = "\n\n".join(content_parts)
            
            # Extract document properties
            metadata = {}
            if doc.core_properties:
                props = doc.core_properties
                metadata = {
                    "title": props.title,
                    "author": props.author,
                    "subject": props.subject,
                    "created": str(props.created) if props.created else None,
                    "modified": str(props.modified) if props.modified else None,
                }
                # Remove None values
                metadata = {k: v for k, v in metadata.items() if v}
            
            logger.info(
                "docx_loaded",
                filename=file_path.name,
                paragraphs=len(doc.paragraphs),
                tables=len(doc.tables),
                size_bytes=file_path.stat().st_size
            )
            
            return DocumentNode(
                content=content,
                source=file_path.name,
                source_path=file_path,
                doc_type="docx",
                metadata=metadata
            )
            
        except Exception as e:
            logger.error(
                "docx_load_error",
                filename=file_path.name,
                error=str(e)
            )
            return None
    
    def _load_txt(self, file_path: Path) -> Optional[DocumentNode]:
        """
        Load plain text document.
        
        Args:
            file_path: Path to TXT file
            
        Returns:
            DocumentNode with text content
        """
        try:
            content = file_path.read_text(encoding="utf-8")
            
            logger.info(
                "txt_loaded",
                filename=file_path.name,
                size_bytes=file_path.stat().st_size
            )
            
            return DocumentNode(
                content=content,
                source=file_path.name,
                source_path=file_path,
                doc_type="txt",
                metadata={"encoding": "utf-8"}
            )
            
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                content = file_path.read_text(encoding="latin-1")
                logger.info(
                    "txt_loaded",
                    filename=file_path.name,
                    encoding="latin-1"
                )
                return DocumentNode(
                    content=content,
                    source=file_path.name,
                    source_path=file_path,
                    doc_type="txt",
                    metadata={"encoding": "latin-1"}
                )
            except Exception as e:
                logger.error(
                    "txt_load_error",
                    filename=file_path.name,
                    error=str(e)
                )
                return None
        
        except Exception as e:
            logger.error(
                "txt_load_error",
                filename=file_path.name,
                error=str(e)
            )
            return None
    
    def load_documents_from_directory(self, directory: Optional[Path] = None) -> List[DocumentNode]:
        """
        Load all supported documents from a directory.
        
        Recursively scans directory for supported file types
        and loads each one.
        
        Args:
            directory: Directory to scan. If None, uses config data_directory
            
        Returns:
            List of successfully loaded DocumentNodes
        """
        if directory is None:
            directory = self.config.data_dir
        
        if not directory.exists():
            logger.warning("directory_not_found", path=str(directory))
            return []
        
        documents = []
        file_count = 0
        
        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                file_count += 1
                doc = self.load_document(file_path)
                if doc:
                    documents.append(doc)
        
        logger.info(
            "directory_scan_complete",
            path=str(directory),
            files_found=file_count,
            files_loaded=len(documents)
        )
        
        return documents


if __name__ == "__main__":
    # Test document loading
    loader = DocumentLoader()
    config = get_config()
    
    print("\n" + "=" * 60)
    print("DOCUMENT LOADER TEST")
    print("=" * 60 + "\n")
    
    # Create test documents
    data_dir = config.data_dir
    
    # Test TXT file
    txt_file = data_dir / "sample_policy.txt"
    txt_file.write_text("This is a sample security policy.\nIt contains important information.\n")
    
    # Load test document
    doc = loader.load_document(txt_file)
    if doc:
        print(f"✓ Loaded: {doc}")
        print(f"  Content length: {len(doc.content)} characters")
        print(f"  Estimated tokens: {doc.total_tokens}")
        print(f"  Metadata: {doc.metadata}\n")
    
    # Test directory loading
    documents = loader.load_documents_from_directory()
    print(f"✓ Loaded {len(documents)} document(s) from {data_dir}")
    for doc in documents:
        print(f"  - {doc}")
