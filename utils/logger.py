"""
Structured Logging Module
==========================
Provides structured logging using structlog for better observability.

Architecture Decision:
- Use structlog for structured, JSON-compatible logging
- Bind context (document_id, chunk_id, batch_id) to log records
- Support both console and file output
- Include timing information for performance monitoring
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import structlog

from config.settings import PipelineConfig, get_config


def setup_logging(config: Optional[PipelineConfig] = None) -> None:
    """
    Configure structured logging for the application.
    
    This function:
    1. Creates log directories if they don't exist
    2. Sets up console and file handlers
    3. Configures structlog with JSON formatting
    4. Binds context processors for automatic metadata
    
    Args:
        config: PipelineConfig instance. If None, uses get_config()
        
    Example:
        >>> setup_logging()
        >>> logger = get_logger(__name__)
        >>> logger.info("document_loaded", doc_id="doc-123", pages=10)
    """
    if config is None:
        config = get_config()
    
    # Create log directory
    config.log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure standard logging (stdlib)
    log_level = getattr(logging, config.logging.log_level, logging.INFO)
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        config.logging.log_file,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5
    )
    file_handler.setLevel(log_level)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    
    # Format strings
    if config.logging.log_format == "json":
        formatter = logging.Formatter(
            "%(message)s"  # structlog handles formatting
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Get root logger and add handlers
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    if config.logging.enable_console:
        root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.typing.FilteringBoundLogger:
    """
    Get a structlog logger instance.
    
    Args:
        name: Logger name, typically __name__
        
    Returns:
        A structlog logger instance
        
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("processing_chunk", chunk_id="ch-001", tokens=250)
    """
    return structlog.get_logger(name)


class LogContextManager:
    """
    Context manager for binding logging context.
    
    Automatically binds and unbinds context variables for a scope,
    useful for tracking batch operations, document processing, etc.
    
    Example:
        >>> logger = get_logger(__name__)
        >>> with LogContextManager(logger, batch_id="batch-001", doc_count=5):
        ...     logger.info("batch_started")
        ...     for doc in documents:
        ...         with LogContextManager(logger, doc_id=doc.id):
        ...             logger.info("doc_processing")
    """
    
    def __init__(self, logger: structlog.typing.FilteringBoundLogger, **context):
        """
        Initialize context manager with logger and context dict.
        
        Args:
            logger: structlog logger instance
            **context: Key-value pairs to bind to log records
        """
        self.logger = logger
        self.context = context
        self.bound_logger = None
    
    def __enter__(self) -> structlog.typing.FilteringBoundLogger:
        """Bind context and return logger."""
        self.bound_logger = self.logger.bind(**self.context)
        return self.bound_logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Unbind context."""
        if exc_type is not None:
            self.bound_logger.error(
                "exception_in_context",
                exc_type=exc_type.__name__,
                exc_message=str(exc_val)
            )
        self.bound_logger.unbind(*self.context.keys())


def log_performance(logger: structlog.typing.FilteringBoundLogger, operation: str):
    """
    Decorator to log operation timing and results.
    
    Example:
        >>> @log_performance(logger, "embedding_generation")
        ... def generate_embeddings(texts):
        ...     return embeddings
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            import time
            start = time.time()
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start
                logger.info(
                    f"{operation}_completed",
                    duration_seconds=duration,
                    success=True
                )
                return result
            except Exception as e:
                duration = time.time() - start
                logger.error(
                    f"{operation}_failed",
                    duration_seconds=duration,
                    error=str(e)
                )
                raise
        return wrapper
    return decorator


if __name__ == "__main__":
    # Test logging setup
    setup_logging()
    logger = get_logger(__name__)
    
    print("\n" + "=" * 60)
    print("TESTING STRUCTURED LOGGING")
    print("=" * 60 + "\n")
    
    logger.info("logger_initialized", version="1.0")
    
    with LogContextManager(logger, batch_id="batch-001", doc_count=3):
        logger.info("batch_started")
        for i in range(2):
            with LogContextManager(logger, doc_id=f"doc-{i}", pages=10):
                logger.info("document_processing")
                logger.debug("processing_detail", step="extraction")
    
    print("\n✓ Logging test completed! Check logs/pipeline.log for file output.")
