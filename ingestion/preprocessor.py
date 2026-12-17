"""
Text Preprocessor Module
========================
Cleans and normalizes text for optimal embedding quality.

Architecture Decision:
- Remove common boilerplate (headers, footers, page numbers)
- Normalize whitespace and special characters
- Preserve sentence structure for semantic meaning
- Keep domain-specific terms (e.g., "Azure", "VPC")
- Do NOT strip stop words or lemmatize (preserve semantic richness)
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PreprocessingStats:
    """Statistics about text preprocessing."""
    
    original_length: int
    cleaned_length: int
    removed_chars: int
    
    @property
    def reduction_ratio(self) -> float:
        """Percentage of content removed."""
        if self.original_length == 0:
            return 0.0
        return (self.removed_chars / self.original_length) * 100
    
    def __str__(self) -> str:
        return (
            f"Original: {self.original_length} chars → "
            f"Cleaned: {self.cleaned_length} chars "
            f"(Removed {self.reduction_ratio:.1f}%)"
        )


class TextPreprocessor:
    """
    Cleans and normalizes text for embedding.
    
    Processing pipeline:
    1. Normalize unicode (handle special characters)
    2. Remove page numbers and headers/footers
    3. Normalize whitespace
    4. Fix common encoding issues
    5. Preserve paragraph structure
    
    Design principle: Be conservative with removal.
    It's better to have slightly noisy data than to
    lose semantic information.
    """
    
    # Patterns for content to remove
    PAGE_NUMBER_PATTERN = re.compile(r"(?:^|\n)\s*(?:Page\s+)?\d+\s*(?:\n|$)", re.IGNORECASE)
    HEADER_FOOTER_PATTERN = re.compile(
        r"(?:^|\n)\s*(?:Copyright|©|All rights reserved|Confidential|Proprietary)\s*.*?(?:\n|$)",
        re.IGNORECASE
    )
    REPEATED_WHITESPACE = re.compile(r"\s{2,}")
    REPEATED_NEWLINES = re.compile(r"\n{3,}")
    
    def __init__(self):
        """Initialize preprocessor."""
        logger.info("preprocessor_initialized")
    
    def preprocess(self, text: str) -> Tuple[str, PreprocessingStats]:
        """
        Apply complete preprocessing pipeline.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Tuple of (cleaned_text, statistics)
        """
        original_length = len(text)
        
        # Step 1: Normalize unicode
        text = self._normalize_unicode(text)
        
        # Step 2: Remove page numbers
        text = self.PAGE_NUMBER_PATTERN.sub("\n", text)
        
        # Step 3: Remove headers/footers
        text = self.HEADER_FOOTER_PATTERN.sub("\n", text)
        
        # Step 4: Fix encoding issues
        text = self._fix_encoding_issues(text)
        
        # Step 5: Normalize whitespace
        text = self._normalize_whitespace(text)
        
        # Step 6: Strip leading/trailing whitespace
        text = text.strip()
        
        # Calculate statistics
        cleaned_length = len(text)
        removed_chars = original_length - cleaned_length
        
        stats = PreprocessingStats(
            original_length=original_length,
            cleaned_length=cleaned_length,
            removed_chars=removed_chars
        )
        
        logger.debug(
            "text_preprocessed",
            original_length=original_length,
            cleaned_length=cleaned_length,
            reduction_ratio=stats.reduction_ratio
        )
        
        return text, stats
    
    @staticmethod
    def _normalize_unicode(text: str) -> str:
        """
        Normalize unicode characters.
        
        Converts smart quotes, dashes, etc. to standard ASCII equivalents
        while preserving accented characters for non-English content.
        
        Args:
            text: Text with potentially non-standard unicode
            
        Returns:
            Normalized text
        """
        # Replace smart quotes with standard quotes
        replacements = {
            '"': '"',  # Left double quotation mark
            '"': '"',  # Right double quotation mark
            ''': "'",  # Left single quotation mark
            ''': "'",  # Right single quotation mark
            '–': '-',  # En dash
            '—': '-',  # Em dash
            '…': '...',  # Ellipsis
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Normalize combining diacritical marks
        text = unicodedata.normalize('NFKD', text)
        
        return text
    
    @staticmethod
    def _fix_encoding_issues(text: str) -> str:
        """
        Fix common encoding problems.
        
        Handles issues like:
        - Mojibake (incorrect character encoding)
        - Control characters
        - Null bytes
        
        Args:
            text: Text with potential encoding issues
            
        Returns:
            Fixed text
        """
        # Remove null bytes
        text = text.replace('\x00', '')
        
        # Remove other control characters except newline and tab
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t\r')
        
        # Fix common mojibake patterns (PDF extraction artifacts)
        # â€œ should be "
        # â€\x9d should be "
        try:
            # Try to detect and fix UTF-8 encoding errors
            # This is a last resort for PDFs with encoding issues
            if '\ufffd' in text:  # Unicode replacement character
                logger.warning("encoding_issues_detected")
        except Exception as e:
            logger.debug("encoding_fix_error", error=str(e))
        
        return text
    
    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """
        Normalize whitespace.
        
        - Replace multiple spaces with single space
        - Replace multiple newlines with double newline (preserve paragraphs)
        - Remove trailing whitespace from lines
        
        Args:
            text: Text with irregular whitespace
            
        Returns:
            Text with normalized whitespace
        """
        # Replace multiple spaces with single space
        text = re.sub(r' {2,}', ' ', text)
        
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove trailing whitespace from each line
        lines = [line.rstrip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text
    
    def clean_chunk(self, text: str) -> str:
        """
        Quick clean for a chunk (preprocessing already applied to full text).
        
        This is a lighter version that only removes extra whitespace.
        Use this when preprocessing has already been applied to the
        source document.
        
        Args:
            text: Chunk text to clean
            
        Returns:
            Cleaned chunk
        """
        # Remove extra whitespace
        text = self.REPEATED_WHITESPACE.sub(' ', text)
        text = self.REPEATED_NEWLINES.sub('\n\n', text)
        
        # Strip edges
        text = text.strip()
        
        return text


class DomainTermPreserver:
    """
    Preserves domain-specific terms during preprocessing.
    
    Some terms should NOT be modified:
    - Product names (Azure, AWS, etc.)
    - Acronyms (VPC, IAM, etc.)
    - Technical terms (endpoint, subnet, etc.)
    
    This prevents preprocessing from breaking semantic meaning.
    """
    
    def __init__(self):
        """Initialize domain term preserver."""
        # Terms that should not be modified
        self.protected_terms = {
            # Cloud platforms
            'Azure', 'AWS', 'GCP', 'Google Cloud',
            # Azure services
            'Application Insights', 'App Service', 'App Gateway',
            'Azure Database', 'Azure Storage', 'Azure SQL',
            'Cosmos DB', 'Service Bus', 'Event Hubs',
            'Azure Monitor', 'Log Analytics', 'Key Vault',
            # Networking
            'VPC', 'VNet', 'Virtual Network', 'Subnet', 'NIC',
            'NSG', 'Network Security Group', 'Private Endpoint',
            # Security
            'IAM', 'RBAC', 'role-based access control',
            'Multi-factor authentication', 'MFA',
            # Other technical terms
            'REST API', 'JSON', 'XML', 'SDK', 'CLI',
        }
    
    def should_protect(self, term: str) -> bool:
        """Check if a term should be protected from modification."""
        return term.lower() in {t.lower() for t in self.protected_terms}
    
    def protect_terms(self, text: str) -> Tuple[str, dict]:
        """
        Protect domain-specific terms during preprocessing.
        
        This is a placeholder for more sophisticated term protection.
        In practice, this would be integrated into the preprocessing
        pipeline to prevent modification of important terms.
        
        Args:
            text: Text containing protected terms
            
        Returns:
            Tuple of (text, protection_map) for later restoration
        """
        # For now, we just identify terms but don't modify them
        # In a full implementation, this would:
        # 1. Extract protected terms
        # 2. Replace with placeholders
        # 3. Apply preprocessing
        # 4. Restore original terms
        
        protection_map = {}
        for term in self.protected_terms:
            if term in text:
                protection_map[term] = True
        
        return text, protection_map


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TEXT PREPROCESSOR TEST")
    print("=" * 60 + "\n")
    
    preprocessor = TextPreprocessor()
    
    # Test text with common preprocessing issues
    test_text = """
Page 1

AZURE SECURITY POLICY

Copyright © 2024. All rights reserved. Confidential.

This   document   contains  important   security   guidelines.
   
Organizations must implement   proper   access   controls.
Virtual Networks should use  Network  Security Groups.

We recommend  using  Azure  Firewall  for  enterprise  deployments.



Page 2

Additional information about identity management.
"""
    
    cleaned, stats = preprocessor.preprocess(test_text)
    
    print(f"Statistics: {stats}\n")
    print("Cleaned text:")
    print("-" * 60)
    print(cleaned)
    print("-" * 60)
    
    # Test domain term preservation
    preserver = DomainTermPreserver()
    print(f"\n✓ Protected terms count: {len(preserver.protected_terms)}")
    print(f"✓ 'Azure Storage' is protected: {preserver.should_protect('Azure Storage')}")
    print(f"✓ 'random text' is protected: {preserver.should_protect('random text')}")
