"""
Document parsing module for various file formats.

This module provides functionality to parse PDF, Markdown, Word documents,
Excel files, PowerPoint presentations, and plain text files.
"""

import os
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import re

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Document processing libraries
try:
    from unstructured.partition.pdf import partition_pdf
    from unstructured.partition.md import partition_md
    from unstructured.partition.text import partition_text
    from unstructured.partition.docx import partition_docx
    from unstructured.partition.xlsx import partition_xlsx
    from unstructured.partition.pptx import partition_pptx
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    UNSTRUCTURED_AVAILABLE = False

try:
    import pdfminer
    from pdfminer.high_level import extract_text as pdf_extract_text
    PDFMINER_AVAILABLE = True
except ImportError:
    PDFMINER_AVAILABLE = False

from config import get_config

logger = logging.getLogger(__name__)


class DocumentParser:
    """
    A comprehensive document parser that supports multiple file formats.

    This class handles parsing of various document types and provides
    text chunking functionality for further processing.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the document parser.

        Args:
            config_path: Path to configuration file
        """
        self.config = get_config(config_path)
        self.supported_extensions = set(self.config.documents.supported_formats)

    def parse_file(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Parse a single document file.

        Args:
            file_path: Path to the document file

        Returns:
            List of document chunks with metadata

        Raises:
            ValueError: If file format is not supported
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        file_extension = Path(file_path).suffix.lower()

        if file_extension not in self.supported_extensions:
            raise ValueError(f"Unsupported file format: {file_extension}")

        logger.info(f"Parsing document: {file_path}")

        try:
            if file_extension == '.pdf':
                return self._parse_pdf(file_path)
            elif file_extension == '.md':
                return self._parse_markdown(file_path)
            elif file_extension == '.txt':
                return self._parse_text(file_path)
            elif file_extension == '.docx':
                return self._parse_docx(file_path)
            elif file_extension == '.xlsx':
                return self._parse_xlsx(file_path)
            elif file_extension == '.pptx':
                return self._parse_pptx(file_path)
            else:
                raise ValueError(f"Unsupported format: {file_extension}")

        except Exception as e:
            logger.error(f"Error parsing {file_path}: {str(e)}")
            raise

    def parse_directory(self, directory_path: str) -> List[Dict[str, Any]]:
        """
        Parse all supported documents in a directory.

        Args:
            directory_path: Path to directory containing documents

        Returns:
            List of all document chunks from all files
        """
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        all_chunks = []

        for file_path in Path(directory_path).rglob('*'):
            if file_path.suffix.lower() in self.supported_extensions:
                try:
                    chunks = self.parse_file(str(file_path))
                    all_chunks.extend(chunks)
                    logger.info(f"Parsed {file_path}: {len(chunks)} chunks")
                except Exception as e:
                    logger.warning(f"Failed to parse {file_path}: {str(e)}")
                    continue

        logger.info(f"Total chunks parsed: {len(all_chunks)}")
        return all_chunks

    def _parse_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse PDF file using available libraries."""
        chunks = []

        try:
            if UNSTRUCTURED_AVAILABLE:
                # Try unstructured first (better for complex PDFs)
                elements = partition_pdf(filename=file_path)
                text_content = "\n".join([elem.text for elem in elements if hasattr(elem, 'text')])
            elif PDFMINER_AVAILABLE:
                # Fallback to pdfminer
                text_content = pdf_extract_text(file_path)
            else:
                raise ImportError("No PDF parsing library available")

            chunks = self._create_chunks(text_content, file_path, "pdf")

        except Exception as e:
            logger.warning(f"PDF parsing failed, trying text extraction: {str(e)}")
            # Fallback: treat as text if possible
            try:
                with open(file_path, 'rb') as f:
                    content = f.read()
                    text_content = content.decode('utf-8', errors='ignore')
                    chunks = self._create_chunks(text_content, file_path, "pdf")
            except Exception as e2:
                logger.error(f"Failed to extract text from PDF: {str(e2)}")
                raise

        return chunks

    def _parse_markdown(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse Markdown file."""
        try:
            if UNSTRUCTURED_AVAILABLE:
                elements = partition_md(filename=file_path)
                text_content = "\n".join([elem.text for elem in elements if hasattr(elem, 'text')])
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text_content = f.read()

            return self._create_chunks(text_content, file_path, "markdown")

        except Exception as e:
            logger.error(f"Failed to parse markdown: {str(e)}")
            raise

    def _parse_text(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse plain text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text_content = f.read()

            return self._create_chunks(text_content, file_path, "text")

        except UnicodeDecodeError:
            # Try different encodings
            for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        text_content = f.read()
                    return self._create_chunks(text_content, file_path, "text")
                except UnicodeDecodeError:
                    continue

            raise ValueError(f"Could not decode text file: {file_path}")

        except Exception as e:
            logger.error(f"Failed to parse text file: {str(e)}")
            raise

    def _parse_docx(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse Word document."""
        try:
            if UNSTRUCTURED_AVAILABLE:
                elements = partition_docx(filename=file_path)
                text_content = "\n".join([elem.text for elem in elements if hasattr(elem, 'text')])
            else:
                # Basic fallback - you'd need python-docx for better parsing
                raise ImportError("python-docx or unstructured required for DOCX parsing")

            return self._create_chunks(text_content, file_path, "docx")

        except Exception as e:
            logger.error(f"Failed to parse DOCX: {str(e)}")
            raise

    def _parse_xlsx(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse Excel file."""
        try:
            if UNSTRUCTURED_AVAILABLE:
                elements = partition_xlsx(filename=file_path)
                text_content = "\n".join([elem.text for elem in elements if hasattr(elem, 'text')])
            else:
                # Basic fallback - you'd need openpyxl for better parsing
                raise ImportError("openpyxl or unstructured required for XLSX parsing")

            return self._create_chunks(text_content, file_path, "xlsx")

        except Exception as e:
            logger.error(f"Failed to parse XLSX: {str(e)}")
            raise

    def _parse_pptx(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse PowerPoint presentation."""
        try:
            if UNSTRUCTURED_AVAILABLE:
                elements = partition_pptx(filename=file_path)
                text_content = "\n".join([elem.text for elem in elements if hasattr(elem, 'text')])
            else:
                # Basic fallback - you'd need python-pptx for better parsing
                raise ImportError("python-pptx or unstructured required for PPTX parsing")

            return self._create_chunks(text_content, file_path, "pptx")

        except Exception as e:
            logger.error(f"Failed to parse PPTX: {str(e)}")
            raise

    def _create_chunks(self, text: str, file_path: str, file_type: str) -> List[Dict[str, Any]]:
        """
        Create text chunks from document content.

        Args:
            text: Full text content of the document
            file_path: Path to the source file
            file_type: Type of the file (pdf, markdown, etc.)

        Returns:
            List of text chunks with metadata
        """
        if not text.strip():
            return []

        chunk_size = self.config.documents.chunk_size
        chunk_overlap = self.config.documents.chunk_overlap

        # Clean and normalize text
        text = self._clean_text(text)

        # Split into words
        words = text.split()
        chunks = []

        for i in range(0, len(words), chunk_size - chunk_overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)

            if len(chunk_text.strip()) < 50:  # Skip very small chunks
                continue

            chunk_metadata = {
                "text": chunk_text,
                "source": file_path,
                "file_type": file_type,
                "chunk_id": f"{Path(file_path).stem}_chunk_{len(chunks)}",
                "start_word": i,
                "end_word": min(i + chunk_size, len(words)),
                "word_count": len(chunk_words),
                "char_count": len(chunk_text)
            }

            chunks.append(chunk_metadata)

        return chunks

    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text content.

        Args:
            text: Raw text content

        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)

        # Remove control characters except newlines and tabs
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]', '', text)

        # Normalize quotes
        text = re.sub(r'["\u201c\u201d]', '"', text)  # Normalize double quotes
        text = re.sub(r'[\'\u2018\u2019]', "'", text)  # Normalize single quotes

        return text.strip()


def main():
    """Example usage of the DocumentParser."""
    logging.basicConfig(level=logging.INFO)

    parser = DocumentParser()

    # Parse a single file
    try:
        chunks = parser.parse_file("documents/sample.md")
        print(f"Parsed {len(chunks)} chunks from sample.md")

        if chunks:
            print("First chunk preview:")
            print(f"Text: {chunks[0]['text'][:200]}...")
            print(f"Metadata: {chunks[0]['chunk_id']}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
