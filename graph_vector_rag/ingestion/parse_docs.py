"""
Document Parsing Module

Extracts text content from various document formats and splits into chunks.
Supports PDF, Markdown, and plain text files.
"""

import os
from typing import List, Dict, Any
import yaml
from pathlib import Path
import re

# PDF parsing
from pdfminer.high_level import extract_text

# Markdown parsing
import markdown


def load_config() -> Dict[str, Any]:
    """
    Load configuration from config.yaml

    Returns:
        Dict containing configuration parameters
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def parse_pdf(file_path: str) -> str:
    """
    Extract text from PDF file using pdfminer.six

    Args:
        file_path: Path to PDF file

    Returns:
        Extracted text content
    """
    try:
        text = extract_text(file_path)
        return text.strip()
    except Exception as e:
        print(f"Error parsing PDF {file_path}: {e}")
        return ""


def parse_markdown(file_path: str) -> str:
    """
    Extract text from Markdown file

    Args:
        file_path: Path to Markdown file

    Returns:
        Extracted text content (HTML converted to plain text)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            md_content = f.read()

        # Convert to HTML then strip tags for plain text
        html = markdown.markdown(md_content)
        # Simple HTML tag removal (in production, use html.parser or lxml)
        text = re.sub(r'<[^>]+>', '', html)
        return text.strip()
    except Exception as e:
        print(f"Error parsing Markdown {file_path}: {e}")
        return ""


def parse_text(file_path: str) -> str:
    """
    Extract text from plain text file

    Args:
        file_path: Path to text file

    Returns:
        File content
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception as e:
        print(f"Error parsing text file {file_path}: {e}")
        return ""


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks

    Args:
        text: Full text content
        chunk_size: Maximum characters per chunk
        overlap: Characters to overlap between chunks

    Returns:
        List of text chunks
    """
    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # If this isn't the last chunk, try to end at a sentence boundary
        if end < len(text):
            # Look for sentence endings within the last 100 characters
            lookback = min(100, chunk_size // 2)
            sentence_end = text.rfind('.', end - lookback, end)
            if sentence_end > start:
                end = sentence_end + 1
            else:
                # Try other sentence endings
                for punct in ['! ', '? ', '\n\n']:
                    pos = text.rfind(punct, end - lookback, end)
                    if pos > start:
                        end = pos + len(punct)
                        break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move start position with overlap
        start = max(start + 1, end - overlap)

    return chunks


def process_documents() -> List[Dict[str, Any]]:
    """
    Process all documents in the configured documents directory

    Returns:
        List of document chunks with metadata
    """
    config = load_config()
    docs_dir = Path(config['documents_dir'])

    if not docs_dir.exists():
        print(f"Documents directory {docs_dir} does not exist")
        return []

    all_chunks = []
    chunk_id = 0

    # Supported file extensions
    extensions = {
        '.pdf': parse_pdf,
        '.md': parse_markdown,
        '.txt': parse_text,
        '.markdown': parse_markdown
    }

    # Process all files recursively
    for file_path in docs_dir.rglob('*'):
        if file_path.suffix.lower() in extensions:
            print(f"Processing {file_path}")

            # Parse the document
            text = extensions[file_path.suffix.lower()](str(file_path))

            if not text:
                continue

            # Create chunks
            chunks = chunk_text(
                text,
                chunk_size=config['chunk_size'],
                overlap=config['chunk_overlap']
            )

            # Add metadata to each chunk
            for i, chunk in enumerate(chunks):
                chunk_data = {
                    'id': chunk_id,
                    'content': chunk,
                    'source_file': str(file_path.relative_to(docs_dir)),
                    'chunk_index': i,
                    'total_chunks': len(chunks)
                }
                all_chunks.append(chunk_data)
                chunk_id += 1

    print(f"Processed {len(all_chunks)} chunks from {len(set(c['source_file'] for c in all_chunks))} documents")
    return all_chunks


if __name__ == "__main__":
    # Example usage
    chunks = process_documents()
    if chunks:
        print("Sample chunk:")
        print(chunks[0])
    else:
        print("No documents found or processed")
