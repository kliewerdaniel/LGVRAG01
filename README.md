# Graph + Vector Retrieval-Augmented Generation (RAG) System

A fully local RAG system that combines graph-based knowledge representation with vector similarity search for enhanced retrieval and reasoning.

## Features

- **Document Ingestion**: Supports PDF, Markdown, and plain text files
- **Knowledge Graph Construction**: Automatically extracts entities and relationships using local LLMs
- **Vector Embeddings**: Generates embeddings locally for semantic similarity search
- **Hybrid Retrieval**: Combines graph traversal with vector similarity for optimal results
- **Local LLM Inference**: Uses local language models for answer generation
- **REST API**: FastAPI endpoint for querying the system
- **Visualization**: Optional graph visualization using NetworkX and PyVis

## Architecture

The system is organized into modular components:

- **ingestion/**: Document parsing and preprocessing
- **db/**: HelixDB integration and data management
- **rag/**: Retrieval and generation logic
- **api/**: FastAPI endpoints and server
- **config.yaml**: Configuration management
- **requirements.txt**: Python dependencies

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install and start local LLM (Ollama example):**
   ```bash
   ollama pull llama2:7b
   ollama serve
   ```

3. **Place documents in `documents/` directory**

4. **Ingest documents:**
   ```bash
   python db/ingest_data.py
   ```

5. **Start the API server:**
   ```bash
   python api/main.py
   ```

6. **Query the system:**
   ```bash
   curl -X POST "http://localhost:8000/query" -H "Content-Type: application/json" -d '{"query": "Your question here"}'
   ```

## Configuration

Edit `config.yaml` to customize:
- Model settings (embedding and LLM models)
- Database paths
- Chunking parameters
- API settings

## Local-Only Design

This system is designed to run entirely locally:
- No external API calls
- All models and embeddings are local
- Data stays on your machine
- Full privacy and control

## Development

See `ledger.md` for detailed development progress and implementation notes.
