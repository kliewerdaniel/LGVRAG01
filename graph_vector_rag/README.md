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
   python -m db.ingest_data
   ```

5. **Start the API server:**
   ```bash
   python -m api.main
   ```

6. **Query the system:**
   ```bash
   curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "Your question here"}'
   ```

## API Endpoints

### Query the System
```bash
POST /query
Content-Type: application/json

{
  "query": "What is machine learning?",
  "top_k": 5,
  "include_entities": true
}
```

### Ingest Documents
```bash
POST /ingest
Content-Type: application/x-www-form-urlencoded

file_path=documents/sample.md
```

### Upload and Ingest
```bash
POST /upload
Content-Type: multipart/form-data

file: @document.pdf
```

### System Statistics
```bash
GET /stats
```

### Health Check
```bash
GET /health
```

## Configuration

Edit `config.yaml` to customize:
- Model settings (embedding and LLM models)
- Database paths
- Chunking parameters
- API settings

### Key Configuration Options

```yaml
# Embedding model (local only)
embeddings:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  batch_size: 32
  device: "cpu"

# Local LLM settings
llm:
  base_url: "http://localhost:11434"
  model_name: "llama2:7b"
  temperature: 0.1

# Hybrid retrieval settings
retrieval:
  vector_top_k: 5
  graph_depth: 2
  hybrid_alpha: 0.7  # Balance between vector and graph search
```

## Local-Only Design

This system is designed to run entirely locally:
- No external API calls
- All models and embeddings are local
- Data stays on your machine
- Full privacy and control

## Project Structure

```
graph_vector_rag/
├── ingestion/           # Document parsing and preprocessing
│   ├── parse_docs.py   # Multi-format document parser
│   ├── extract_relations.py  # Entity and relationship extraction
│   └── embeddings.py   # Local embedding generation
├── db/                 # Database and storage
│   ├── helix_interface.py   # HelixDB operations
│   └── ingest_data.py  # Data ingestion pipeline
├── rag/                # Retrieval and generation
│   ├── retrieve.py     # Hybrid retrieval system
│   └── generate_answer.py   # Local LLM answer generation
├── api/                # REST API
│   └── main.py         # FastAPI application
├── config.yaml         # Configuration settings
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Development

See `ledger.md` for detailed development progress and implementation notes.

## Requirements

- Python 3.8+
- Local LLM server (Ollama recommended)
- Sufficient RAM for embedding models
- Storage space for documents and database

## License

This project is designed for local, private use with full data control.
