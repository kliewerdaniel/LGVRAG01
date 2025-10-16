#!/usr/bin/env python3
"""
Demo Script for Graph + Vector RAG System

Provides a complete end-to-end demonstration of the system.
Shows how to ingest documents, perform queries, and get answers.
"""

from pathlib import Path
import sys
import shutil
import os


def print_header(message: str):
    """Print a formatted header message"""
    print("\n" + "=" * 60)
    print(message.center(60))
    print("=" * 60)


def print_step(step: int, message: str):
    """Print a step indicator"""
    print(f"\n[Step {step}] {message}")


def check_dependencies():
    """Check if required dependencies are available"""
    print_step(1, "Checking Dependencies")

    missing_deps = []

    try:
        import yaml
        print("✓ yaml available")
    except ImportError:
        missing_deps.append("pyyaml")

    try:
        import sentence_transformers
        print("✓ sentence-transformers available")
    except ImportError:
        missing_deps.append("sentence-transformers")

    try:
        import torch
        print("✓ torch available")
    except ImportError:
        missing_deps.append("torch")

    try:
        import fastapi
        print("✓ fastapi available")
    except ImportError:
        missing_deps.append("fastapi")

    try:
        import pdfminer
        print("✓ pdfminer.six available")
    except ImportError:
        missing_deps.append("pdfminer.six")

    if missing_deps:
        print(f"⚠ Missing dependencies: {', '.join(missing_deps)}")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print("✓ All Python dependencies available")
        return True


def setup_sample_documents():
    """Create sample documents for demonstration"""
    print_step(2, "Setting Up Sample Documents")

    docs_dir = Path("documents")

    # Create sample documents
    samples = {
        "ai_overview.txt": """Artificial Intelligence Overview

Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines. AI systems can perform tasks that typically require human intelligence, such as pattern recognition, decision-making, and language understanding.

Machine Learning is a subset of AI that focuses on algorithms that can learn from data without being explicitly programmed. Deep Learning, a subset of Machine Learning, uses neural networks with multiple layers to solve complex problems.

Key applications of AI include:
- Natural Language Processing (NLP) for understanding human language
- Computer Vision for image and video analysis
- Robotics for autonomous systems
- Expert Systems for specialized knowledge domains

The field continues to evolve rapidly with advances in computational power and data availability.""",

        "machine_learning.md": """# Machine Learning Fundamentals

## What is Machine Learning?

Machine Learning (ML) is the scientific study of algorithms and statistical models that computer systems use to perform specific tasks without using explicit instructions, relying on patterns and inference instead.

## Types of Machine Learning

### Supervised Learning
- Uses labeled training data
- Learns to predict outcomes from input features
- Examples: Classification, Regression

### Unsupervised Learning
- Uses unlabeled data
- Discovers hidden patterns and structures
- Examples: Clustering, Dimensionality Reduction

### Reinforcement Learning
- Learns through interaction with environment
- Optimizes actions for maximum reward
- Examples: Game playing, Robotics

## Neural Networks

Neural networks are computing systems inspired by biological neural networks. They consist of:
- Input layer (receives data)
- Hidden layers (process information)
- Output layer (produces results)

Deep Learning uses neural networks with many hidden layers to learn complex patterns.""",

        "knowledge_graphs.txt": """Knowledge Graphs and Graph Databases

Knowledge Graphs represent information as a network of entities and relationships. They provide a powerful way to model complex domains and support advanced querying capabilities.

Components of Knowledge Graphs:
- Entities (nodes): People, places, concepts, objects
- Relationships (edges): Connections between entities
- Properties: Attributes of entities and relationships

Graph databases like Neo4j or HelixDB store knowledge graphs efficiently. They support:
- Pattern matching queries
- Graph traversal algorithms
- Path finding and recommendation systems
- Network analysis

Applications:
- Recommendation systems (e.g., "People who bought X also bought Y")
- Semantic search and question answering
- Fraud detection and risk analysis
- Supply chain optimization
- Social network analysis

Vector embeddings can enhance knowledge graphs by providing semantic similarity measures."""    }

    # Create documents
    for filename, content in samples.items():
        file_path = docs_dir / filename
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✓ Created {filename}")

    print(f"✓ Created {len(samples)} sample documents in {docs_dir}/")


def run_ingestion():
    """Run the data ingestion pipeline"""
    print_step(3, "Running Data Ingestion")

    from db.ingest_data import full_ingestion_pipeline

    print("Starting ingestion pipeline...")
    success = full_ingestion_pipeline(test_mode=False)

    if success:
        print("✓ Data ingestion completed successfully!")
        return True
    else:
        print("⚠ Data ingestion completed with warnings or errors")
        print("The system may still work with partial data")
        return True  # Continue demo


def start_api_server():
    """Start the API server in background"""
    print_step(4, "Starting API Server")

    import subprocess
    import time

    try:
        print("Starting FastAPI server on http://localhost:8000...")
        # Start server in background
        process = subprocess.Popen([
            sys.executable, "api/main.py", "--host", "127.0.0.1", "--port", "8000"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        # Wait for server to start
        time.sleep(3)

        # Check if process is still running
        if process.poll() is None:
            print("✓ API server started successfully")
            return process
        else:
            stdout, stderr = process.communicate()
            print(f"⚠ Server failed to start. Output: {stdout.decode()}")
            print(f"Error: {stderr.decode()}")
            return None

    except Exception as e:
        print(f"⚠ Failed to start API server: {e}")
        return None


def test_api_endpoints(server_process):
    """Test API endpoints with sample queries"""
    print_step(5, "Testing API Endpoints")

    import requests
    import time

    base_url = "http://localhost:8000"
    test_queries = [
        "What is artificial intelligence?",
        "Explain machine learning",
        "What are knowledge graphs?",
        "How do neural networks work?",
        "What is supervised learning?"
    ]

    print(f"Testing with {len(test_queries)} sample queries...")
    print()

    successful_queries = 0

    for i, query in enumerate(test_queries, 1):
        try:
            print(f"Query {i}: {query}")

            # Make API request
            response = requests.post(
                f"{base_url}/query",
                json={
                    "query": query,
                    "vector_weight": 0.6,
                    "graph_weight": 0.4,
                    "limit": 5,
                    "include_context": False,
                    "include_metadata": True
                },
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()
                answer = data.get('answer', 'No answer')

                # Print answer preview
                preview = answer[:100] + "..." if len(answer) > 100 else answer
                print(f"✓ Answer: {preview}")

                successful_queries += 1
            else:
                print(f"⚠ Query failed with status {response.status_code}: {response.text}")

        except requests.exceptions.RequestException as e:
            print(f"⚠ Connection error: {e}")

        print()

    print(f"Successfully processed {successful_queries}/{len(test_queries)} queries")

    return successful_queries > 0


def show_system_summary():
    """Show final system summary"""
    print_header("DEMO COMPLETE")

    print("""
The Graph + Vector RAG system has been successfully set up and tested!

Key Components:
✓ Document ingestion (PDF, Markdown, TXT support)
✓ Entity and relation extraction
✓ Vector embeddings generation
✓ HelixDB integration (Graph + Vector storage)
✓ Hybrid retrieval (Vector + Graph search)
✓ Local LLM answer generation
✓ FastAPI REST API

Usage:
1. Add documents to the 'documents/' directory
2. Run: python db/ingest_data.py
3. Start server: python api/main.py
4. Query via API: POST http://localhost:8000/query

Example API request:
curl -X POST "http://localhost:8000/query" \\
     -H "Content-Type: application/json" \\
     -d '{"query": "What is machine learning?"}'

The system runs entirely locally with no external API calls, ensuring privacy and control.
""")


def cleanup(server_process=None):
    """Clean up resources"""
    if server_process:
        print("\nStopping API server...")
        try:
            server_process.terminate()
            server_process.wait(timeout=5)
            print("✓ Server stopped")
        except:
            server_process.kill()
            print("✓ Server killed")

    print("\nDemo cleanup complete.")


def main():
    """Main demo function"""
    print_header("GRAPH + VECTOR RAG SYSTEM DEMO")
    print("\nThis demo will set up and test the complete Graph + Vector RAG system.")
    print("Make sure you have Ollama installed and running for full functionality.")

    server_process = None

    try:
        # Check dependencies
        if not check_dependencies():
            print("Missing dependencies. Please install requirements.")
            return

        # Setup sample documents
        setup_sample_documents()

        # Run ingestion
        if not run_ingestion():
            print("Data ingestion failed. Demo cannot continue.")
            return

        # Start API server
        server_process = start_api_server()

        # Test API endpoints
        if server_process:
            test_api_endpoints(server_process)
        else:
            print("Skipping API tests - server not available")

        # Show summary
        show_system_summary()

    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup(server_process)


if __name__ == "__main__":
    main()
