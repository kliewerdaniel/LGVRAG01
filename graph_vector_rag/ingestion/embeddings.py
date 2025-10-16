"""
Embedding Generation Module

Generates vector embeddings for text chunks and entities using local models.
Stores embeddings in memory for later batch insertion.
"""

from typing import List, Dict, Any, Optional
import yaml
from pathlib import Path
import numpy as np

# Sentence transformers for local embeddings
from sentence_transformers import SentenceTransformer


def load_config() -> Dict[str, Any]:
    """
    Load configuration from config.yaml

    Returns:
        Dict containing configuration parameters
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_embedding_model(model_name: str) -> Optional[SentenceTransformer]:
    """
    Load sentence transformer model for embeddings

    Args:
        model_name: Model name (e.g., 'all-MiniLM-L6-v2')

    Returns:
        Loaded SentenceTransformer model or None if failed
    """
    try:
        print(f"Loading embedding model: {model_name}")
        model = SentenceTransformer(model_name)
        print("Embedding model loaded successfully")
        return model
    except Exception as e:
        print(f"Failed to load embedding model {model_name}: {e}")
        return None


def generate_text_embedding(model: SentenceTransformer, text: str) -> np.ndarray:
    """
    Generate embedding vector for text using the sentence transformer model

    Args:
        model: Loaded SentenceTransformer model
        text: Text to embed

    Returns:
        Numpy array embedding vector
    """
    try:
        # Generate embedding
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding
    except Exception as e:
        print(f"Error generating embedding for text: {e}")
        # Return zero vector as fallback
        return np.zeros(model.get_sentence_embedding_dimension())


def generate_chunk_embeddings(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate embeddings for text chunks

    Args:
        chunks: List of text chunks

    Returns:
        Chunks augmented with embedding vectors
    """
    config = load_config()

    # Load model
    model = load_embedding_model(config['embedding_model'])
    if not model:
        print("Failed to load embedding model, skipping embeddings")
        return chunks

    print("Generating chunk embeddings...")

    for i, chunk in enumerate(chunks):
        if i % 50 == 0:
            print(f"Processing chunk {i+1}/{len(chunks)}")

        # Generate embedding for chunk content
        embedding = generate_text_embedding(model, chunk['content'])

        # Add embedding to chunk data
        chunk['embedding'] = embedding.tolist()  # Convert to list for JSON serialization

    print(f"Generated embeddings for {len(chunks)} chunks")
    return chunks


def generate_entity_embeddings(processed_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate embeddings for entities found in chunks

    Args:
        processed_chunks: Chunks with entities extracted

    Returns:
        Unique entities with embeddings
    """
    config = load_config()

    # Load model
    model = load_embedding_model(config['embedding_model'])
    if not model:
        print("Failed to load embedding model, skipping entity embeddings")
        return []

    print("Generating entity embeddings...")

    # Collect all unique entities across chunks
    entity_map = {}

    for chunk in processed_chunks:
        for entity in chunk.get('entities', []):
            entity_name = entity['name'].strip().lower().replace(' ', '_').replace('-', '_')

            if entity_name not in entity_map:
                # Combine entity name, type, and description for embedding
                entity_text = f"{entity['name']} ({entity['type']}): {entity['description']}"
                entity_map[entity_name] = {
                    'name': entity['name'],
                    'type': entity['type'],
                    'description': entity['description'],
                    'sources': [],  # Track which chunks mention this entity
                    'embedding': None
                }

            # Track source
            entity_map[entity_name]['sources'].append(chunk['id'])

    # Generate embeddings for unique entities
    unique_entities = []
    for entity_name, entity_data in entity_map.items():
        if len(entity_data['sources']) > 0:  # Only keep entities that appear in chunks
            entity_text = f"{entity_data['name']} ({entity_data['type']}): {entity_data['description']}"

            try:
                embedding = generate_text_embedding(model, entity_text)
                entity_data['embedding'] = embedding.tolist()
                unique_entities.append(entity_data)
            except Exception as e:
                print(f"Failed to generate embedding for entity {entity_name}: {e}")

    print(f"Generated embeddings for {len(unique_entities)} unique entities")
    return unique_entities


def prepare_embedding_data(processed_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Prepare all embedding data for storage

    Args:
        processed_chunks: Chunks with entities and chunk embeddings

    Returns:
        Dictionary containing all embedding data
    """
    print("Preparing embedding data for storage...")

    # Generate chunk embeddings (if not already done)
    if processed_chunks and 'embedding' not in processed_chunks[0]:
        processed_chunks = generate_chunk_embeddings(processed_chunks)

    # Generate entity embeddings
    entities_with_embeddings = generate_entity_embeddings(processed_chunks)

    # Prepare data for storage
    embedding_data = {
        'chunks': processed_chunks,
        'entities': entities_with_embeddings,
        'metadata': {
            'total_chunks': len(processed_chunks),
            'total_entities': len(entities_with_embeddings),
            'embedding_model': load_config()['embedding_model']
        }
    }

    print("Embedding data prepared:")
    print(f"  - {embedding_data['metadata']['total_chunks']} text chunks")
    print(f"  - {embedding_data['metadata']['total_entities']} entities")

    return embedding_data


if __name__ == "__main__":
    # Example usage
    from parse_docs import process_documents
    from extract_relations import process_all_chunks

    print("Demo: Processing documents, extracting entities, generating embeddings...")

    # Process documents
    chunks = process_documents()
    if not chunks:
        print("No documents found")
        exit(1)

    # Extract entities and relations
    processed_chunks = process_all_chunks(chunks[:3])  # Process first 3 chunks

    # Generate embeddings
    embedding_data = prepare_embedding_data(processed_chunks)

    # Show sample results
    print("\nSample embedding data:")
    if embedding_data['chunks']:
        chunk = embedding_data['chunks'][0]
        print(f"Chunk embedding dimension: {len(chunk['embedding'])}")
        print(f"Sample embedding (first 5 values): {chunk['embedding'][:5]}")

    if embedding_data['entities']:
        entity = embedding_data['entities'][0]
        print(f"Entity: {entity['name']} ({entity['type']})")
        print(f"Entity embedding dimension: {len(entity['embedding'])}")
        print(f"Entity sources: {entity['sources']}")
