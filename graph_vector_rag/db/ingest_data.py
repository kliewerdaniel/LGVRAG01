"""
Data Ingestion Module

Orchestrates the complete data ingestion pipeline:
1. Parse documents
2. Extract entities and relations
3. Generate embeddings
4. Store everything in HelixDB
"""

from typing import List, Dict, Any
import yaml
from pathlib import Path
import sys

# Import local modules
from ingestion.parse_docs import process_documents
from ingestion.extract_relations import process_all_chunks
from ingestion.embeddings import prepare_embedding_data
from db.helix_interface import initialize_database


def load_config() -> Dict[str, Any]:
    """
    Load configuration from config.yaml

    Returns:
        Dict containing configuration parameters
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def full_ingestion_pipeline(test_mode: bool = False) -> bool:
    """
    Run the complete ingestion pipeline

    Args:
        test_mode: If True, process only a few documents for testing

    Returns:
        True if ingestion completed successfully, False otherwise
    """
    print("Starting full data ingestion pipeline...")

    try:
        # Step 1: Process documents
        print("\n=== Step 1: Document Processing ===")
        chunks = process_documents()

        if not chunks:
            print("No documents found to process")
            return False

        if test_mode:
            chunks = chunks[:10]  # Limit to 10 chunks for testing
            print(f"Test mode: Processing only {len(chunks)} chunks")

        print(f"Processed {len(chunks)} text chunks")

        # Step 2: Extract entities and relations
        print("\n=== Step 2: Entity & Relation Extraction ===")
        processed_chunks = process_all_chunks(chunks)

        # Count entities and relations
        total_entities = sum(len(chunk.get('entities', [])) for chunk in processed_chunks)
        total_relations = sum(len(chunk.get('relations', [])) for chunk in processed_chunks)

        print(f"Extracted {total_entities} entity mentions and {total_relations} relations")

        # Step 3: Generate embeddings
        print("\n=== Step 3: Embedding Generation ===")
        embedding_data = prepare_embedding_data(processed_chunks)
        print("Embeddings generated for chunks and entities")

        # Step 4: Store in HelixDB
        print("\n=== Step 4: Database Storage ===")
        db_manager = initialize_database()

        if not db_manager.db:
            print("Failed to connect to HelixDB - data not stored")
            return False

        # Store chunks with embeddings
        print("Inserting text chunks...")
        chunks_inserted, chunks_total = db_manager.batch_insert_chunks(embedding_data['chunks'])
        print(f"Inserted {chunks_inserted}/{chunks_total} chunks")

        # Store entities and relations
        print("Inserting entities and relations...")
        entities_inserted, relations_inserted, chunks_processed = db_manager.batch_insert_entities_relations(processed_chunks)
        print(f"Inserted {entities_inserted} entities and {relations_inserted} relations from {chunks_processed} chunks")

        # Close database connection
        db_manager.close()

        # Step 5: Final summary
        print("\n=== Ingestion Complete ===")
        print(f"Documents processed: {len(set(c['source_file'] for c in chunks))}")
        print(f"Text chunks: {len(chunks)}")
        print(f"Entities: {total_entities}")
        print(f"Relations: {total_relations}")
        print(f"Chunks in DB: {chunks_inserted}")
        print(f"Entities in DB: {entities_inserted}")
        print(f"Relations in DB: {relations_inserted}")

        success = chunks_inserted > 0 and entities_inserted > 0
        print(f"Ingestion result: {'SUCCESS' if success else 'PARTIAL SUCCESS'}")
        return success

    except Exception as e:
        print(f"Ingestion pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def ingestion_status() -> Dict[str, Any]:
    """
    Check the status of ingested data

    Returns:
        Dictionary with ingestion statistics
    """
    try:
        db_manager = initialize_database()

        if not db_manager.db:
            return {"error": "Cannot connect to database"}

        # This would be implemented based on actual HelixDB inspection methods
        # For now, return placeholder
        status = {
            "database_connected": True,
            "collections": ["knowledge_graph", "embeddings"],  # Placeholder
            "last_ingestion": "Unknown"  # Would need to implement metadata tracking
        }

        db_manager.close()
        return status

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Run data ingestion pipeline')
    parser.add_argument('--test', action='store_true', help='Run in test mode with limited data')
    parser.add_argument('--status', action='store_true', help='Check ingestion status')

    args = parser.parse_args()

    if args.status:
        status = ingestion_status()
        print("Ingestion Status:")
        for key, value in status.items():
            print(f"  {key}: {value}")
    else:
        success = full_ingestion_pipeline(test_mode=args.test)
        exit(0 if success else 1)
