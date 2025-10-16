"""
HelixDB Interface Module

Handles connection to HelixDB, schema creation, and data operations.
Provides unified interface for graph and vector storage.
"""

from typing import List, Dict, Any, Optional, Tuple
import yaml
from pathlib import Path
import json
import numpy as np


def load_config() -> Dict[str, Any]:
    """
    Load configuration from config.yaml

    Returns:
        Dict containing configuration parameters
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class HelixDBManager:
    """
    Manager class for HelixDB operations including graph and vector storage
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize HelixDB connection

        Args:
            db_path: Path to HelixDB database file
        """
        self.config = load_config()
        self.db_path = db_path or self.config['db_path']
        self.db = None  # HelixDB connection will be initialized here

        # Import HelixDB here to avoid import errors if not installed
        try:
            # Assuming HelixDB has similar import structure - adjust as needed
            import helixdb as hx
            self.hx = hx
            print(f"Connected to HelixDB at {self.db_path}")

            # Initialize database connection
            # Note: This is placeholder code - adjust based on actual HelixDB API
            self.db = hx.connect(self.db_path)

        except ImportError as e:
            print(f"HelixDB not installed: {e}")
            print("Please install HelixDB to use this functionality")
        except Exception as e:
            print(f"Failed to connect to HelixDB: {e}")

    def create_schema(self) -> bool:
        """
        Create database schema for graph and vector collections

        Returns:
            True if successful, False otherwise
        """
        if not self.db:
            print("No database connection available")
            return False

        try:
            # Create graph collection for knowledge graph
            graph_collection = self.config['graph_collection']
            self.db.create_collection(graph_collection, collection_type='graph')

            # Create vector collection for embeddings
            vector_collection = self.config['vector_collection']
            self.db.create_collection(vector_collection, collection_type='vector')

            print(f"Created collections: {graph_collection}, {vector_collection}")
            return True

        except Exception as e:
            print(f"Failed to create schema: {e}")
            return False

    def insert_chunk(self, chunk_data: Dict[str, Any]) -> bool:
        """
        Insert a text chunk with its embedding into the vector collection

        Args:
            chunk_data: Chunk data with content, embedding, and metadata

        Returns:
            True if successful, False otherwise
        """
        if not self.db:
            return False

        try:
            vector_collection = self.config['vector_collection']

            # Prepare data for insertion
            doc = {
                '_id': chunk_data['id'],
                'content': chunk_data['content'],
                'source_file': chunk_data['source_file'],
                'chunk_index': chunk_data['chunk_index'],
                'total_chunks': chunk_data['total_chunks'],
                'embedding': chunk_data['embedding']  # Vector embedding
            }

            # Insert into vector collection
            self.db[vector_collection].insert(doc)
            return True

        except Exception as e:
            print(f"Failed to insert chunk {chunk_data.get('id', 'unknown')}: {e}")
            return False

    def insert_entity(self, entity_data: Dict[str, Any]) -> bool:
        """
        Insert an entity node into the graph collection

        Args:
            entity_data: Entity data with name, type, description, and embedding

        Returns:
            True if successful, False otherwise
        """
        if not self.db:
            return False

        try:
            graph_collection = self.config['graph_collection']

            # Prepare entity node
            node = {
                '_id': entity_data['name'].lower().replace(' ', '_'),
                'name': entity_data['name'],
                'type': entity_data['type'],
                'description': entity_data['description'],
                'embedding': entity_data['embedding'],
                'sources': entity_data['sources']
            }

            # Insert into graph collection
            self.db[graph_collection].insert_node(node)
            return True

        except Exception as e:
            print(f"Failed to insert entity {entity_data.get('name', 'unknown')}: {e}")
            return False

    def insert_relation(self, relation_data: Dict[str, Any]) -> bool:
        """
        Insert a relation edge into the graph collection

        Args:
            relation_data: Relation data with source, target, and relationship

        Returns:
            True if successful, False otherwise
        """
        if not self.db:
            return False

        try:
            graph_collection = self.config['graph_collection']

            # Prepare relation edge
            edge = {
                'source': relation_data['source'].lower().replace(' ', '_'),
                'target': relation_data['target'].lower().replace(' ', '_'),
                'relationship': relation_data['relationship'],
                'description': relation_data['description']
            }

            # Insert into graph collection
            self.db[graph_collection].insert_edge(edge)
            return True

        except Exception as e:
            print(f"Failed to insert relation: {e}")
            return False

    def batch_insert_chunks(self, chunks: List[Dict[str, Any]]) -> Tuple[int, int]:
        """
        Insert multiple text chunks in batch

        Args:
            chunks: List of chunk data

        Returns:
            Tuple of (successful_inserts, total_chunks)
        """
        successful = 0
        for chunk in chunks:
            if self.insert_chunk(chunk):
                successful += 1

        print(f"Inserted {successful}/{len(chunks)} chunks")
        return successful, len(chunks)

    def batch_insert_entities_relations(self, processed_chunks: List[Dict[str, Any]]) -> Tuple[int, int, int]:
        """
        Insert entities and relations from processed chunks

        Args:
            processed_chunks: Chunks with entities and relations extracted

        Returns:
            Tuple of (inserted_entities, inserted_relations, processed_chunks)
        """
        entities_inserted = 0
        relations_inserted = 0

        # Collect unique entities across all chunks
        entity_map = {}

        for chunk in processed_chunks:
            # Process entities
            for entity in chunk.get('entities', []):
                entity_name = entity['name'].strip().lower().replace(' ', '_').replace('-', '_')

                if entity_name not in entity_map:
                    entity_map[entity_name] = entity

            # Process relations
            for relation in chunk.get('relations', []):
                if self.insert_relation(relation):
                    relations_inserted += 1

        # Insert unique entities
        for entity_data in entity_map.values():
            if self.insert_entity(entity_data):
                entities_inserted += 1

        print(f"Inserted {entities_inserted} entities and {relations_inserted} relations")
        return entities_inserted, relations_inserted, len(processed_chunks)

    def vector_search(self, query_embedding: List[float], limit: int = 10) -> List[Dict[str, Any]]:
        """
        Perform vector similarity search

        Args:
            query_embedding: Query vector embedding
            limit: Maximum number of results to return

        Returns:
            List of similar documents with scores
        """
        if not self.db:
            return []

        try:
            vector_collection = self.config['vector_collection']

            # Perform vector search
            results = self.db[vector_collection].similarity_search(
                query_vector=query_embedding,
                limit=limit
            )

            return results

        except Exception as e:
            print(f"Vector search failed: {e}")
            return []

    def graph_traversal_search(self, entity_name: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """
        Perform graph traversal from a starting entity

        Args:
            entity_name: Starting entity name
            max_depth: Maximum traversal depth

        Returns:
            Related entities and relationships
        """
        if not self.db:
            return []

        try:
            graph_collection = self.config['graph_collection']
            entity_id = entity_name.lower().replace(' ', '_')

            # Traverse graph from entity
            results = self.db[graph_collection].traverse(
                start_node=entity_id,
                max_depth=max_depth
            )

            return results

        except Exception as e:
            print(f"Graph traversal failed: {e}")
            return []

    def hybrid_search(self, query_text: str, query_embedding: List[float], limit: int = 10) -> Dict[str, Any]:
        """
        Perform hybrid search combining vector similarity and graph traversal

        Args:
            query_text: Original query text for entity extraction
            query_embedding: Query vector embedding
            limit: Maximum results per search type

        Returns:
            Combined search results
        """
        # Vector search results
        vector_results = self.vector_search(query_embedding, limit)

        # Extract potential entities from query for graph traversal
        query_entities = self._extract_query_entities(query_text)

        graph_results = []
        for entity in query_entities:
            traversal = self.graph_traversal_search(entity, max_depth=2)
            graph_results.extend(traversal)

        return {
            'vector_results': vector_results,
            'graph_results': graph_results[:limit],  # Limit graph results
            'query_entities': query_entities
        }

    def _extract_query_entities(self, query_text: str) -> List[str]:
        """
        Extract potential entity names from query text (simple implementation)

        Args:
            query_text: Query text

        Returns:
            List of potential entity names
        """
        # Simple entity extraction - split by spaces and filter capital words
        words = query_text.split()
        entities = [word.strip('.,!?;') for word in words if word and word[0].isupper()]
        return list(set(entities))  # Unique entities

    def close(self):
        """Close database connection"""
        if self.db:
            self.db.close()
            print("Database connection closed")


def initialize_database(db_path: Optional[str] = None) -> HelixDBManager:
    """
    Initialize and return HelixDB manager instance

    Args:
        db_path: Optional database path override

    Returns:
        HelixDBManager instance
    """
    manager = HelixDBManager(db_path)

    if manager.db:
        # Create schema if it doesn't exist
        manager.create_schema()

    return manager


if __name__ == "__main__":
    # Example usage
    manager = initialize_database()

    if manager.db:
        print("HelixDB ready for operations")
    else:
        print("HelixDB not available")

    manager.close()
