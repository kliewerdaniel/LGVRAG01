"""
Entity and Relation Extraction Module

Uses local LLMs to extract entities and relationships from text chunks.
Creates graph nodes and edges for knowledge representation.
"""

import json
from typing import List, Dict, Any, Tuple, Set
import yaml
from pathlib import Path
import subprocess
import sys


def load_config() -> Dict[str, Any]:
    """
    Load configuration from config.yaml

    Returns:
        Dict containing configuration parameters
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def extract_entities_relations_ollama(text: str, model_name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extract entities and relations using Ollama local LLM

    Args:
        text: Text chunk to analyze
        model_name: Ollama model name to use

    Returns:
        Tuple of (entities, relations) lists
    """
    # Prompt for entity and relation extraction
    prompt = f"""
Analyze the following text and extract:

1. ENTITIES: Important nouns/concepts that represent things, people, places, or concepts. Each entity should have:
   - name: The entity name (short, clean string)
   - type: Entity category (Person, Organization, Location, Concept, Event, etc.)
   - description: Brief 1-2 sentence description

2. RELATIONS: Relationships between entities. Each relation should have:
   - source: Source entity name (must match exactly an entity above)
   - target: Target entity name (must match exactly an entity above)
   - relationship: Type of relationship (works_at, located_in, part_of, causes, etc.)
   - description: Brief explanation of the relationship

Format your response as valid JSON with "entities" and "relations" arrays.
Only use entities mentioned in the text, and only create relations if both entities exist.

Text to analyze:
{text}

JSON Response:"""

    try:
        # Call Ollama CLI
        result = subprocess.run(
            ['ollama', 'run', model_name],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=60  # 60 second timeout
        )

        if result.returncode != 0:
            print(f"Ollama error: {result.stderr}")
            return [], []

        # Parse JSON response
        response = result.stdout.strip()

        # Find JSON part (Ollama might add extra text)
        json_start = response.find('{')
        json_end = response.rfind('}') + 1

        if json_start == -1 or json_end == -1:
            print(f"No JSON found in response: {response}")
            return [], []

        json_str = response[json_start:json_end]

        try:
            data = json.loads(json_str)
            entities = data.get('entities', [])
            relations = data.get('relations', [])
        except json.JSONDecodeError as e:
            print(f"JSON parse error: {e}, response: {json_str}")
            entities, relations = [], []

    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"Ollama not available: {e}")
        print("Falling back to rule-based extraction")
        entities, relations = fallback_extraction(text)

    return entities, relations


def fallback_extraction(text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Simple rule-based entity and relation extraction as fallback

    Args:
        text: Text to analyze

    Returns:
        Tuple of (entities, relations) lists
    """
    entities = []
    relations = []

    # Simple entity extraction based on capitalization patterns
    words = text.split()
    potential_entities = []

    for word in words:
        word = word.strip('.,!?;:"\'()[]')
        if word and word[0].isupper() and len(word) > 3:
            potential_entities.append(word)

    # Remove duplicates while preserving order
    seen = set()
    unique_entities = []
    for entity in potential_entities:
        if entity not in seen:
            unique_entities.append(entity)
            seen.add(entity)

    # Create entities
    for i, entity_name in enumerate(unique_entities[:10]):  # Limit to 10 entities
        entities.append({
            'name': entity_name,
            'type': 'Concept',  # Default type
            'description': f"Entity mentioned in the text: {entity_name}"
        })

    # Simple relation extraction (just between consecutive entities)
    for i in range(len(unique_entities) - 1):
        relations.append({
            'source': unique_entities[i],
            'target': unique_entities[i + 1],
            'relationship': 'related_to',
            'description': f"Sequential relationship between {unique_entities[i]} and {unique_entities[i + 1]}"
        })

    return entities, relations


def clean_entity_name(name: str) -> str:
    """
    Clean and normalize entity name

    Args:
        name: Raw entity name

    Returns:
        Cleaned entity name
    """
    return name.strip().lower().replace(' ', '_').replace('-', '_')


def validate_relations(entities: List[Dict[str, Any]], relations: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Validate that relations only reference existing entities

    Args:
        entities: List of entity dicts
        relations: List of relation dicts

    Returns:
        Filtered entities and relations
    """
    entity_names = set(clean_entity_name(e['name']) for e in entities)

    validated_relations = []
    for relation in relations:
        source_clean = clean_entity_name(relation['source'])
        target_clean = clean_entity_name(relation['target'])

        if source_clean in entity_names and target_clean in entity_names:
            validated_relations.append(relation)

    return entities, validated_relations


def deduplicate_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove duplicate entities, keeping the first occurrence

    Args:
        entities: List of entity dicts

    Returns:
        Deduplicated entity list
    """
    seen = set()
    unique_entities = []

    for entity in entities:
        name_key = clean_entity_name(entity['name'])
        if name_key not in seen:
            unique_entities.append(entity)
            seen.add(name_key)

    return unique_entities


def process_chunk_entities_relations(chunk_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract entities and relations from a single text chunk

    Args:
        chunk_data: Chunk data with 'content' field

    Returns:
        Chunk data augmented with entities and relations
    """
    config = load_config()
    text = chunk_data['content']

    # Extract using configured method
    entities, relations = extract_entities_relations_ollama(text, config['extraction_model'])

    # Validate relations
    entities, relations = validate_relations(entities, relations)

    # Deduplicate entities
    entities = deduplicate_entities(entities)

    # Add to chunk data
    chunk_data['entities'] = entities
    chunk_data['relations'] = relations

    return chunk_data


def process_all_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Process all text chunks to extract entities and relations

    Args:
        chunks: List of text chunks

    Returns:
        Chunks augmented with entities and relations
    """
    processed_chunks = []

    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)} (id: {chunk['id']})")

        try:
            processed_chunk = process_chunk_entities_relations(chunk)
            processed_chunks.append(processed_chunk)
        except Exception as e:
            print(f"Error processing chunk {chunk['id']}: {e}")
            # Add empty entities/relations if processing fails
            chunk['entities'] = []
            chunk['relations'] = []
            processed_chunks.append(chunk)

    return processed_chunks


if __name__ == "__main__":
    # Example usage
    from parse_docs import process_documents

    # Get some chunks to process
    chunks = process_documents()[:5]  # Process first 5 chunks

    if chunks:
        print("Processing chunks for entity/relation extraction...")
        processed = process_all_chunks(chunks)

        print(f"\nSample processed chunk:")
        chunk = processed[0]
        print(f"Text: {chunk['content'][:200]}...")
        print(f"Entities ({len(chunk['entities'])}):")
        for entity in chunk['entities'][:3]:
            print(f"  - {entity['name']} ({entity['type']}): {entity['description']}")
        print(f"Relations ({len(chunk['relations'])}):")
        for relation in chunk['relations'][:2]:
            print(f"  - {relation['source']} --[{relation['relationship']}]--> {relation['target']}")
    else:
        print("No chunks available for processing")
