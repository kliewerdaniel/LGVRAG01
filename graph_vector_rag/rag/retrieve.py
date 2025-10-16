"""
Retrieval Module

Implements hybrid retrieval combining vector similarity search and graph traversal.
Combines results for optimal context retrieval.
"""

from typing import List, Dict, Any, Optional, Tuple
import yaml
from pathlib import Path
import numpy as np

# Import local modules
from db.helix_interface import initialize_database
from ingestion.embeddings import load_embedding_model, generate_text_embedding


def load_config() -> Dict[str, Any]:
    """
    Load configuration from config.yaml

    Returns:
        Dict containing configuration parameters
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def generate_query_embedding(query: str) -> Optional[List[float]]:
    """
    Generate embedding vector for query text

    Args:
        query: Query string

    Returns:
        Query embedding vector or None if failed
    """
    config = load_config()
    model = load_embedding_model(config['embedding_model'])

    if not model:
        return None

    embedding = generate_text_embedding(model, query)
    return embedding.tolist()


def vector_retrieval(query_embedding: List[float], limit: int = 10) -> List[Dict[str, Any]]:
    """
    Perform vector similarity search

    Args:
        query_embedding: Query embedding vector
        limit: Maximum number of results

    Returns:
        List of relevant chunks with similarity scores
    """
    db_manager = initialize_database()

    if not db_manager.db:
        print("Database not available for vector retrieval")
        return []

    try:
        results = db_manager.vector_search(query_embedding, limit)
        db_manager.close()
        return results
    except Exception as e:
        print(f"Vector retrieval failed: {e}")
        db_manager.close()
        return []


def graph_retrieval(query_text: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Perform graph-based retrieval using entity traversal

    Args:
        query_text: Query text to extract entities from
        limit: Maximum number of results

    Returns:
        List of relevant entities and relations
    """
    db_manager = initialize_database()

    if not db_manager.db:
        print("Database not available for graph retrieval")
        return []

    try:
        # Extract entities from query
        query_entities = extract_entities_from_query(query_text)

        all_graph_results = []
        for entity in query_entities:
            traversal_results = db_manager.graph_traversal_search(entity, max_depth=2)
            if traversal_results:
                all_graph_results.extend(traversal_results)

        # Limit results
        limited_results = all_graph_results[:limit] if all_graph_results else []

        db_manager.close()
        return limited_results

    except Exception as e:
        print(f"Graph retrieval failed: {e}")
        db_manager.close()
        return []


def extract_entities_from_query(query_text: str) -> List[str]:
    """
    Extract potential entity names from query text

    Args:
        query_text: Query string

    Returns:
        List of extracted entity names
    """
    # Simple extraction based on capitalized words
    words = query_text.split()
    entities = []

    for word in words:
        word = word.strip('.,!?;:()[]')
        if word and word[0].isupper() and len(word) > 2:
            entities.append(word)

    # Remove duplicates while preserving order
    unique_entities = []
    seen = set()
    for entity in entities:
        if entity not in seen:
            unique_entities.append(entity)
            seen.add(entity)

    return unique_entities


def hybrid_retrieval(query_text: str, query_embedding: Optional[List[float]] = None,
                    vector_weight: float = 0.6, graph_weight: float = 0.4,
                    limit: int = 15) -> Dict[str, Any]:
    """
    Perform hybrid retrieval combining vector and graph search

    Args:
        query_text: Original query text
        query_embedding: Pre-computed query embedding (optional)
        vector_weight: Weight for vector results (0-1)
        graph_weight: Weight for graph results (0-1)
        limit: Total number of results to return

    Returns:
        Dictionary with combined results and metadata
    """
    if query_embedding is None:
        query_embedding = generate_query_embedding(query_text)

    if not query_embedding:
        return {
            "error": "Could not generate query embedding",
            "query": query_text,
            "results": []
        }

    # Perform both retrieval types
    vector_results = vector_retrieval(query_embedding, limit=int(limit * 1.5))  # Get more, will filter
    graph_results = graph_retrieval(query_text, limit=int(limit * 1.5))

    # Combine and score results
    combined_results = combine_hybrid_results(
        vector_results, graph_results,
        vector_weight, graph_weight,
        query_text, query_embedding,
        limit
    )

    return {
        "query": query_text,
        "query_embedding_dimension": len(query_embedding),
        "vector_results_count": len(vector_results),
        "graph_results_count": len(graph_results),
        "combined_results_count": len(combined_results),
        "results": combined_results,
        "vector_weight": vector_weight,
        "graph_weight": graph_weight
    }


def combine_hybrid_results(vector_results: List[Dict[str, Any]],
                          graph_results: List[Dict[str, Any]],
                          vector_weight: float, graph_weight: float,
                          query_text: str, query_embedding: List[float],
                          limit: int) -> List[Dict[str, Any]]:
    """
    Combine and rank results from vector and graph retrieval

    Args:
        vector_results: Results from vector search
        graph_results: Results from graph traversal
        vector_weight: Weight for vector scores
        graph_weight: Weight for graph scores
        query_text: Original query
        query_embedding: Query embedding for relevance scoring
        limit: Maximum results to return

    Returns:
        Combined and ranked results
    """
    # Process vector results
    processed_vector = []
    for result in vector_results:
        score = result.get('score', 0.0)  # Assuming results have 'score' field

        processed_vector.append({
            'type': 'vector',
            'content': result.get('content', ''),
            'source': result.get('source_file', 'unknown'),
            'score': score,
            'combined_score': score * vector_weight,
            'metadata': result
        })

    # Process graph results
    processed_graph = []
    query_entities = set(extract_entities_from_query(query_text).lower() for e in extract_entities_from_query(query_text))

    for result in graph_results:
        # Calculate relevance score based on entity matches
        graph_score = calculate_graph_relevance(result, query_entities)

        processed_graph.append({
            'type': 'graph',
            'content': result.get('description', ''),
            'source': f"Graph: {result.get('relationship', 'unknown')}",
            'score': graph_score,
            'combined_score': graph_score * graph_weight,
            'metadata': result
        })

    # Combine all results
    all_results = processed_vector + processed_graph

    # Sort by combined score
    all_results.sort(key=lambda x: x['combined_score'], reverse=True)

    # Remove duplicates based on content similarity
    deduplicated = deduplicate_results(all_results)

    # Return top results
    return deduplicated[:limit]


def calculate_graph_relevance(graph_result: Dict[str, Any], query_entities: set) -> float:
    """
    Calculate relevance score for graph result

    Args:
        graph_result: Graph traversal result
        query_entities: Set of entities from query

    Returns:
        Relevance score (0-1)
    """
    # Simple scoring based on entity matches
    result_text = str(graph_result).lower()
    match_count = sum(1 for entity in query_entities if entity in result_text)

    if match_count == 0:
        return 0.1  # Small base score
    elif match_count == 1:
        return 0.6
    else:
        return min(1.0, 0.6 + (match_count - 1) * 0.2)


def deduplicate_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove duplicate or very similar results

    Args:
        results: List of result dicts

    Returns:
        Deduplicated results
    """
    deduplicated = []
    seen_content = set()

    for result in results:
        content = result['content'].strip().lower()

        # Simple deduplication based on content (first 200 chars)
        content_key = content[:200] if len(content) > 200 else content

        if content_key not in seen_content:
            deduplicated.append(result)
            seen_content.add(content_key)

    return deduplicated


def format_context_for_llm(results: List[Dict[str, Any]]) -> str:
    """
    Format retrieved results into context string for LLM

    Args:
        results: List of retrieved results

    Returns:
        Formatted context string
    """
    if not results:
        return "No relevant context found."

    context_parts = []

    for i, result in enumerate(results, 1):
        context = result['content']
        source = result['source']
        score = result.get('combined_score', 0.0)

        # Format result
        part = f"[Context {i}] (Score: {score:.3f}, Source: {source})\n{context}"
        context_parts.append(part)

    return "\n\n".join(context_parts)


if __name__ == "__main__":
    # Example usage
    query = "What is machine learning and how does it relate to artificial intelligence?"

    print(f"Query: {query}")
    print("Performing hybrid retrieval...")

    results = hybrid_retrieval(query, limit=5)

    if "error" in results:
        print(f"Error: {results['error']}")
    else:
        print(f"Found {results['combined_results_count']} results")
        print(f"Vector results: {results['vector_results_count']}")
        print(f"Graph results: {results['graph_results_count']}")

        if results['results']:
            print("\nTop results:")
            for i, result in enumerate(results['results'][:3], 1):
                print(f"{i}. [{result['type']}] Score: {result['combined_score']:.3f}")
                print(f"   Source: {result['source']}")
                print(f"   Content: {result['content'][:100]}...")
                print()

            # Show formatted context
            context = format_context_for_llm(results['results'][:3])
            print("Formatted context for LLM:")
            print(context)
