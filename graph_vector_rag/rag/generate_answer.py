"""
Answer Generation Module

Uses retrieved context to generate answers with local LLM inference.
Supports multiple local LLM backends (Ollama, llama.cpp, transformers).
"""

from typing import List, Dict, Any, Optional, Tuple
import yaml
from pathlib import Path
import subprocess
import json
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


def generate_answer_ollama(query: str, context: str, model_name: str = None) -> Tuple[str, Dict[str, Any]]:
    """
    Generate answer using Ollama local LLM

    Args:
        query: Original user query
        context: Retrieved context string
        model_name: Ollama model name (optional, uses config default)

    Returns:
        Tuple of (answer, metadata)
    """
    config = load_config()
    if not model_name:
        model_name = config['llm_model']

    # RAG prompt for answer generation
    prompt = f"""You are a helpful AI assistant that answers questions based on the provided context. Use only the information from the context to answer the question. If the context doesn't contain enough information, say so clearly.

Context:
{context}

Question: {query}

Answer:"""

    try:
        # Call Ollama CLI
        result = subprocess.run(
            ['ollama', 'run', model_name],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=120  # 2 minute timeout for generation
        )

        if result.returncode != 0:
            error_msg = f"Ollama error: {result.stderr}"
            return f"I apologize, but I encountered an error: {error_msg}", {"error": error_msg}

        answer = result.stdout.strip()

        # Clean up the answer (Ollama might add extra text)
        answer = clean_ollama_response(answer)

        metadata = {
            "model": model_name,
            "backend": "ollama",
            "query_length": len(query),
            "context_length": len(context),
            "success": True
        }

        return answer, metadata

    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        error_msg = f"Ollama not available: {e}"
        return f"I apologize, but I encountered an error: {error_msg}", {"error": error_msg, "backend": "ollama"}


def clean_ollama_response(response: str) -> str:
    """
    Clean Ollama response by removing prompts and extra content

    Args:
        response: Raw Ollama response

    Returns:
        Cleaned answer text
    """
    # Remove the original prompt if it got included
    if "Question:" in response:
        parts = response.split("Question:")
        if len(parts) > 1:
            response = parts[1]
            if "Answer:" in response:
                response = response.split("Answer:")[1]

    # Remove any trailing prompts
    response = response.strip()

    # Remove assistant markers or other artifacts
    lines = response.split('\n')
    clean_lines = []

    for line in lines:
        line = line.strip()
        # Skip common artifacts
        if not any(artifact in line.lower() for artifact in [
            'as an ai', 'i am a helpful', 'based on the context',
            'according to the', 'question:', 'answer:'
        ]):
            clean_lines.append(line)

    return '\n'.join(clean_lines).strip()


def generate_answer_transformers(query: str, context: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Generate answer using HuggingFace Transformers (alternative to Ollama)

    Args:
        query: User query
        context: Context string

    Returns:
        Tuple of (answer, metadata)
    """
    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    except ImportError:
        return "Transformers library not available", {"error": "Transformers not installed"}

    # Note: This is a placeholder - would need model loading and proper pipeline setup
    # In practice, this would load a local model and generate text

    return "Transformers backend not fully implemented yet", {"backend": "transformers", "status": "placeholder"}


def generate_rag_answer(query: str, context: str, backend: str = "auto") -> Dict[str, Any]:
    """
    Generate RAG answer using specified backend

    Args:
        query: User query
        context: Retrieved context
        backend: LLM backend ("ollama", "transformers", "auto")

    Returns:
        Response dictionary with answer and metadata
    """
    if not context or context.strip() == "":
        return {
            "answer": "I don't have sufficient context to answer this question. Please try rephrasing or provide more information.",
            "query": query,
            "context": context,
            "metadata": {"error": "Empty context"}
        }

    if backend == "auto":
        # Try Ollama first, fall back to other methods
        answer, metadata = generate_answer_ollama(query, context)
        if "error" not in metadata:
            chosen_backend = "ollama"
        else:
            # Try fallback method
            print("Ollama failed, trying fallback...")
            answer, metadata = "Fallback method not implemented", {"error": "No LLM backend available"}
            chosen_backend = "none"
    elif backend == "ollama":
        answer, metadata = generate_answer_ollama(query, context)
        chosen_backend = "ollama"
    elif backend == "transformers":
        answer, metadata = generate_answer_transformers(query, context)
        chosen_backend = "transformers"
    else:
        return {
            "error": f"Unknown backend: {backend}",
            "query": query,
            "context": context
        }

    response = {
        "answer": answer,
        "query": query,
        "context": context,
        "backend": chosen_backend,
        "metadata": metadata
    }

    return response


def format_answer_response(response: Dict[str, Any]) -> str:
    """
    Format the answer response for display

    Args:
        response: Response dictionary from generate_rag_answer

    Returns:
        Formatted answer string
    """
    answer = response.get('answer', 'No answer generated')
    backend = response.get('backend', 'unknown')
    metadata = response.get('metadata', {})

    if "error" in response:
        return f"Error: {response['error']}"

    formatted = f"{answer}\n\n"
    formatted += f"Generated using {backend}"

    if metadata.get('model'):
        formatted += f" ({metadata['model']})"

    return formatted


def validate_context(context: str, query: str) -> Dict[str, Any]:
    """
    Validate context quality for the query

    Args:
        context: Retrieved context
        query: Original query

    Returns:
        Validation results
    """
    if not context or len(context.strip()) < 50:
        return {
            "valid": False,
            "reason": "Context too short or empty",
            "confidence": 0.0
        }

    # Simple validation - check if query terms appear in context
    query_terms = set(query.lower().split())
    context_lower = context.lower()

    term_matches = sum(1 for term in query_terms if term in context_lower)
    match_ratio = term_matches / len(query_terms) if query_terms else 0

    return {
        "valid": match_ratio > 0.3,  # At least 30% term overlap
        "term_matches": term_matches,
        "total_terms": len(query_terms),
        "match_ratio": match_ratio,
        "confidence": min(1.0, match_ratio * 1.5)
    }


def rag_pipeline(query: str, retrieved_results: List[Dict[str, Any]],
                backend: str = "auto", max_context_length: int = 4000) -> Dict[str, Any]:
    """
    Complete RAG pipeline: format context + generate answer

    Args:
        query: User query
        retrieved_results: Results from hybrid retrieval
        backend: LLM backend to use
        max_context_length: Maximum context length in characters

    Returns:
        Complete RAG response
    """
    from rag.retrieve import format_context_for_llm

    # Format retrieved results into context
    context = format_context_for_llm(retrieved_results)

    # Trim context if too long
    if len(context) > max_context_length:
        context = context[:max_context_length] + "..."
        print(f"Context trimmed to {max_context_length} characters")

    # Validate context
    validation = validate_context(context, query)

    # Generate answer
    rag_response = generate_rag_answer(query, context, backend)

    # Add validation info
    rag_response["context_validation"] = validation
    rag_response["context_truncated"] = len(context) < len(format_context_for_llm(retrieved_results))
    rag_response["retrieved_results_count"] = len(retrieved_results)

    return rag_response


if __name__ == "__main__":
    # Example usage
    query = "What is machine learning?"

    # Sample context (in practice this would come from retrieval)
    sample_context = """
[Context 1] (Score: 0.85, Source: ml_intro.pdf)
Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention.

[Context 2] (Score: 0.72, Source: ai_overview.txt)
Artificial intelligence encompasses machine learning as one of its core components. ML algorithms improve automatically through experience and data use.
    """.strip()

    print("Testing RAG answer generation...")
    print(f"Query: {query}")
    print(f"Context preview: {sample_context[:200]}...")

    response = generate_rag_answer(query, sample_context, backend="ollama")

    if "error" not in response:
        print("\nGenerated Answer:")
        print(response['answer'])
        print(f"\nBackend: {response['backend']}")
        print(f"Model: {response.get('metadata', {}).get('model', 'unknown')}")
    else:
        print(f"Error: {response['error']}")

        # Test with mock response for demo
        print("\nMock response (since Ollama may not be available):")
        mock_response = "Machine learning is a subset of artificial intelligence that enables computers to learn and make decisions from data without being explicitly programmed for every possible scenario. It uses algorithms to identify patterns in data and improve performance over time through training on examples."
        print(mock_response)
