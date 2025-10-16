"""
FastAPI Main Server

Provides REST API endpoints for the Graph + Vector RAG system.
Handles queries, ingestion status, and system management.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import uvicorn
import yaml
from pathlib import Path
import json

# Import local modules
from rag.retrieve import hybrid_retrieval
from rag.generate_answer import rag_pipeline
from db.ingest_data import full_ingestion_pipeline, ingestion_status


def load_config() -> Dict[str, Any]:
    """
    Load configuration from config.yaml

    Returns:
        Dict containing configuration parameters
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


# Pydantic models for API
class QueryRequest(BaseModel):
    """Request model for querying the RAG system"""
    query: str = Field(..., description="The question to ask the system", max_length=1000)
    vector_weight: float = Field(0.6, description="Weight for vector search results (0-1)", ge=0.0, le=1.0)
    graph_weight: float = Field(0.4, description="Weight for graph search results (0-1)", ge=0.0, le=1.0)
    limit: int = Field(10, description="Maximum number of results to retrieve", ge=1, le=50)
    include_context: bool = Field(True, description="Include retrieved context in response")
    include_metadata: bool = Field(True, description="Include metadata in response")


class QueryResponse(BaseModel):
    """Response model for query results"""
    answer: str = Field(..., description="Generated answer")
    query: str = Field(..., description="Original query")
    confidence_score: float = Field(..., description="Confidence in the answer (0-1)")
    backend: str = Field(..., description="LLM backend used")
    retrieved_results_count: int = Field(..., description="Number of retrieved results")
    processing_time_seconds: float = Field(..., description="Time taken to process request")
    context_validation: Optional[Dict[str, Any]] = Field(None, description="Context validation info")
    retrieved_results: Optional[List[Dict[str, Any]]] = Field(None, description="Retrieved context items")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class IngestionRequest(BaseModel):
    """Request model for data ingestion"""
    test_mode: bool = Field(False, description="Run in test mode with limited data")


class StatusResponse(BaseModel):
    """Response model for system status"""
    status: str = Field(..., description="System status")
    version: str = Field("1.0.0", description="API version")
    database_connected: bool = Field(..., description="Database connection status")
    ingestion_status: Dict[str, Any] = Field(..., description="Ingestion status information")
    config: Dict[str, Any] = Field(..., description="System configuration (safe fields only)")


# Create FastAPI app
app = FastAPI(
    title="Graph + Vector RAG API",
    description="Local Retrieval-Augmented Generation system with graph and vector search",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Graph + Vector RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    config = load_config()
    try:
        # Check database connection
        status = ingestion_status()
        db_connected = "error" not in status

        return {
            "status": "healthy" if db_connected else "degraded",
            "database_connected": db_connected,
            "config_loaded": True,
            "llm_model": config.get('llm_model', 'not configured'),
            "embedding_model": config.get('embedding_model', 'not configured')
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }


@app.post("/query", response_model=QueryResponse)
async def query_system(request: QueryRequest) -> Dict[str, Any]:
    """
    Main query endpoint for the RAG system

    Retrieves relevant context using hybrid search and generates an answer
    """
    import time
    import traceback

    start_time = time.time()

    try:
        print(f"Processing query: {request.query[:100]}...")

        # Perform hybrid retrieval
        retrieval_results = hybrid_retrieval(
            query_text=request.query,
            vector_weight=request.vector_weight,
            graph_weight=request.graph_weight,
            limit=request.limit
        )

        if "error" in retrieval_results:
            raise HTTPException(
                status_code=400,
                detail=f"Retrieval failed: {retrieval_results['error']}"
            )

        retrieved_results = retrieval_results.get("results", [])

        if not retrieved_results:
            # Provide helpful response when no results found
            return QueryResponse(
                answer="I couldn't find relevant information in the documents to answer your question. This could mean the topic isn't covered in the ingested documents, or you might want to rephrase your question.",
                query=request.query,
                confidence_score=0.0,
                backend="none",
                retrieved_results_count=0,
                processing_time_seconds=time.time() - start_time,
                context_validation={"valid": False, "reason": "No results retrieved"}
            )

        # Generate RAG answer
        rag_response = rag_pipeline(
            query=request.query,
            retrieved_results=retrieved_results,
            backend="auto"
        )

        # Extract answer
        answer = rag_response.get("answer", "No answer generated")

        # Calculate basic confidence score
        validation = rag_response.get("context_validation", {})
        confidence = validation.get("confidence", 0.5)

        # Prepare response
        response = {
            "answer": answer,
            "query": request.query,
            "confidence_score": confidence,
            "backend": rag_response.get("backend", "unknown"),
            "retrieved_results_count": len(retrieved_results),
            "processing_time_seconds": time.time() - start_time,
            "context_validation": validation if request.include_metadata else None,
        }

        # Include optional fields
        if request.include_context:
            response["retrieved_results"] = retrieved_results

        if request.include_metadata:
            response["metadata"] = {
                "vector_results_count": retrieval_results.get("vector_results_count", 0),
                "graph_results_count": retrieval_results.get("graph_results_count", 0),
                "combined_results_count": retrieval_results.get("combined_results_count", 0),
                "llm_metadata": rag_response.get("metadata", {})
            }

        return response

    except HTTPException:
        raise
    except Exception as e:
        print(f"Query error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/ingest", response_model=Dict[str, Any])
async def trigger_ingestion(request: IngestionRequest, background_tasks: BackgroundTasks):
    """
    Trigger data ingestion pipeline

    In production, this should be secured and run in background
    """
    print(f"Starting ingestion with test_mode={request.test_mode}")

    try:
        # Note: In production, run this in background to avoid timeouts
        success = full_ingestion_pipeline(test_mode=request.test_mode)

        return {
            "message": "Ingestion completed" if success else "Ingestion failed",
            "success": success,
            "test_mode": request.test_mode
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")


@app.get("/status", response_model=StatusResponse)
async def get_system_status():
    """Get detailed system status"""
    try:
        config = load_config()
        health = await health_check()
        ingest_info = ingestion_status()

        # Safe config fields (exclude sensitive info)
        safe_config = {
            "embedding_model": config.get("embedding_model"),
            "llm_model": config.get("llm_model"),
            "chunk_size": config.get("chunk_size"),
            "chunk_overlap": config.get("chunk_overlap"),
            "api_host": config.get("api_host"),
            "api_port": config.get("api_port")
        }

        return StatusResponse(
            status="healthy" if health["database_connected"] else "degraded",
            database_connected=health["database_connected"],
            ingestion_status=ingest_info,
            config=safe_config
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Status error: {str(e)}")


@app.get("/config")
async def get_config_info():
    """Get limited configuration information (safe endpoint)"""
    config = load_config()

    # Return only safe configuration fields
    safe_config = {
        "embedding_model": config.get("embedding_model", "not set"),
        "llm_model": config.get("llm_model", "not set"),
        "chunk_size": config.get("chunk_size", "not set"),
        "chunk_overlap": config.get("chunk_overlap", "not set"),
        "api_host": config.get("api_host", "not set"),
        "api_port": config.get("api_port", "not set")
    }

    return {
        "message": "Configuration loaded successfully",
        "config": safe_config
    }


def start_server(host: str = None, port: int = None):
    """Start the FastAPI server"""
    config = load_config()

    if not host:
        host = config.get('api_host', '127.0.0.1')
    if not port:
        port = config.get('api_port', 8000)

    print(f"Starting Graph + Vector RAG API server at http://{host}:{port}")
    print(f"API docs available at http://{host}:{port}/docs")

    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=False,  # Set to True for development
        log_level="info"
    )


if __name__ == "__main__":
    # Run server directly
    import argparse

    parser = argparse.ArgumentParser(description='Start RAG API server')
    parser.add_argument('--host', default=None, help='Server host (default: from config)')
    parser.add_argument('--port', type=int, default=None, help='Server port (default: from config)')

    args = parser.parse_args()
    start_server(host=args.host, port=args.port)
