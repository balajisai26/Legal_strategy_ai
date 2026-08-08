"""
main.py — FastAPI Application Entry Point
==========================================
Production-grade async FastAPI backend for the
Legal Strategy Recommendation System.

ENDPOINTS:
  GET  /health                  — System health check
  POST /recommend               — Top-1 strategy recommendation (primary)
  POST /search/citations        — Citation search
  GET  /search/semantic         — Semantic case search
  GET  /graph/{case_id}         — Citation graph for visualization
  GET  /graph/traverse/{case_id}— Graph traversal results
  GET  /cases/{case_id}         — Individual case details
  GET  /citations/validate      — Validate a citation string
  GET  /docs                    — FastAPI Swagger UI

FEATURES:
  - Async endpoints for all I/O-bound operations
  - Request validation via Pydantic models
  - Structured JSON error responses
  - CORS enabled for Streamlit frontend
  - Startup event initializes all singletons
  - Loguru structured logging per request
"""

import asyncio
import json
import pickle
import re
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional

import os
import nltk

# ---------------------------------------------------------------------------
# NLTK data setup
# Cloud deployments may not have NLTK corpora installed globally.
# Keep the required resources in the application environment and download
# them automatically if they are missing.
# ---------------------------------------------------------------------------
NLTK_DATA_DIR = Path(
    os.getenv(
        "NLTK_DATA_DIR",
        str(Path(__file__).resolve().parents[2] / "nltk_data"),
    )
)
NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)

if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))


def _ensure_nltk_resource(resource_path: str, package: str) -> None:
    try:
        nltk.data.find(resource_path)
    except LookupError:
        print(f"NLTK resource missing; downloading: {package}")
        success = nltk.download(
            package,
            download_dir=str(NLTK_DATA_DIR),
            quiet=True,
        )
        if not success:
            raise RuntimeError(
                f"Unable to download required NLTK resource: {package}"
            )


# The verdict predictor uses stopwords and WordNet lemmatization.
_ensure_nltk_resource("corpora/stopwords", "stopwords")
_ensure_nltk_resource("corpora/wordnet", "wordnet")
_ensure_nltk_resource("corpora/omw-1.4", "omw-1.4")

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from backend.core.config import settings
from backend.core.models import (
    CaseInput,
    RecommendationResponse,
    CitationSearchRequest,
    GraphTraversalRequest,
    CitationGraphResponse,
    CitationGraphNode,
    CitationGraphEdge,
    HealthResponse,
    LegalCaseRecord,
    VerdictPredictionRequest,
    VerdictPredictionResponse,
)
from backend.embeddings.embedding_pipeline import embedding_pipeline
from backend.retrieval.retrieval_pipeline import hybrid_pipeline
from backend.ranking.ranking_engine import ranking_engine
from backend.graph.graph_builder import graph_builder, graph_retriever
from backend.citation.citation_parser import (
    extractor as citation_extractor,
    validator as citation_validator,
    normalizer as citation_normalizer,
)

# Global reference for ML verdict predictor pipeline
verdict_predictor_pipeline = None

def utils_preprocess_text(text, flg_stemm=False, flg_lemm=True, lst_stopwords=None):
    """Clean and lemmatize input text identically to the ML training pipeline."""
    text = re.sub(r'[^\w\s]', '', str(text).lower().strip())
    lst_text = text.split()
    if lst_stopwords is not None:
        lst_text = [word for word in lst_text if word not in lst_stopwords]
    if flg_stemm:
        ps = nltk.stem.porter.PorterStemmer()
        lst_text = [ps.stem(word) for word in lst_text]
    if flg_lemm:
        lem = nltk.stem.wordnet.WordNetLemmatizer()
        lst_text = [lem.lemmatize(word) for word in lst_text]
    return " ".join(lst_text)


# ─────────────────────────────────────────────
# Lifespan (startup / shutdown)
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize all components at startup.
    FAISS index is built/loaded, Neo4j is connected.
    """
    logger.info("=== Legal Strategy AI — Starting Up ===")

    # Initialize embedding pipeline (FAISS index)
    loop = asyncio.get_event_loop()
    initialized = await loop.run_in_executor(None, embedding_pipeline.initialize)
    if initialized:
        logger.info("✓ Embedding pipeline ready.")
    else:
        logger.warning("⚠ Embedding pipeline initialization failed. Semantic search may not work.")

    # Load Verdict Predictor ML Model
    global verdict_predictor_pipeline
    model_path = Path(__file__).parent.parent / "core" / "verdict_predictor.pkl"
    try:
        if model_path.exists():
            with open(model_path, "rb") as f_model:
                verdict_predictor_pipeline = pickle.load(f_model)
            logger.info("✓ Verdict Predictor ML pipeline loaded successfully.")
        else:
            logger.warning(f"⚠ Verdict Predictor model file not found at: {model_path}")
    except Exception as e:
        logger.error(f"⚠ Failed to load Verdict Predictor model: {e}")

    # Try Neo4j connection (non-blocking — graph features degrade gracefully)
    try:
        from backend.core.database import neo4j_manager
        neo4j_manager.connect()
        neo4j_manager.setup_schema()
        # Build graph (idempotent — MERGE nodes)
        await loop.run_in_executor(None, graph_builder.build_from_dataset)
        logger.info("✓ Neo4j knowledge graph ready.")
    except Exception as e:
        logger.warning(f"⚠ Neo4j not available: {e}. Graph features disabled.")

    logger.info("=== Startup complete. API ready. ===")
    yield
    logger.info("=== Legal Strategy AI — Shutting Down ===")


# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────

app = FastAPI(
    title="Legal Strategy Recommendation API",
    description=(
        "Graph-RAG powered legal strategy recommendation system "
        "for Indian legal case analysis and precedent retrieval. "
        "Strictly for educational legal-tech and research purposes."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Health Check
# ─────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    System health check — verifies all components are operational.
    
    Returns status of Neo4j, vector store, embedding model, and dataset.
    """
    neo4j_status = "offline"
    try:
        from backend.core.database import neo4j_manager
        neo4j_manager.run_query("RETURN 1 AS ok")
        neo4j_status = "connected"
    except Exception:
        pass

    vector_status = "loaded" if embedding_pipeline._initialized else "not_loaded"

    return HealthResponse(
        status="healthy",
        neo4j=neo4j_status,
        vector_store=f"{settings.vector_store_type}: {vector_status}",
        embedding_model=settings.embedding_model,
        dataset_loaded=bool(hybrid_pipeline._dataset_index),
    )


# ─────────────────────────────────────────────
# Primary Recommendation Endpoint
# ─────────────────────────────────────────────

@app.post(
    "/recommend",
    response_model=RecommendationResponse,
    tags=["Recommendation"],
    summary="Get Top-1 Legal Strategy Recommendation",
)
async def get_recommendation(case_input: CaseInput):
    """
    **Primary endpoint** — Submit a legal case and receive the single
    best legal strategy recommendation.

    Workflow:
    1. Generate embedding for case description
    2. Semantic similarity search (FAISS)
    3. Citation graph traversal (Neo4j)
    4. Hybrid scoring (semantic + graph + citation authority)
    5. Ranking and top-1 selection
    6. IPC section analysis + reasoning generation

    **Input Example:**
    ```json
    {
      "case_description": "Accused charged with theft. Single witness, no recovery.",
      "case_type": "theft",
      "ipc_sections": ["379"],
      "evidence_strength": "weak"
    }
    ```

    **Returns:** Single best legal strategy with precedent, citations, and reasoning.
    
    ⚠️ For educational/research purposes only. Not legal advice.
    """
    logger.info(
        f"Recommendation request | type={case_input.case_type} | "
        f"evidence={case_input.evidence_strength}"
    )

    try:
        # Run hybrid retrieval in thread pool (CPU-bound)
        loop = asyncio.get_event_loop()
        ranked = await loop.run_in_executor(
            None, lambda: hybrid_pipeline.retrieve(case_input)
        )

        # Generate top-1 recommendation
        recommendation = await loop.run_in_executor(
            None, lambda: ranking_engine.get_top1_recommendation(ranked, case_input)
        )

        logger.info(
            f"Recommendation generated | confidence={recommendation.confidence_score} | "
            f"top_case={recommendation.top_precedent.case_id}"
        )
        return recommendation

    except Exception as e:
        logger.error(f"Recommendation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Recommendation engine error: {str(e)}",
        )


# ─────────────────────────────────────────────
# Semantic Search
# ─────────────────────────────────────────────

@app.get("/search/semantic", tags=["Search"], summary="Semantic Case Search")
async def semantic_search(
    query: str = Query(..., min_length=5, description="Natural language query"),
    top_k: int = Query(5, ge=1, le=20),
    threshold: Optional[float] = Query(None, description="Optional custom similarity threshold override"),
):
    """
    Search similar legal cases using semantic vector similarity.
    Returns ranked list of similar cases without generating a recommendation.

    Example query: "theft case with weak evidence and no recovery"
    """
    try:
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None, lambda: embedding_pipeline.search(query, top_k=top_k, threshold=threshold)
        )
        return {"query": query, "results": results, "count": len(results)}
    except Exception as e:
        logger.error(f"Semantic search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────
# Citation Search
# ─────────────────────────────────────────────

@app.post("/search/citations", tags=["Citations"], summary="Search Citations")
async def search_citations(request: CitationSearchRequest):
    """
    Extract and validate legal citations from query text.
    Returns found citations with validation status and type classification.

    Supports: AIR citations, SCC citations, internal case references (IND001),
    IPC section references, NDPS Act, IT Act.
    """
    extracted = citation_extractor.extract_all(request.query)
    flat = citation_extractor.extract_flat(request.query)
    validated = citation_validator.validate_batch(flat)
    ipc = citation_extractor.extract_ipc_sections(request.query)

    return {
        "query": request.query,
        "extracted_by_type": extracted,
        "all_citations": flat,
        "validation_results": validated,
        "ipc_sections_found": ipc,
        "total_found": len(flat),
    }


# ─────────────────────────────────────────────
# Citation Validation
# ─────────────────────────────────────────────

@app.get("/citations/validate", tags=["Citations"], summary="Validate a Citation")
async def validate_citation(citation: str = Query(..., description="Citation string to validate")):
    """
    Validate a single citation string.
    Returns validation status, type, and confidence score.

    Example: /citations/validate?citation=AIR 2019 SC 2341
    """
    result = citation_validator.validate(citation)
    return result


# ─────────────────────────────────────────────
# Graph Endpoints
# ─────────────────────────────────────────────

@app.get(
    "/graph/{case_id}",
    response_model=CitationGraphResponse,
    tags=["Graph"],
    summary="Get Citation Graph for Visualization",
)
async def get_citation_graph(case_id: str):
    """
    Returns nodes and edges of the citation graph for a given case.
    Used by the Streamlit dashboard for interactive visualization.

    Includes: case node, citation nodes, similar case nodes, all edges.
    """
    try:
        loop = asyncio.get_event_loop()
        graph_data = await loop.run_in_executor(
            None, lambda: graph_retriever.get_case_graph_for_viz(case_id)
        )

        nodes = [
            CitationGraphNode(
                id=n["id"],
                label=n["label"],
                node_type=n["node_type"],
                properties={"color": n.get("color", "#ccc")},
            )
            for n in graph_data["nodes"]
        ]
        edges = [
            CitationGraphEdge(
                source=e["source"],
                target=e["target"],
                relationship=e["relationship"],
            )
            for e in graph_data["edges"]
        ]

        return CitationGraphResponse(
            nodes=nodes,
            edges=edges,
            center_case_id=case_id,
        )
    except Exception as e:
        logger.error(f"Graph fetch failed for {case_id}: {e}")
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found in graph.")


@app.post("/graph/traverse", tags=["Graph"], summary="Graph Traversal")
async def traverse_graph(request: GraphTraversalRequest):
    """
    Traverse the citation graph from a starting case node.
    Returns citations, similar cases, and strategy nodes.
    """
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: graph_retriever.retrieve_by_case_id(request.case_id, request.depth),
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────
# Case Detail
# ─────────────────────────────────────────────

@app.get("/cases/{case_id}", tags=["Cases"], summary="Get Case Details")
async def get_case(case_id: str):
    """
    Retrieve full details for a specific case from the dataset.
    """
    record = hybrid_pipeline._dataset_index.get(case_id.upper())
    if not record:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found.")
    return record.model_dump()


@app.get("/cases", tags=["Cases"], summary="List All Cases")
async def list_cases(
    case_type: Optional[str] = None,
    outcome: Optional[str] = None,
    limit: int = Query(20, ge=1, le=100),
):
    """
    List cases from the dataset with optional type and outcome filters.
    """
    records = list(hybrid_pipeline._dataset_index.values())

    if case_type:
        records = [r for r in records if r.case_type == case_type]
    if outcome:
        records = [r for r in records if r.outcome.lower() == outcome.lower()]

    return {
        "total": len(records),
        "cases": [r.model_dump() for r in records[:limit]],
    }


# ─────────────────────────────────────────────
# Citation Authority Rankings
# ─────────────────────────────────────────────

@app.get("/citations/authority", tags=["Citations"], summary="Citation Authority Rankings")
async def citation_authority():
    """
    Returns cases ranked by citation authority score.
    Higher score = more frequently cited by other cases.
    Used in the hybrid ranking formula.
    """
    authority = hybrid_pipeline._citation_authority
    ranked = sorted(authority.items(), key=lambda x: x[1], reverse=True)
    return {
        "rankings": [
            {"case_id": cid, "authority_score": round(score, 4)}
            for cid, score in ranked
        ]
    }


# ─────────────────────────────────────────────
# Verdict Prediction (Machine Learning)
# ─────────────────────────────────────────────

@app.post(
    "/predict-verdict",
    response_model=VerdictPredictionResponse,
    tags=["Verdict Prediction"],
    summary="Predict Victory Probability",
)
async def predict_verdict(request: VerdictPredictionRequest):
    """
    **Verdict Prediction endpoint** — Submit case details and receive the victory/acquittal 
    probability calculated by our Random Forest classification pipeline.
    
    Uses identical lowercasing, punctuation removal, stopword removal, and word lemmatization.
    """
    if verdict_predictor_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Verdict prediction ML model is not loaded or available on this instance.",
        )

    try:
        # Clean the input facts text using the same pipeline preprocessor
        lst_stopwords = nltk.corpus.stopwords.words("english")
        cleaned_facts = utils_preprocess_text(
            request.case_description,
            flg_stemm=False,
            flg_lemm=True,
            lst_stopwords=lst_stopwords,
        )

        # Build feature DataFrame matching features expected by CountVectorizer
        import pandas as pd
        input_df = pd.DataFrame([{
            "facts_clean": cleaned_facts,
            "case_type": request.case_type.value,
            "court": request.court or "Supreme Court of India"
        }])

        # Get class probabilities
        probabilities = verdict_predictor_pipeline.predict_proba(input_df)[0]
        # Class 1 is Acquittal / Win (index 1)
        win_prob = float(probabilities[1])

        # Classify confidence / prediction category
        if win_prob >= 0.66:
            confidence_class = "High Victory Probability"
            outcome_prediction = "Acquittal / Appellant Win"
        elif win_prob >= 0.33:
            confidence_class = "Moderate / Arguable Case"
            outcome_prediction = "Balanced / Arguable Precedent"
        else:
            confidence_class = "High Conviction Risk"
            outcome_prediction = "Conviction / Respondent Win"

        logger.info(f"ML Verdict Prediction: win_prob={win_prob:.2%}, class={confidence_class}")
        return VerdictPredictionResponse(
            probability_win=win_prob,
            outcome_prediction=outcome_prediction,
            confidence_class=confidence_class,
        )
    except Exception as e:
        logger.error(f"Verdict prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction engine error: {str(e)}",
        )


# ─────────────────────────────────────────────
# Run (for local development)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug,
        log_level=settings.log_level.lower(),
    )