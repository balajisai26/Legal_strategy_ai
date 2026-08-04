"""
setup_system.py — One-Shot System Initialization Script
========================================================
Run this script ONCE after installation to:
  1. Validate dataset
  2. Build FAISS vector index
  3. Connect to Neo4j and setup schema
  4. Build knowledge graph nodes and edges
  5. Compute and store similarity edges
  6. Run a test recommendation to verify everything works

Usage:
    python scripts/setup_system.py
    python scripts/setup_system.py --skip-neo4j     (if no Neo4j)
    python scripts/setup_system.py --rebuild-index   (force rebuild FAISS)
"""

import sys
import json
import argparse
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from backend.core.config import settings


def parse_args():
    parser = argparse.ArgumentParser(description="Legal Strategy AI System Setup")
    parser.add_argument("--skip-neo4j", action="store_true", help="Skip Neo4j graph build")
    parser.add_argument("--rebuild-index", action="store_true", help="Force rebuild FAISS index")
    parser.add_argument("--test-only", action="store_true", help="Only run test recommendation")
    return parser.parse_args()


def step(msg: str):
    logger.info(f"\n{'='*60}\n  STEP: {msg}\n{'='*60}")


def validate_dataset() -> list:
    """Validate the JSON dataset is correct."""
    step("Validating Dataset")
    path = settings.dataset_path
    if not Path(path).exists():
        logger.error(f"Dataset not found: {path}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    required_fields = ["case_id", "case_name", "facts", "strategy", "court", "year", "outcome"]
    errors = []
    for i, record in enumerate(data):
        for field in required_fields:
            if field not in record:
                errors.append(f"Record {i} ({record.get('case_id','?')}) missing: {field}")

    if errors:
        for e in errors:
            logger.error(e)
        sys.exit(1)

    logger.info(f"✓ Dataset valid: {len(data)} records, all required fields present.")
    return data


def build_embedding_index(force_rebuild: bool = False) -> tuple:
    """Build or load the FAISS embedding index."""
    step("Building Embedding Index")

    from backend.embeddings.embedding_pipeline import EmbeddingPipeline, EmbeddingModel
    from backend.core.models import LegalCaseRecord
    import numpy as np

    # Load records
    with open(settings.dataset_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    records = [LegalCaseRecord(**r) for r in raw]

    pipeline = EmbeddingPipeline()

    if force_rebuild:
        # Delete cached index
        idx_path = Path(settings.faiss_index_path)
        if idx_path.exists():
            idx_path.unlink()
            idx_path.with_suffix(".pkl").unlink(missing_ok=True)
            logger.info("Deleted existing index for rebuild.")

    # Generate embeddings
    model = EmbeddingModel()
    texts = [r.to_embedding_text() for r in records]
    logger.info(f"Encoding {len(texts)} case documents...")
    embeddings = model.encode(texts)
    logger.info(f"Embeddings shape: {embeddings.shape}")

    # Build and save index
    pipeline.store.build(records, embeddings)
    pipeline.store.save()
    pipeline._initialized = True

    logger.info("✓ FAISS index built and saved.")
    return pipeline, records, embeddings


def build_knowledge_graph(records, embeddings, skip: bool = False):
    """Build Neo4j knowledge graph."""
    if skip:
        logger.warning("Skipping Neo4j graph build (--skip-neo4j flag).")
        return

    step("Building Neo4j Knowledge Graph")
    try:
        from backend.core.database import neo4j_manager
        from backend.graph.graph_builder import GraphBuilder
        from backend.core.models import LegalCaseRecord

        neo4j_manager.connect()
        neo4j_manager.setup_schema()

        builder = GraphBuilder()
        builder.build_from_dataset(records=records, embeddings=embeddings)
        logger.info("✓ Knowledge graph built successfully.")

    except Exception as e:
        logger.warning(f"Neo4j graph build failed (may not be running): {e}")
        logger.info("You can run the system without Neo4j — graph features will be disabled.")


def run_test_recommendation():
    """Run an end-to-end test recommendation to verify everything works."""
    step("Running Test Recommendation")

    from backend.core.models import CaseInput, CaseType, EvidenceStrength
    from backend.retrieval.retrieval_pipeline import HybridRetrievalPipeline
    from backend.ranking.ranking_engine import RankingEngine

    test_input = CaseInput(
        case_description=(
            "My client is accused of theft under IPC 379. The prosecution has presented "
            "only one witness who claims to have seen the accused near the scene of crime. "
            "No stolen property has been recovered. The accused has no prior criminal record."
        ),
        case_type=CaseType.theft,
        ipc_sections=["379"],
        evidence_strength=EvidenceStrength.weak,
    )

    logger.info(f"Test Input: {test_input.case_description[:80]}...")

    pipeline = HybridRetrievalPipeline()
    ranked = pipeline.retrieve(test_input)

    if not ranked:
        logger.error("No candidates retrieved — check embedding pipeline.")
        return

    logger.info(f"Retrieved {len(ranked)} candidates.")
    logger.info(f"Top candidate: {ranked[0]['case_id']} — score: {ranked[0]['final_score']:.4f}")

    engine = RankingEngine()
    result = engine.get_top1_recommendation(ranked, test_input)

    logger.info(f"\n{'='*60}")
    logger.info(f"RECOMMENDATION: {result.recommendation}")
    logger.info(f"CONFIDENCE:     {result.confidence_score:.1%}")
    logger.info(f"TOP PRECEDENT:  {result.top_precedent.case_name}")
    logger.info(f"{'='*60}\n")
    logger.info("✓ Test recommendation completed successfully!")


def print_summary():
    """Print system access URLs."""
    step("Setup Complete — System Ready")
    logger.info("""
    ╔══════════════════════════════════════════════════════════╗
    ║           Legal Strategy AI — System Ready              ║
    ╠══════════════════════════════════════════════════════════╣
    ║                                                          ║
    ║  FastAPI Backend:                                        ║
    ║    Start:  uvicorn backend.api.main:app --reload         ║
    ║    URL:    http://localhost:8000                          ║
    ║    Docs:   http://localhost:8000/docs                    ║
    ║                                                          ║
    ║  Streamlit Dashboard:                                    ║
    ║    Start:  streamlit run frontend/streamlit_app.py       ║
    ║    URL:    http://localhost:8501                          ║
    ║                                                          ║
    ║  Neo4j Browser:                                          ║
    ║    URL:    http://localhost:7474                          ║
    ║    Auth:   neo4j / legalai2024                           ║
    ║                                                          ║
    ║  Docker (all services):                                  ║
    ║    docker-compose up --build                             ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """)


def main():
    args = parse_args()
    start = time.time()

    logger.info("Legal Strategy AI — System Setup Starting...")

    if args.test_only:
        run_test_recommendation()
        return

    # Step 1: Validate dataset
    validate_dataset()

    # Step 2: Build FAISS index
    pipeline, records, embeddings = build_embedding_index(
        force_rebuild=args.rebuild_index
    )

    # Step 3: Build knowledge graph
    build_knowledge_graph(records, embeddings, skip=args.skip_neo4j)

    # Step 4: Test end-to-end
    run_test_recommendation()

    elapsed = time.time() - start
    logger.info(f"Total setup time: {elapsed:.1f}s")

    # Print access info
    print_summary()


if __name__ == "__main__":
    main()
