"""
retrieval_pipeline.py — Hybrid Graph-RAG Retrieval Pipeline
============================================================
MODULE: Core Retrieval Engine

CONCEPT:
  Hybrid retrieval combines two complementary signals:
  
  1. SEMANTIC SIMILARITY (dense vector search via FAISS)
     - Finds cases with similar facts/context
     - Fast O(log n) lookup; captures paraphrase similarity
     - Scores range: [0, 1] cosine similarity
  
  2. CITATION GRAPH TRAVERSAL (Graph-RAG via Neo4j)
     - Finds cases connected via citation relationships
     - Captures legal authority and precedent structure
     - Scores based on graph path length and citation frequency
  
  HYBRID FORMULA:
    final_score = α × semantic_score + β × graph_score + γ × citation_authority
    where α=0.5, β=0.3, γ=0.2 (tunable weights)

PIPELINE STAGES:
  Input Case
    ↓ [Stage 1] Embedding Generation
    ↓ [Stage 2] FAISS Semantic Search → top-K cases
    ↓ [Stage 3] Graph Expansion → citation neighbors per case
    ↓ [Stage 4] Candidate Pool Merger → deduplicated enriched pool
    ↓ [Stage 5] Hybrid Scoring → weighted score per candidate
    ↓ [Stage 6] Ranking → top-1 recommendation

OPTIMIZATION:
  - Async parallel FAISS + Graph queries
  - Cache frequently accessed graph neighborhoods
  - IPC section boosting: +0.1 if IPC sections match
  - Evidence strength matching: +0.05 if strength matches
"""

import json
import asyncio
from typing import List, Dict, Optional, Tuple
from loguru import logger
from backend.core.config import settings
from backend.core.models import CaseInput, LegalCaseRecord, SimilarCase
from backend.embeddings.embedding_pipeline import embedding_pipeline
from backend.graph.graph_builder import graph_retriever
from backend.citation.citation_parser import mapper as citation_mapper


# ─────────────────────────────────────────────
# Scoring Weights (tunable)
# ─────────────────────────────────────────────

ALPHA = 0.50   # semantic similarity weight
BETA  = 0.30   # graph traversal score weight
GAMMA = 0.20   # citation authority weight

IPC_MATCH_BONUS    = 0.10   # bonus for matching IPC sections
EVIDENCE_BONUS     = 0.05   # bonus for matching evidence strength
COURT_TIER_BONUS   = 0.05   # bonus for Supreme Court precedent


# ─────────────────────────────────────────────
# HybridRetrievalPipeline
# ─────────────────────────────────────────────

class HybridRetrievalPipeline:
    """
    Orchestrates the full Graph-RAG hybrid retrieval.

    Usage:
        pipeline = HybridRetrievalPipeline()
        candidates = pipeline.retrieve(case_input, top_k=5)
    """

    def __init__(self):
        self._citation_authority = citation_mapper.compute_citation_authority()
        self._dataset_index = self._build_dataset_index()

    def _build_dataset_index(self) -> Dict[str, LegalCaseRecord]:
        """Build an in-memory index of case_id → LegalCaseRecord."""
        try:
            with open(settings.dataset_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            index = {}
            for item in raw:
                r = LegalCaseRecord(**item)
                index[r.case_id] = r
            logger.info(f"Dataset index built: {len(index)} records.")
            return index
        except Exception as e:
            logger.error(f"Dataset index build failed: {e}")
            return {}

    # ─── Stage 1+2: Semantic Search ─────────────────

    def semantic_search(
        self,
        query_text: str,
        top_k: int = None,
        threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        Run FAISS semantic similarity search.

        Returns:
            List of dicts with case_id, similarity_score, metadata
        """
        top_k = top_k or settings.top_k_retrieval
        results = embedding_pipeline.search(query_text, top_k=top_k, threshold=threshold)
        logger.info(f"Semantic search: {len(results)} results for query.")
        return results

    # ─── Stage 3: Graph Expansion ───────────────────

    def graph_expansion(
        self,
        semantic_results: List[Dict],
    ) -> Dict[str, Dict]:
        """
        For each semantically similar case, retrieve its graph neighborhood.

        Returns:
            Dict {case_id → enriched graph context dict}
        """
        expanded = {}
        for res in semantic_results:
            case_id = res.get("case_id")
            if not case_id:
                continue
            try:
                graph_ctx = graph_retriever.retrieve_by_case_id(case_id)
                expanded[case_id] = {
                    "semantic_result": res,
                    "graph_context": graph_ctx,
                }
            except Exception as e:
                logger.warning(f"Graph expansion failed for {case_id}: {e}")
                expanded[case_id] = {"semantic_result": res, "graph_context": {}}
        return expanded

    # ─── Stage 4: Pool Merger ───────────────────────

    def merge_candidate_pool(
        self,
        expanded: Dict[str, Dict],
        case_input: CaseInput,
    ) -> List[Dict]:
        """
        Deduplicate and enrich candidate pool from semantic + graph results.

        Adds:
        - IPC match bonus
        - Evidence strength match bonus
        - Court tier bonus (SC = highest authority)
        - Citation authority score
        """
        pool: Dict[str, Dict] = {}

        for case_id, data in expanded.items():
            sem = data["semantic_result"]
            semantic_score = sem.get("similarity_score", 0.0)

            # Base candidate from semantic result
            candidate = {
                "case_id": case_id,
                "case_name": sem.get("case_name", ""),
                "strategy": sem.get("strategy", ""),
                "court": sem.get("court", ""),
                "year": sem.get("year", 0),
                "outcome": sem.get("outcome", ""),
                "evidence_strength": sem.get("evidence_strength", ""),
                "case_type": sem.get("case_type", ""),
                "semantic_score": semantic_score,
                "graph_score": 0.0,
                "citation_authority": self._citation_authority.get(case_id, 0.0),
                "ipc_bonus": 0.0,
                "evidence_bonus": 0.0,
                "court_bonus": 0.0,
            }

            # IPC section match bonus
            input_ipc = set(case_input.ipc_sections)
            record = self._dataset_index.get(case_id)
            if record:
                dataset_ipc = set(record.ipc_sections)
                if input_ipc and input_ipc & dataset_ipc:
                    candidate["ipc_bonus"] = IPC_MATCH_BONUS

            # Evidence strength match bonus
            if case_input.evidence_strength.value == candidate["evidence_strength"]:
                candidate["evidence_bonus"] = EVIDENCE_BONUS

            # Court tier bonus
            if "Supreme Court" in candidate["court"] or " SC" in candidate["court"]:
                candidate["court_bonus"] = COURT_TIER_BONUS

            pool[case_id] = candidate

            # Also add graph-similar cases from this node
            graph_ctx = data.get("graph_context", {})
            for sim in graph_ctx.get("similar_cases", []):
                sim_id = sim.get("case_id", "")
                if not sim_id or sim_id in pool:
                    continue
                sim_record = self._dataset_index.get(sim_id)
                if sim_record:
                    pool[sim_id] = {
                        "case_id": sim_id,
                        "case_name": sim_record.case_name,
                        "strategy": sim_record.strategy,
                        "court": sim_record.court,
                        "year": sim_record.year,
                        "outcome": sim_record.outcome,
                        "evidence_strength": sim_record.evidence_strength,
                        "case_type": sim_record.case_type,
                        "semantic_score": 0.0,
                        "graph_score": sim.get("graph_score", 0.5),
                        "citation_authority": self._citation_authority.get(sim_id, 0.0),
                        "ipc_bonus": 0.0,
                        "evidence_bonus": 0.0,
                        "court_bonus": 0.0,
                    }

        return list(pool.values())

    # ─── Stage 5: Hybrid Scoring ─────────────────────

    def compute_hybrid_scores(self, candidates: List[Dict]) -> List[Dict]:
        """
        Apply weighted hybrid scoring formula to all candidates.

        Final Score = α×semantic + β×graph + γ×citation_authority
                    + ipc_bonus + evidence_bonus + court_bonus
        """
        for c in candidates:
            c["final_score"] = (
                ALPHA * c["semantic_score"]
                + BETA  * c["graph_score"]
                + GAMMA * c["citation_authority"]
                + c["ipc_bonus"]
                + c["evidence_bonus"]
                + c["court_bonus"]
            )
        return candidates

    # ─── Stage 6: Ranking ────────────────────────────

    def rank_candidates(self, candidates: List[Dict]) -> List[Dict]:
        """Sort candidates by final_score descending."""
        return sorted(candidates, key=lambda x: x["final_score"], reverse=True)

    # ─── Main Pipeline ───────────────────────────────

    def retrieve(
        self,
        case_input: CaseInput,
        top_k: int = None,
        threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        Full hybrid retrieval pipeline.

        Args:
            case_input: CaseInput from advocate
            top_k: Number of semantic results to start from
            threshold: Optional custom similarity threshold override

        Returns:
            Ranked list of candidate dicts with final_score
        """
        top_k = top_k or settings.top_k_retrieval
        # Determine active threshold
        active_threshold = threshold if threshold is not None else case_input.similarity_threshold

        # Build query text combining all input fields
        query_parts = [case_input.case_description]
        if case_input.ipc_sections:
            query_parts.append("IPC sections: " + ", ".join(case_input.ipc_sections))
        if case_input.case_type:
            query_parts.append(f"Case type: {case_input.case_type.value}")
        if case_input.evidence_strength:
            query_parts.append(f"Evidence: {case_input.evidence_strength.value}")
        if case_input.additional_context:
            query_parts.append(case_input.additional_context)

        query_text = ". ".join(query_parts)
        logger.info(f"Hybrid retrieval for: {query_text[:80]}...")

        # Stage 1+2: Semantic search
        semantic_results = self.semantic_search(query_text, top_k=top_k, threshold=active_threshold)
        if not semantic_results:
            logger.warning("No semantic results found.")
            return []

        # Stage 3: Graph expansion
        expanded = self.graph_expansion(semantic_results)

        # Stage 4: Pool merge
        pool = self.merge_candidate_pool(expanded, case_input)

        # Stage 5: Hybrid scoring
        scored = self.compute_hybrid_scores(pool)

        # Stage 6: Ranking
        ranked = self.rank_candidates(scored)

        logger.info(
            f"Retrieval complete: {len(ranked)} candidates ranked. "
            f"Top score: {ranked[0]['final_score']:.3f}" if ranked else "No candidates."
        )
        return ranked

    def to_similar_case(self, candidate: Dict) -> SimilarCase:
        """Convert a ranked candidate dict to SimilarCase response model."""
        return SimilarCase(
            case_id=candidate["case_id"],
            case_name=candidate.get("case_name", ""),
            court=candidate.get("court", ""),
            year=candidate.get("year", 0),
            outcome=candidate.get("outcome", ""),
            similarity_score=round(candidate.get("final_score", 0.0), 4),
            strategy=candidate.get("strategy", ""),
            evidence_strength=candidate.get("evidence_strength", ""),
        )


# Singleton
hybrid_pipeline = HybridRetrievalPipeline()
