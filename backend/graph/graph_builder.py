"""
graph_builder.py — Neo4j Knowledge Graph Builder
=================================================
MODULE: Graph Intelligence Layer

CONCEPT:
  The Neo4j knowledge graph transforms flat case records into a
  connected semantic network. Nodes represent legal entities;
  edges capture their relationships.

  Node Types:
    (:LegalCase)    — individual judgments
    (:Citation)     — external/internal citation references
    (:IPCSection)   — Indian Penal Code sections
    (:Strategy)     — recommended legal strategies

  Edge Types:
    (case)-[:CITES]->(citation)           — case cites a reference
    (case)-[:USES_SECTION]->(ipc)         — case involves IPC section
    (case)-[:HAS_STRATEGY]->(strategy)    — case is linked to strategy
    (case)-[:SIMILAR_TO {score}]->(case)  — semantic similarity edge

  Graph-RAG uses this graph to:
  1. Start from semantically similar cases (via FAISS)
  2. Traverse CITES edges to find authoritative precedents
  3. Find other cases that cite the same authorities
  4. Aggregate strategy signals from the traversal cluster

ARCHITECTURE:
  Dataset JSON → GraphBuilder.build()
  → Neo4j nodes (MERGE idempotent)
  → Neo4j edges from citation pairs
  → SIMILAR_TO edges from embedding cosine similarity

OPTIMIZATION:
  - MERGE (not CREATE) prevents duplicate nodes on re-run
  - Batch Cypher transactions for speed (1000 ops/tx)
  - Pre-compute similarity matrix offline
"""

import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from loguru import logger
from backend.core.config import settings
from backend.core.database import neo4j_manager, CYPHER
from backend.core.models import LegalCaseRecord
from backend.citation.citation_parser import CitationNormalizer, CitationRelationshipMapper


# ─────────────────────────────────────────────
# GraphBuilder
# ─────────────────────────────────────────────

class GraphBuilder:
    """
    Builds and populates the Neo4j legal knowledge graph.
    
    Workflow:
      1. Setup schema (constraints + indexes)
      2. Merge all case nodes
      3. Merge all citation nodes
      4. Merge all IPC section nodes
      5. Create all relationship edges
      6. (Optional) Add SIMILAR_TO edges from embeddings
    """

    def __init__(self):
        self.normalizer = CitationNormalizer()
        self.mapper = CitationRelationshipMapper()

    def build_from_dataset(
        self,
        dataset_path: Optional[str] = None,
        embeddings: Optional[np.ndarray] = None,
        records: Optional[List[LegalCaseRecord]] = None,
    ) -> bool:
        """
        Full graph construction pipeline.

        Args:
            dataset_path: Path to JSON dataset
            embeddings: Pre-computed embeddings for SIMILAR_TO edges
            records: Pre-loaded records (skips file load if provided)

        Returns:
            True if successful
        """
        try:
            # Ensure Neo4j is connected and schema is ready
            neo4j_manager.connect()
            neo4j_manager.setup_schema()

            # Load data
            if records is None:
                records = self._load_records(dataset_path or settings.dataset_path)

            logger.info(f"Building graph for {len(records)} cases...")

            # Build nodes
            self._merge_case_nodes(records)
            self._merge_citation_nodes(records)
            self._merge_ipc_nodes(records)
            self._merge_strategy_nodes(records)

            # Build edges
            self._create_cites_edges(records)
            self._create_ipc_edges(records)
            self._create_strategy_edges(records)

            # Optional: SIMILAR_TO edges from embedding matrix
            if embeddings is not None:
                self._create_similarity_edges(records, embeddings)

            logger.info("Knowledge graph built successfully.")
            return True

        except Exception as e:
            logger.error(f"Graph build failed: {e}")
            return False

    def _load_records(self, path: str) -> List[LegalCaseRecord]:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [LegalCaseRecord(**item) for item in raw]

    # ─── Node Merges ──────────────────────────────

    def _merge_case_nodes(self, records: List[LegalCaseRecord]):
        """Insert or update all LegalCase nodes."""
        logger.info("Merging case nodes...")
        for r in records:
            neo4j_manager.run_query(
                CYPHER["merge_case"],
                parameters={
                    "case_id": r.case_id,
                    "case_name": r.case_name,
                    "facts": r.facts,
                    "judgment": r.judgment,
                    "strategy": r.strategy,
                    "court": r.court,
                    "year": r.year,
                    "outcome": r.outcome,
                    "evidence_strength": r.evidence_strength,
                    "case_type": r.case_type,
                    "judge": r.judge,
                },
            )
        logger.info(f"Merged {len(records)} case nodes.")

    def _merge_citation_nodes(self, records: List[LegalCaseRecord]):
        """Insert Citation nodes for all citations referenced in cases."""
        logger.info("Merging citation nodes...")
        all_citations = set()
        for r in records:
            for cit in r.citations:
                all_citations.add(cit.strip())

        for cit in all_citations:
            cit_id = self.normalizer.to_citation_id(cit)
            neo4j_manager.run_query(
                CYPHER["merge_citation"],
                parameters={"citation_id": cit_id, "raw_text": cit},
            )
        logger.info(f"Merged {len(all_citations)} citation nodes.")

    def _merge_ipc_nodes(self, records: List[LegalCaseRecord]):
        """Insert IPCSection nodes for all IPC sections used."""
        logger.info("Merging IPC section nodes...")
        all_sections = set()
        for r in records:
            for sec in r.ipc_sections:
                all_sections.add(sec.strip())

        for sec in all_sections:
            neo4j_manager.run_query(
                CYPHER["merge_ipc"],
                parameters={"section_id": sec},
            )
        logger.info(f"Merged {len(all_sections)} IPC section nodes.")

    def _merge_strategy_nodes(self, records: List[LegalCaseRecord]):
        """Insert Strategy nodes for each case's strategy."""
        logger.info("Merging strategy nodes...")
        for r in records:
            strategy_id = f"STR_{r.case_id}"
            neo4j_manager.run_query(
                CYPHER["create_has_strategy"],
                parameters={
                    "strategy_id": strategy_id,
                    "text": r.strategy,
                    "case_type": r.case_type,
                    "case_id": r.case_id,
                },
            )
        logger.info(f"Merged {len(records)} strategy nodes.")

    # ─── Edge Creation ────────────────────────────

    def _create_cites_edges(self, records: List[LegalCaseRecord]):
        """Create (case)-[:CITES]->(citation) edges."""
        logger.info("Creating CITES edges...")
        count = 0
        for r in records:
            for cit in r.citations:
                cit_id = self.normalizer.to_citation_id(cit.strip())
                try:
                    neo4j_manager.run_query(
                        CYPHER["create_cites"],
                        parameters={"case_id": r.case_id, "citation_id": cit_id},
                    )
                    count += 1
                except Exception as e:
                    logger.warning(f"CITES edge failed ({r.case_id}→{cit_id}): {e}")
        logger.info(f"Created {count} CITES edges.")

    def _create_ipc_edges(self, records: List[LegalCaseRecord]):
        """Create (case)-[:USES_SECTION]->(ipc) edges."""
        logger.info("Creating USES_SECTION edges...")
        count = 0
        for r in records:
            for sec in r.ipc_sections:
                try:
                    neo4j_manager.run_query(
                        CYPHER["create_uses_section"],
                        parameters={"case_id": r.case_id, "section_id": sec.strip()},
                    )
                    count += 1
                except Exception as e:
                    logger.warning(f"IPC edge failed ({r.case_id}→{sec}): {e}")
        logger.info(f"Created {count} USES_SECTION edges.")

    def _create_strategy_edges(self, records: List[LegalCaseRecord]):
        """HAS_STRATEGY edges are created during strategy node merge."""
        logger.info("Strategy edges created during node merge (skipping duplicate step).")

    def _create_similarity_edges(
        self,
        records: List[LegalCaseRecord],
        embeddings: np.ndarray,
        threshold: float = 0.75,
    ):
        """
        Create (case)-[:SIMILAR_TO {similarity_score}]->(case) edges
        from the cosine similarity matrix.

        Only creates edges for pairs with score >= threshold to
        keep the graph sparse and meaningful.
        """
        logger.info("Computing similarity matrix for SIMILAR_TO edges...")
        # Cosine similarity matrix (vectors already L2-normalized)
        sim_matrix = np.dot(embeddings, embeddings.T)

        count = 0
        n = len(records)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                score = float(sim_matrix[i, j])
                if score >= threshold:
                    try:
                        neo4j_manager.run_query(
                            CYPHER["create_similar_to"],
                            parameters={
                                "case_id_1": records[i].case_id,
                                "case_id_2": records[j].case_id,
                                "score": score,
                            },
                        )
                        count += 1
                    except Exception as e:
                        logger.warning(f"SIMILAR_TO edge failed: {e}")

        logger.info(f"Created {count} SIMILAR_TO edges (threshold={threshold}).")


# ─────────────────────────────────────────────
# GraphRetriever — Graph-RAG Query Layer
# ─────────────────────────────────────────────

class GraphRetriever:
    """
    Graph-RAG retrieval: traverses Neo4j citation graph starting from
    semantically similar cases found by FAISS.

    Graph-RAG Pipeline:
      [Semantic Search] → top-K case IDs
      → [Graph Traversal] → citation neighbors + similar cases
      → [Aggregation] → merged candidate pool with graph scores
      → [Ranking] → top-1 strategy recommendation
    """

    def retrieve_by_case_id(
        self,
        case_id: str,
        depth: int = 2,
    ) -> Dict:
        """
        Retrieve full graph neighborhood of a case.

        Args:
            case_id: Starting case node ID
            depth: Citation traversal depth (1 or 2 hops)

        Returns:
            Dict with citations, similar_cases, strategies
        """
        result = {
            "case_id": case_id,
            "citations": [],
            "similar_cases": [],
            "strategies": [],
            "citation_authority": {},
        }

        try:
            # Get direct citations
            citations = neo4j_manager.run_query(
                CYPHER["case_citations"],
                parameters={"case_id": case_id},
            )
            result["citations"] = [dict(r["ci"]) for r in citations]

            # Get similar cases
            similar = neo4j_manager.run_query(
                CYPHER["similar_cases"],
                parameters={"case_id": case_id, "limit": 5},
            )
            result["similar_cases"] = [
                {**dict(r["similar"]), "graph_score": r["score"]}
                for r in similar
            ]

            # Get strategy
            strategies = neo4j_manager.run_query(
                CYPHER["case_strategy"],
                parameters={"case_id": case_id},
            )
            result["strategies"] = [dict(r["s"]) for r in strategies]

        except Exception as e:
            logger.error(f"Graph retrieval failed for {case_id}: {e}")

        return result

    def retrieve_for_case_pool(
        self,
        case_ids: List[str],
    ) -> List[Dict]:
        """
        Retrieve graph context for a list of case IDs (from FAISS results).
        Aggregates all citations and similar cases into a ranked pool.

        Args:
            case_ids: List of case IDs from semantic search

        Returns:
            List of enriched case dicts with graph context
        """
        results = []
        for cid in case_ids:
            enriched = self.retrieve_by_case_id(cid)
            results.append(enriched)
        return results

    def get_case_graph_for_viz(self, case_id: str) -> Dict:
        """
        Return nodes and edges for citation graph visualization.
        Used by Streamlit pyvis graph component.
        """
        nodes = []
        edges = []

        # Center node
        nodes.append({
            "id": case_id,
            "label": case_id,
            "node_type": "LegalCase",
            "color": "#4A90D9",
        })

        # Citation nodes
        citations = neo4j_manager.run_query(
            CYPHER["case_citations"],
            parameters={"case_id": case_id},
        )
        for r in citations:
            cit = dict(r["ci"])
            cit_id = cit.get("citation_id", "?")
            nodes.append({
                "id": cit_id,
                "label": cit.get("raw_text", cit_id)[:30],
                "node_type": "Citation",
                "color": "#E8A838",
            })
            edges.append({
                "source": case_id,
                "target": cit_id,
                "relationship": "CITES",
            })

        # Similar case nodes
        similar = neo4j_manager.run_query(
            CYPHER["similar_cases"],
            parameters={"case_id": case_id, "limit": 3},
        )
        for r in similar:
            sim = dict(r["similar"])
            sim_id = sim.get("case_id", "?")
            nodes.append({
                "id": sim_id,
                "label": sim.get("case_name", sim_id)[:30],
                "node_type": "LegalCase",
                "color": "#7BC47F",
            })
            edges.append({
                "source": case_id,
                "target": sim_id,
                "relationship": f"SIMILAR_TO ({r['score']:.2f})",
            })

        return {"nodes": nodes, "edges": edges, "center_case_id": case_id}


# Singleton exports
graph_builder = GraphBuilder()
graph_retriever = GraphRetriever()
