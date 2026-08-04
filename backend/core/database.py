"""
database.py — Neo4j Connection Manager & Schema Setup
======================================================
Manages async-compatible Neo4j driver lifecycle.
Provides helper functions for Cypher query execution.

CONCEPT:
  Neo4j is a graph database where:
  - NODES represent entities (LegalCase, Citation, IPCSection, Strategy)
  - RELATIONSHIPS represent connections (CITES, USES_SECTION, HAS_STRATEGY)
  
  This enables Graph-RAG traversal: start at a case node,
  traverse citation edges, retrieve related judgments and strategies.

SCHEMA:
  (:LegalCase {case_id, case_name, facts, judgment, strategy,
               court, year, outcome, evidence_strength, case_type})
  (:Citation  {citation_id, raw_text, court, year, is_sc})
  (:IPCSection{section_id, description})
  (:Strategy  {strategy_id, text, case_type})

  (case)-[:CITES]->(citation)
  (case)-[:USES_SECTION]->(ipc)
  (case)-[:HAS_STRATEGY]->(strategy)
  (case)-[:SIMILAR_TO {similarity_score}]->(case)
"""

from neo4j import GraphDatabase, AsyncGraphDatabase
from neo4j.exceptions import ServiceUnavailable
from loguru import logger
from backend.core.config import settings
from typing import Optional, List, Dict, Any


class Neo4jManager:
    """
    Singleton Neo4j connection manager.
    Supports both sync and async driver patterns.
    """

    _instance: Optional["Neo4jManager"] = None
    _driver = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def connect(self):
        """Establish synchronous Neo4j connection."""
        try:
            self._driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
            self._driver.verify_connectivity()
            logger.info(f"Neo4j connected: {settings.neo4j_uri}")
        except ServiceUnavailable as e:
            logger.error(f"Neo4j connection failed: {e}")
            raise

    def close(self):
        """Close Neo4j connection."""
        if self._driver:
            self._driver.close()
            logger.info("Neo4j connection closed.")

    def get_session(self):
        """Return a Neo4j session."""
        if not self._driver:
            self.connect()
        return self._driver.session()

    def run_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute a Cypher query and return results as list of dicts.
        
        Args:
            query: Cypher query string
            parameters: Query parameters dict
            
        Returns:
            List of record dicts
        """
        parameters = parameters or {}
        with self.get_session() as session:
            try:
                result = session.run(query, **parameters)
                records = [dict(record) for record in result]
                logger.debug(f"Query returned {len(records)} records.")
                return records
            except Exception as e:
                logger.error(f"Cypher query failed: {e}\nQuery: {query}")
                raise

    def setup_schema(self):
        """
        Create Neo4j indexes and constraints for the legal graph schema.
        Must be called once during initialization.
        """
        schema_queries = [
            # Constraints (enforce uniqueness)
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:LegalCase) REQUIRE c.case_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ci:Citation) REQUIRE ci.citation_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (i:IPCSection) REQUIRE i.section_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Strategy) REQUIRE s.strategy_id IS UNIQUE",

            # Indexes (speed up lookups)
            "CREATE INDEX IF NOT EXISTS FOR (c:LegalCase) ON (c.case_type)",
            "CREATE INDEX IF NOT EXISTS FOR (c:LegalCase) ON (c.year)",
            "CREATE INDEX IF NOT EXISTS FOR (c:LegalCase) ON (c.outcome)",
            "CREATE INDEX IF NOT EXISTS FOR (c:LegalCase) ON (c.evidence_strength)",
            "CREATE INDEX IF NOT EXISTS FOR (ci:Citation) ON (ci.raw_text)",
        ]

        with self.get_session() as session:
            for q in schema_queries:
                try:
                    session.run(q)
                    logger.debug(f"Schema applied: {q[:60]}...")
                except Exception as e:
                    logger.warning(f"Schema query skipped (may exist): {e}")

        logger.info("Neo4j schema setup complete.")


# ---------- Cypher Query Library ----------

CYPHER = {
    # Find cases by type and evidence strength
    "cases_by_type": """
        MATCH (c:LegalCase)
        WHERE c.case_type = $case_type
        RETURN c
        ORDER BY c.year DESC
        LIMIT $limit
    """,

    # Get all citations for a case
    "case_citations": """
        MATCH (c:LegalCase {case_id: $case_id})-[:CITES]->(ci:Citation)
        RETURN ci
    """,

    # Get similar cases via graph relationship
    "similar_cases": """
        MATCH (c:LegalCase {case_id: $case_id})-[r:SIMILAR_TO]->(similar:LegalCase)
        RETURN similar, r.similarity_score AS score
        ORDER BY score DESC
        LIMIT $limit
    """,

    # Citation chain traversal (2-hop)
    "citation_chain": """
        MATCH path = (c:LegalCase {case_id: $case_id})-[:CITES*1..2]->(ci)
        RETURN path, nodes(path) AS nodes, relationships(path) AS rels
        LIMIT 20
    """,

    # Cases that cite a specific citation
    "cases_citing": """
        MATCH (c:LegalCase)-[:CITES]->(ci:Citation {citation_id: $citation_id})
        RETURN c
    """,

    # Get strategy for a case
    "case_strategy": """
        MATCH (c:LegalCase {case_id: $case_id})-[:HAS_STRATEGY]->(s:Strategy)
        RETURN s
    """,

    # Top strategies by case type
    "top_strategies": """
        MATCH (c:LegalCase)-[:HAS_STRATEGY]->(s:Strategy)
        WHERE c.case_type = $case_type AND c.outcome = $outcome
        RETURN s.text AS strategy, COUNT(c) AS frequency
        ORDER BY frequency DESC
        LIMIT 3
    """,

    # Full graph for a case (for visualization)
    "case_graph": """
        MATCH (c:LegalCase {case_id: $case_id})
        OPTIONAL MATCH (c)-[r1:CITES]->(ci:Citation)
        OPTIONAL MATCH (c)-[r2:USES_SECTION]->(ipc:IPCSection)
        OPTIONAL MATCH (c)-[r3:HAS_STRATEGY]->(s:Strategy)
        OPTIONAL MATCH (c)-[r4:SIMILAR_TO]->(sim:LegalCase)
        RETURN c, ci, ipc, s, sim,
               collect(r1) AS cite_rels,
               collect(r2) AS ipc_rels,
               collect(r4) AS sim_rels
    """,

    # Insert or merge LegalCase node
    "merge_case": """
        MERGE (c:LegalCase {case_id: $case_id})
        SET c.case_name = $case_name,
            c.facts = $facts,
            c.judgment = $judgment,
            c.strategy = $strategy,
            c.court = $court,
            c.year = $year,
            c.outcome = $outcome,
            c.evidence_strength = $evidence_strength,
            c.case_type = $case_type,
            c.judge = $judge
        RETURN c
    """,

    # Insert or merge Citation node
    "merge_citation": """
        MERGE (ci:Citation {citation_id: $citation_id})
        SET ci.raw_text = $raw_text
        RETURN ci
    """,

    # Insert or merge IPCSection node
    "merge_ipc": """
        MERGE (i:IPCSection {section_id: $section_id})
        RETURN i
    """,

    # Create CITES relationship
    "create_cites": """
        MATCH (c:LegalCase {case_id: $case_id})
        MATCH (ci:Citation {citation_id: $citation_id})
        MERGE (c)-[:CITES]->(ci)
    """,

    # Create USES_SECTION relationship
    "create_uses_section": """
        MATCH (c:LegalCase {case_id: $case_id})
        MATCH (i:IPCSection {section_id: $section_id})
        MERGE (c)-[:USES_SECTION]->(i)
    """,

    # Create SIMILAR_TO relationship
    "create_similar_to": """
        MATCH (c1:LegalCase {case_id: $case_id_1})
        MATCH (c2:LegalCase {case_id: $case_id_2})
        MERGE (c1)-[r:SIMILAR_TO]->(c2)
        SET r.similarity_score = $score
    """,

    # Create HAS_STRATEGY relationship
    "create_has_strategy": """
        MERGE (s:Strategy {strategy_id: $strategy_id})
        SET s.text = $text, s.case_type = $case_type
        WITH s
        MATCH (c:LegalCase {case_id: $case_id})
        MERGE (c)-[:HAS_STRATEGY]->(s)
    """,
}


# Global singleton
neo4j_manager = Neo4jManager()
