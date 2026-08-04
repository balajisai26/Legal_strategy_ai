"""
graph_analysis.py — NetworkX Citation Graph Analysis
=====================================================
MODULE: Graph Intelligence — Analysis & Metrics

CONCEPT:
  While Neo4j stores the live knowledge graph,
  NetworkX enables in-memory analytical operations:
  - PageRank for citation authority scoring
  - Shortest path between cases (citation distance)
  - Community detection (case clusters)
  - Centrality measures for precedent importance

  Results feed back into:
  - The hybrid ranking formula (citation_authority weight)
  - The Streamlit graph visualization
  - Citation recommendation engine

ALGORITHMS USED:
  - PageRank: Identifies most-cited/authoritative precedents
  - Betweenness Centrality: Cases that "bridge" different legal areas
  - Connected Components: Identify citation clusters by case type
  - Shortest Path: Find citation chain between two cases
"""

import json
from typing import Dict, List, Tuple, Optional, Set
from loguru import logger
from backend.core.config import settings

try:
    import networkx as nx
    NX_AVAILABLE = True
except ImportError:
    logger.warning("networkx not installed. Graph analysis disabled.")
    NX_AVAILABLE = False


class CitationGraphAnalyzer:
    """
    Builds and analyzes an in-memory NetworkX citation graph
    from the legal dataset.

    Graph Structure:
      Nodes: case_id strings
      Edges: directed citation relationships (A cites B → A → B)
      Node attributes: case_type, year, outcome, evidence_strength

    Provides analytical metrics used in the ranking pipeline.
    """

    def __init__(self, dataset_path: Optional[str] = None):
        self.dataset_path = dataset_path or settings.dataset_path
        self.G: Optional[object] = None  # nx.DiGraph
        self._dataset: List[Dict] = []
        self._built = False

    def build(self) -> bool:
        """
        Build the NetworkX directed citation graph from the dataset.

        Returns True if successful.
        """
        if not NX_AVAILABLE:
            logger.error("networkx not available. Install: pip install networkx")
            return False

        try:
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                self._dataset = json.load(f)
        except FileNotFoundError:
            logger.error(f"Dataset not found: {self.dataset_path}")
            return False

        self.G = nx.DiGraph()

        # Add nodes with attributes
        for record in self._dataset:
            case_id = record["case_id"]
            self.G.add_node(
                case_id,
                case_name=record.get("case_name", ""),
                case_type=record.get("case_type", ""),
                year=record.get("year", 0),
                outcome=record.get("outcome", ""),
                court=record.get("court", ""),
                evidence_strength=record.get("evidence_strength", ""),
            )

        # Add directed edges (case_id → cited_case_id for internal refs)
        import re
        for record in self._dataset:
            source = record["case_id"]
            for citation in record.get("citations", []):
                # Only internal cross-references
                if re.match(r"^IND\d+$", citation.strip().upper()):
                    target = citation.strip().upper()
                    if self.G.has_node(target):
                        self.G.add_edge(source, target)

        self._built = True
        logger.info(
            f"Citation graph built: {self.G.number_of_nodes()} nodes, "
            f"{self.G.number_of_edges()} edges."
        )
        return True

    def _ensure_built(self):
        if not self._built:
            self.build()

    # ─── PageRank ─────────────────────────────────────────────

    def compute_pagerank(
        self,
        alpha: float = 0.85,
        max_iter: int = 100,
    ) -> Dict[str, float]:
        """
        Compute PageRank for each case node.
        Higher rank = more frequently cited = higher authority.

        Used as citation_authority in hybrid scoring.

        Args:
            alpha: Damping factor (standard 0.85)
            max_iter: Maximum iterations for convergence

        Returns:
            Dict {case_id → pagerank_score}
        """
        self._ensure_built()
        if not self.G or self.G.number_of_nodes() == 0:
            return {}

        try:
            pr = nx.pagerank(self.G, alpha=alpha, max_iter=max_iter)
            # Normalize to [0, 1]
            max_val = max(pr.values()) if pr else 1
            normalized = {k: v / max_val for k, v in pr.items()}
            logger.info(
                f"PageRank computed. Top node: "
                f"{max(normalized, key=normalized.get)} "
                f"({max(normalized.values()):.4f})"
            )
            return normalized
        except Exception as e:
            logger.error(f"PageRank computation failed: {e}")
            return {}

    # ─── Centrality ───────────────────────────────────────────

    def compute_betweenness_centrality(self) -> Dict[str, float]:
        """
        Compute betweenness centrality.
        Cases with high betweenness are "bridge" precedents
        connecting different areas of law.
        """
        self._ensure_built()
        if not self.G:
            return {}
        try:
            centrality = nx.betweenness_centrality(self.G, normalized=True)
            return centrality
        except Exception as e:
            logger.error(f"Betweenness centrality failed: {e}")
            return {}

    def compute_in_degree_centrality(self) -> Dict[str, float]:
        """
        In-degree centrality = fraction of cases that cite this case.
        Simple and fast metric for citation authority.
        """
        self._ensure_built()
        if not self.G:
            return {}
        return nx.in_degree_centrality(self.G)

    # ─── Path Analysis ────────────────────────────────────────

    def shortest_citation_path(
        self,
        source_id: str,
        target_id: str,
    ) -> Optional[List[str]]:
        """
        Find shortest citation chain between two cases.

        Returns list of case IDs in the path, or None if unreachable.

        Example:
            IND001 → IND003 → IND007  (IND001 cites IND003 which cites IND007)
        """
        self._ensure_built()
        if not self.G:
            return None
        try:
            path = nx.shortest_path(self.G, source=source_id, target=target_id)
            return path
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def citation_distance(self, source_id: str, target_id: str) -> Optional[int]:
        """
        Get the number of citation hops between two cases.
        Returns None if no path exists.
        """
        path = self.shortest_citation_path(source_id, target_id)
        return len(path) - 1 if path else None

    # ─── Community / Cluster Analysis ─────────────────────────

    def get_strongly_connected_components(self) -> List[Set[str]]:
        """
        Find strongly connected components (mutual citation clusters).
        These represent tightly-coupled precedent groups.
        """
        self._ensure_built()
        if not self.G:
            return []
        components = list(nx.strongly_connected_components(self.G))
        # Sort by size descending
        return sorted(components, key=len, reverse=True)

    def get_weakly_connected_components(self) -> List[Set[str]]:
        """
        Find weakly connected components (cases reachable ignoring direction).
        Useful for identifying isolated cases.
        """
        self._ensure_built()
        if not self.G:
            return []
        return list(nx.weakly_connected_components(self.G))

    # ─── Neighborhood ────────────────────────────────────────

    def get_citation_neighborhood(
        self,
        case_id: str,
        radius: int = 2,
    ) -> Set[str]:
        """
        Get all cases within `radius` citation hops from case_id.

        Args:
            case_id: Starting case
            radius: Maximum hops (1 = direct citations, 2 = citations of citations)

        Returns:
            Set of reachable case IDs
        """
        self._ensure_built()
        if not self.G or case_id not in self.G:
            return set()

        neighborhood = set()
        current_layer = {case_id}

        for _ in range(radius):
            next_layer = set()
            for node in current_layer:
                successors = set(self.G.successors(node))   # cases this node cites
                predecessors = set(self.G.predecessors(node))  # cases that cite this node
                next_layer.update(successors | predecessors)
            next_layer -= neighborhood | {case_id}
            neighborhood.update(next_layer)
            current_layer = next_layer

        return neighborhood

    # ─── Summary Stats ────────────────────────────────────────

    def graph_summary(self) -> Dict:
        """Return summary statistics of the citation graph."""
        self._ensure_built()
        if not self.G:
            return {}

        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": self.G.number_of_edges(),
            "density": round(nx.density(self.G), 4),
            "is_dag": nx.is_directed_acyclic_graph(self.G),
            "avg_in_degree": round(
                sum(d for _, d in self.G.in_degree()) / max(self.G.number_of_nodes(), 1), 2
            ),
            "avg_out_degree": round(
                sum(d for _, d in self.G.out_degree()) / max(self.G.number_of_nodes(), 1), 2
            ),
            "num_scc": len(list(nx.strongly_connected_components(self.G))),
        }

    def get_top_authorities(self, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Return top-N cases by PageRank score.
        These are the most authoritative precedents in the dataset.
        """
        pr = self.compute_pagerank()
        sorted_pr = sorted(pr.items(), key=lambda x: x[1], reverse=True)
        return sorted_pr[:top_n]

    def to_vis_format(self) -> Dict:
        """
        Convert NetworkX graph to a format compatible with
        pyvis / streamlit-agraph for visualization.

        Returns:
            {nodes: [{id, label, color, size}], edges: [{source, target}]}
        """
        self._ensure_built()
        if not self.G:
            return {"nodes": [], "edges": []}

        type_color_map = {
            "theft": "#4A90D9",
            "murder": "#E87070",
            "cheating_fraud": "#E8A838",
            "domestic_violence": "#C47BC4",
            "narcotics": "#7BC47F",
            "robbery": "#F0A050",
            "commercial_dispute": "#50B0C0",
            "family_matrimonial": "#D0709A",
            "cyber_crime": "#70A8D0",
            "other": "#aaaaaa",
        }

        pr = self.compute_pagerank()
        in_deg = dict(self.G.in_degree())

        nodes = []
        for node_id, attrs in self.G.nodes(data=True):
            case_type = attrs.get("case_type", "other")
            nodes.append({
                "id": node_id,
                "label": f"{node_id}\n{attrs.get('year', '')}",
                "color": type_color_map.get(case_type, "#aaa"),
                "size": 10 + 20 * pr.get(node_id, 0),
                "title": (
                    f"{attrs.get('case_name', '')}\n"
                    f"Type: {case_type} | Outcome: {attrs.get('outcome', '')}\n"
                    f"Authority: {pr.get(node_id, 0):.3f}"
                ),
            })

        edges = []
        for source, target in self.G.edges():
            edges.append({
                "source": source,
                "target": target,
                "label": "CITES",
            })

        return {"nodes": nodes, "edges": edges}


# ─────────────────────────────────────────────
# Citation Recommendation Engine
# ─────────────────────────────────────────────

class CitationRecommendationEngine:
    """
    Recommends relevant citations for a given case based on:
    1. Cases in the citation neighborhood (graph proximity)
    2. PageRank authority of cited cases
    3. Case type matching

    Used to suggest authoritative precedents the advocate
    may not have listed.
    """

    def __init__(self, analyzer: Optional[CitationGraphAnalyzer] = None):
        self.analyzer = analyzer or CitationGraphAnalyzer()
        if not self.analyzer._built:
            self.analyzer.build()

    def recommend_citations(
        self,
        case_id: str,
        case_type: str,
        top_n: int = 5,
    ) -> List[Dict]:
        """
        Recommend top-N citations for a case.

        Returns:
            List of {case_id, case_name, authority_score, reason}
        """
        # Get neighborhood
        neighborhood = self.analyzer.get_citation_neighborhood(case_id, radius=2)

        # Get PageRank scores
        pr = self.analyzer.compute_pagerank()

        # Load dataset for metadata
        try:
            with open(settings.dataset_path, "r") as f:
                dataset = {r["case_id"]: r for r in json.load(f)}
        except Exception:
            dataset = {}

        recommendations = []
        for neighbor_id in neighborhood:
            if neighbor_id == case_id:
                continue
            neighbor_data = dataset.get(neighbor_id, {})
            score = pr.get(neighbor_id, 0.0)

            reason = "Citation graph neighbor"
            if neighbor_data.get("case_type") == case_type:
                score += 0.1
                reason = f"Same case type ({case_type}) + citation proximity"

            recommendations.append({
                "case_id": neighbor_id,
                "case_name": neighbor_data.get("case_name", neighbor_id),
                "court": neighbor_data.get("court", ""),
                "year": neighbor_data.get("year", 0),
                "outcome": neighbor_data.get("outcome", ""),
                "authority_score": round(score, 4),
                "reason": reason,
            })

        # Sort by authority score
        recommendations.sort(key=lambda x: x["authority_score"], reverse=True)
        return recommendations[:top_n]


# Singletons
citation_graph_analyzer = CitationGraphAnalyzer()
citation_recommendation_engine = CitationRecommendationEngine(citation_graph_analyzer)
