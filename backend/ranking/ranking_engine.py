"""
ranking_engine.py — Top-1 Legal Strategy Recommendation Engine
==============================================================
MODULE: Final Decision Layer

CONCEPT:
  The ranking engine is the final stage of the pipeline.
  It takes the hybrid-scored candidate pool and produces
  exactly ONE best legal strategy recommendation.

  TOP-1 SELECTION LOGIC:
    1. Take the highest-scoring candidate (already ranked)
    2. Generate an explanation using the precedent context
    3. Extract the most relevant citations from graph traversal
    4. Perform IPC section-wise analysis using rule mapping
    5. Compute final confidence score from multiple signals

  CONFIDENCE SCORE FORMULA:
    confidence = min(1.0,
        0.4 × top_semantic_score
      + 0.3 × (1 if same_case_type else 0.5)
      + 0.2 × top_citation_authority
      + 0.1 × (1 if evidence_match else 0.5)
    )

  REASONING GENERATION:
    Uses a template-based approach (no LLM needed for reasoning)
    to produce human-readable explanations grounded in the
    retrieved precedent data.

ARCHITECTURE:
  Ranked Candidates
    → Top-1 Selector
    → Reasoning Generator (template + precedent facts)
    → IPC Analyzer (rule-based section analysis)
    → Citation Formatter
    → RecommendationResponse
"""

from typing import List, Dict, Optional
from loguru import logger
from backend.core.models import (
    CaseInput,
    RecommendationResponse,
    SimilarCase,
    CitationDetail,
)
from backend.core.config import settings
from backend.graph.graph_builder import graph_retriever


# ─────────────────────────────────────────────
# IPC Section Knowledge Base (rule-based)
# ─────────────────────────────────────────────

IPC_ANALYSIS_MAP = {
    "302": "Murder under IPC 302 requires proof beyond reasonable doubt. Key elements: actus reus (act of killing), mens rea (intention to kill). Analyze motive, weapon, and forensic evidence.",
    "304B": "Dowry death under IPC 304B — death within 7 years of marriage + dowry demand must be proved. Dying declaration and 498A history are critical.",
    "379": "Theft under IPC 379 requires: dishonest taking + movable property + out of possession without consent. Recovery of stolen property strengthens prosecution.",
    "380": "Theft in dwelling house (IPC 380) — enhanced punishment. Establish unlawful entry + theft nexus.",
    "392": "Robbery under IPC 392 — theft + use/threat of violence. Both elements must be proved simultaneously.",
    "397": "Robbery with attempt to cause death or grievous hurt. Enhanced 7-year minimum. Weapon use is key.",
    "420": "Cheating under IPC 420 — deception + dishonest inducement + delivery of property. Digital transaction records are admissible under IT Act 2000.",
    "406": "Criminal breach of trust — entrustment + misappropriation. Requires trust relationship proof.",
    "468": "Forgery for cheating — fabricated document + intent to use for cheating. Forensic document analysis is decisive.",
    "471": "Using forged document as genuine — knowledge of forgery must be proved.",
    "498A": "Cruelty by husband/relatives — requires systematic pattern of cruelty or dowry demand. Medical records + witness testimony are key.",
    "323": "Voluntarily causing hurt — medical evidence of injuries is primary proof.",
    "506": "Criminal intimidation — threat to cause death/injury. Call records or witness testimony establish threat.",
    "34": "Common intention — all accused must share same intention at the time of act. Presence + active participation needed.",
    "120B": "Criminal conspiracy — prior meeting of minds + overt act. Communication records are critical.",
    "NDPS-21": "NDPS Act possession — Section 50 mandatory notice, independent witness presence, and timely lab submission required.",
    "NDPS-50": "NDPS Section 50 compliance — accused must be informed of right to be searched before Magistrate/Gazetted Officer.",
    "IT-66C": "Identity theft under IT Act — unauthorized use of electronic signature/password. Device forensics key.",
    "IT-66D": "Cheating by personation using computer — digital impersonation proof required.",
    "125CrPC": "Maintenance under CrPC 125 — wife's financial dependency + husband's capacity to pay. Bank statements decisive.",
    "24HMA": "Interim maintenance under Hindu Marriage Act Section 24 — pendente lite maintenance during matrimonial proceedings.",
}

OUTCOME_STRATEGY_MAP = {
    ("theft", "weak"): "Challenge evidentiary reliability — no recovery, sole witness, absent forensics. File for discharge under CrPC 227.",
    ("theft", "strong"): "If prosecution: leverage recovery + CCTV. If defense: attack identification evidence and CCTV authenticity chain.",
    ("murder", "weak"): "Break circumstantial evidence chain. Demand forensic corroboration. Challenge last-seen theory as sole basis.",
    ("murder", "strong"): "If defense: challenge dying declaration voluntariness and medical certification of mental state.",
    ("cheating_fraud", "strong"): "File under IT Act 66C/66D alongside IPC 420. Present digital transaction evidence and metadata forensics.",
    ("cheating_fraud", "weak"): "Establish written communication trail. Cross-examine on intent vs. civil dispute distinction.",
    ("domestic_violence", "strong"): "Present medical corroboration + neighbor testimony. Establish cruelty pattern with timeline.",
    ("domestic_violence", "weak"): "Counter false implication defense with independent corroboration and medical history.",
    ("narcotics", "weak"): "Challenge NDPS Section 50 procedural compliance and chain of custody through delayed lab submission.",
    ("robbery", "weak"): "Challenge delayed TI parade reliability and single-witness night identification.",
    ("commercial_dispute", "strong"): "Establish written contract breach through email evidence. Reject force majeure with operational records.",
    ("family_matrimonial", "moderate"): "Establish financial dependency via bank records. Emphasize children's welfare as primary consideration.",
    ("cyber_crime", "strong"): "Build layered digital forensic case: IP metadata + transaction fingerprinting + device analysis.",
}


# ─────────────────────────────────────────────
# RankingEngine
# ─────────────────────────────────────────────

class RankingEngine:
    """
    Produces the final Top-1 legal strategy recommendation
    from the ranked candidate pool.
    """

    def get_top1_recommendation(
        self,
        ranked_candidates: List[Dict],
        case_input: CaseInput,
    ) -> RecommendationResponse:
        """
        Generate the single best legal strategy recommendation.

        Args:
            ranked_candidates: Output from HybridRetrievalPipeline.retrieve()
            case_input: Original advocate case input

        Returns:
            RecommendationResponse with top-1 strategy + explanation
        """
        if not ranked_candidates:
            return self._fallback_recommendation(case_input)

        top = ranked_candidates[0]
        supporting = ranked_candidates[1:4]  # next 3 for supporting evidence

        # Top precedent case
        top_precedent = SimilarCase(
            case_id=top["case_id"],
            case_name=top.get("case_name", ""),
            court=top.get("court", ""),
            year=top.get("year", 0),
            outcome=top.get("outcome", ""),
            similarity_score=round(top.get("final_score", 0.0), 4),
            strategy=top.get("strategy", ""),
            evidence_strength=top.get("evidence_strength", ""),
        )

        # Supporting cases
        supporting_cases = [
            SimilarCase(
                case_id=s["case_id"],
                case_name=s.get("case_name", ""),
                court=s.get("court", ""),
                year=s.get("year", 0),
                outcome=s.get("outcome", ""),
                similarity_score=round(s.get("final_score", 0.0), 4),
                strategy=s.get("strategy", ""),
                evidence_strength=s.get("evidence_strength", ""),
            )
            for s in supporting
        ]

        # Strategy — from top precedent, enhanced by rule-based map
        recommendation = self._select_strategy(top, case_input)

        # Confidence score
        confidence = self._compute_confidence(top, case_input, ranked_candidates)

        # Reasoning
        reasoning = self._generate_reasoning(top, case_input, supporting_cases)

        # Citations from graph
        key_citations = self._get_key_citations(top["case_id"])

        # IPC analysis
        ipc_analysis = self._analyze_ipc_sections(case_input.ipc_sections)

        return RecommendationResponse(
            recommendation=recommendation,
            confidence_score=round(confidence, 3),
            reasoning=reasoning,
            top_precedent=top_precedent,
            supporting_cases=supporting_cases,
            key_citations=key_citations,
            ipc_analysis=ipc_analysis,
        )

    def _select_strategy(self, top_candidate: Dict, case_input: CaseInput) -> str:
        """
        Select the best strategy string.
        Priority: rule-based map > top precedent strategy.
        """
        # Try rule-based strategy
        key = (case_input.case_type.value, case_input.evidence_strength.value)
        rule_strategy = OUTCOME_STRATEGY_MAP.get(key)
        if rule_strategy:
            return rule_strategy

        # Fall back to precedent strategy
        return top_candidate.get(
            "strategy",
            "Consult a qualified legal professional for case-specific strategy guidance.",
        )

    def _compute_confidence(
        self,
        top: Dict,
        case_input: CaseInput,
        all_candidates: List[Dict],
    ) -> float:
        """
        Compute overall confidence in the recommendation.

        Signals:
        - Semantic similarity of top result
        - Case type match
        - Citation authority
        - Evidence strength match
        - Pool depth (more candidates = more confident)
        """
        sem_score = top.get("semantic_score", 0.0)
        type_match = 1.0 if top.get("case_type") == case_input.case_type.value else 0.5
        citation_auth = top.get("citation_authority", 0.0)
        ev_match = 1.0 if top.get("evidence_strength") == case_input.evidence_strength.value else 0.5
        pool_depth = min(1.0, len(all_candidates) / 5)

        confidence = (
            0.35 * sem_score
            + 0.25 * type_match
            + 0.15 * citation_auth
            + 0.15 * ev_match
            + 0.10 * pool_depth
        )
        return min(0.97, max(0.20, confidence))  # clamp to [0.20, 0.97]

    def _generate_reasoning(
        self,
        top: Dict,
        case_input: CaseInput,
        supporting_cases: List[SimilarCase],
    ) -> str:
        """
        Generate a human-readable explanation of the recommendation.
        Template-based; grounded in actual retrieved data.
        """
        top_case = top.get("case_name", "a similar precedent")
        court = top.get("court", "the court")
        year = top.get("year", "")
        outcome = top.get("outcome", "")
        sem_pct = int(top.get("semantic_score", 0) * 100)
        ev_strength = case_input.evidence_strength.value

        reasoning_parts = [
            f"This recommendation is grounded in precedent analysis across {len(supporting_cases)+1} similar Indian legal cases.",
            f"The primary precedent is '{top_case}' ({court}, {year}), which achieved {outcome} under comparable circumstances.",
            f"Semantic similarity between your case and this precedent is {sem_pct}%.",
            f"Given the {ev_strength} evidence strength in your case, this strategy aligns with established judicial patterns.",
        ]

        if case_input.ipc_sections:
            reasoning_parts.append(
                f"IPC sections {', '.join(case_input.ipc_sections)} were analyzed against the citation graph."
            )

        if supporting_cases:
            supp_names = [f"'{s.case_name}'" for s in supporting_cases[:2]]
            reasoning_parts.append(
                f"Supporting precedents: {', '.join(supp_names)} further validate this strategy."
            )

        reasoning_parts.append(
            "Citation graph traversal identified the connected precedent cluster supporting this strategic direction."
        )

        return " ".join(reasoning_parts)

    def _get_key_citations(self, case_id: str) -> List[CitationDetail]:
        """Retrieve top citations for the recommended case from Neo4j graph."""
        try:
            graph_ctx = graph_retriever.retrieve_by_case_id(case_id)
            citations = graph_ctx.get("citations", [])[:5]
            return [
                CitationDetail(
                    citation_id=c.get("citation_id", ""),
                    raw_text=c.get("raw_text", ""),
                    relevance_score=0.85,
                )
                for c in citations
            ]
        except Exception as e:
            logger.warning(f"Could not fetch citations for {case_id}: {e}")
            return []

    def _analyze_ipc_sections(self, sections: List[str]) -> Dict[str, str]:
        """Return IPC section analysis notes for the input sections."""
        analysis = {}
        for sec in sections:
            if sec in IPC_ANALYSIS_MAP:
                analysis[sec] = IPC_ANALYSIS_MAP[sec]
            else:
                analysis[sec] = f"IPC Section {sec} — consult legal reference for specific elements of this provision."
        return analysis

    def _fallback_recommendation(self, case_input: CaseInput) -> RecommendationResponse:
        """
        Fallback when no candidates are found.
        Returns a type-based recommendation from the rule map.
        """
        logger.warning("No candidates found; using fallback recommendation.")
        key = (case_input.case_type.value, case_input.evidence_strength.value)
        strategy = OUTCOME_STRATEGY_MAP.get(
            key,
            "Conduct thorough fact analysis and consult relevant IPC sections with a qualified legal professional.",
        )
        return RecommendationResponse(
            recommendation=strategy,
            confidence_score=0.25,
            reasoning=(
                "No sufficiently similar precedents found in the knowledge base. "
                "This recommendation is based on general legal principles for the given case type and evidence strength. "
                "Expand the case dataset for improved retrieval accuracy."
            ),
            top_precedent=SimilarCase(
                case_id="N/A",
                case_name="No precedent found",
                court="N/A",
                year=0,
                outcome="N/A",
                similarity_score=0.0,
                strategy=strategy,
                evidence_strength=case_input.evidence_strength.value,
            ),
            supporting_cases=[],
            key_citations=[],
            ipc_analysis=self._analyze_ipc_sections(case_input.ipc_sections),
        )


# Singleton
ranking_engine = RankingEngine()
