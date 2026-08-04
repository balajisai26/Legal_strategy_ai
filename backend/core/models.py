"""
models.py — Pydantic Data Models
==================================
All request/response schemas for FastAPI endpoints.
Also contains internal data models shared across modules.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────

class CaseType(str, Enum):
    theft = "theft"
    murder = "murder"
    cheating_fraud = "cheating_fraud"
    domestic_violence = "domestic_violence"
    narcotics = "narcotics"
    robbery = "robbery"
    commercial_dispute = "commercial_dispute"
    family_matrimonial = "family_matrimonial"
    cyber_crime = "cyber_crime"
    other = "other"


class EvidenceStrength(str, Enum):
    strong = "strong"
    moderate = "moderate"
    weak = "weak"


class Outcome(str, Enum):
    conviction = "Conviction"
    acquittal = "Acquittal"
    pending = "Pending"
    other = "Other"


# ─────────────────────────────────────────────
# Request Models
# ─────────────────────────────────────────────

class CaseInput(BaseModel):
    """
    Input schema for a legal case submitted by the advocate.
    All fields used in embedding, graph traversal, and ranking.
    """
    case_description: str = Field(
        ...,
        min_length=20,
        description="Detailed facts and circumstances of the case",
        example="My client is accused of theft under IPC 379. The only evidence is one witness. No stolen property was recovered.",
    )
    case_type: CaseType = Field(
        CaseType.other,
        description="Type/category of the case",
    )
    ipc_sections: List[str] = Field(
        default_factory=list,
        description="Relevant IPC sections",
        example=["379", "411"],
    )
    evidence_strength: EvidenceStrength = Field(
        EvidenceStrength.moderate,
        description="Advocate's assessment of evidence strength",
    )
    court: Optional[str] = Field(None, description="Court name if known")
    additional_context: Optional[str] = Field(
        None, description="Any additional context or notes"
    )
    similarity_threshold: Optional[float] = Field(
        None, description="Optional custom similarity threshold override"
    )


class VerdictPredictionRequest(BaseModel):
    """Request schema for predicting the verdict of a case."""
    case_description: str = Field(
        ...,
        min_length=20,
        description="Detailed facts and circumstances of the case",
        example="Accused was charged under Section 379. Stolen jewelry was recovered from his residence, witnessed by two neighbors.",
    )
    case_type: CaseType = Field(
        CaseType.other,
        description="Type/category of the case",
    )
    court: Optional[str] = Field("Supreme Court of India", description="Court name")
    year: Optional[int] = Field(2024, description="Decision year")


class VerdictPredictionResponse(BaseModel):
    """Response schema for case verdict victory probability prediction."""
    probability_win: float = Field(..., description="Probability of winning / acquittal (0.0 to 1.0)")
    outcome_prediction: str = Field(..., description="Binary verdict prediction (e.g. Acquittal/Win or Conviction/Loss)")
    confidence_class: str = Field(..., description="High Victory Probability, Moderate / Arguable Case, or High Conviction Risk")


class CitationSearchRequest(BaseModel):
    """Request to search citations by text or case_id."""
    query: str = Field(..., min_length=3, description="Citation text or case ID")
    limit: int = Field(10, ge=1, le=50)


class GraphTraversalRequest(BaseModel):
    """Request to traverse citation graph from a case."""
    case_id: str = Field(..., description="Starting case node ID")
    depth: int = Field(2, ge=1, le=3, description="Graph traversal depth")


# ─────────────────────────────────────────────
# Response Models
# ─────────────────────────────────────────────

class CitationDetail(BaseModel):
    """A single citation reference."""
    citation_id: str
    raw_text: str
    relevance_score: Optional[float] = None


class SimilarCase(BaseModel):
    """A similar precedent case returned by retrieval."""
    case_id: str
    case_name: str
    court: str
    year: int
    outcome: str
    similarity_score: float
    strategy: str
    evidence_strength: str


class RecommendationResponse(BaseModel):
    """
    Top-1 legal strategy recommendation — the primary system output.
    
    This is the final ranked output after:
    1. Semantic similarity retrieval
    2. Citation graph traversal  
    3. Hybrid scoring and ranking
    """
    recommendation: str = Field(
        ..., description="The single strongest legal strategy recommendation"
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Overall confidence in recommendation"
    )
    reasoning: str = Field(
        ..., description="Explanation of why this strategy is recommended"
    )
    top_precedent: SimilarCase = Field(
        ..., description="Most relevant precedent case driving this recommendation"
    )
    supporting_cases: List[SimilarCase] = Field(
        default_factory=list,
        description="Additional supporting precedents (top 3)",
    )
    key_citations: List[CitationDetail] = Field(
        default_factory=list,
        description="Most relevant citations from graph traversal",
    )
    ipc_analysis: Dict[str, str] = Field(
        default_factory=dict,
        description="IPC section-wise analysis notes",
    )
    disclaimer: str = Field(
        default=(
            "⚠️ This recommendation is for educational and legal research purposes only. "
            "It does not constitute legal advice. Consult a qualified advocate for professional guidance."
        )
    )


class CitationGraphNode(BaseModel):
    """Node in the citation graph visualization."""
    id: str
    label: str
    node_type: str  # LegalCase | Citation | IPCSection | Strategy
    properties: Dict[str, Any] = {}


class CitationGraphEdge(BaseModel):
    """Edge in the citation graph visualization."""
    source: str
    target: str
    relationship: str
    weight: Optional[float] = None


class CitationGraphResponse(BaseModel):
    """Full graph structure for Streamlit/pyvis visualization."""
    nodes: List[CitationGraphNode]
    edges: List[CitationGraphEdge]
    center_case_id: str


class HealthResponse(BaseModel):
    """System health check response."""
    status: str
    neo4j: str
    vector_store: str
    embedding_model: str
    dataset_loaded: bool


# ─────────────────────────────────────────────
# Internal Data Models (not for API serialization)
# ─────────────────────────────────────────────

class LegalCaseRecord(BaseModel):
    """Internal representation of a legal case from the dataset."""
    case_id: str
    case_name: str
    facts: str
    judgment: str
    strategy: str
    court: str
    year: int
    ipc_sections: List[str] = []
    citations: List[str] = []
    judge: str = ""
    outcome: str = ""
    evidence_strength: str = "moderate"
    case_type: str = "other"
    keywords: List[str] = []

    def to_embedding_text(self) -> str:
        """Concatenate key fields for embedding generation."""
        return (
            f"Case: {self.case_name}. "
            f"Facts: {self.facts} "
            f"IPC: {', '.join(self.ipc_sections)}. "
            f"Outcome: {self.outcome}. "
            f"Strategy: {self.strategy}"
        )
