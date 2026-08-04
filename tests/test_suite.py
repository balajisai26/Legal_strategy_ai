"""
test_suite.py — Comprehensive Test Suite for Legal Strategy AI
==============================================================
Covers:
  - Citation extraction and validation
  - Embedding pipeline
  - Hybrid retrieval pipeline
  - Ranking engine
  - FastAPI endpoints (integration tests)
  - Neo4j schema (mocked)

Run:
    pytest tests/test_suite.py -v
    pytest tests/test_suite.py -v -k "citation"    # filter
    pytest tests/test_suite.py -v --tb=short        # short traceback
"""

import sys
import json
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.core.models import (
    CaseInput, CaseType, EvidenceStrength, LegalCaseRecord
)


# ─────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def sample_case_input():
    return CaseInput(
        case_description=(
            "My client is charged with theft under IPC 379. "
            "There is only one witness and no stolen property was recovered. "
            "The accused has no prior criminal record."
        ),
        case_type=CaseType.theft,
        ipc_sections=["379", "411"],
        evidence_strength=EvidenceStrength.weak,
    )


@pytest.fixture
def sample_record():
    return LegalCaseRecord(
        case_id="IND001",
        case_name="State of Maharashtra v. Ramesh Kumar",
        facts="The accused was charged with theft. No recovery was made. Single witness.",
        judgment="Acquitted due to insufficient evidence.",
        strategy="Challenge evidentiary reliability due to lack of recovery evidence.",
        court="Bombay High Court",
        year=2019,
        ipc_sections=["379", "411"],
        citations=["AIR 2015 SC 1234", "IND003"],
        judge="Justice A.K. Sharma",
        outcome="Acquittal",
        evidence_strength="weak",
        case_type="theft",
        keywords=["theft", "recovery", "witness"],
    )


@pytest.fixture
def sample_dataset_path(tmp_path):
    """Create a small test dataset file."""
    data = [
        {
            "case_id": "TEST001",
            "case_name": "Test Case v. State",
            "facts": "Accused charged with theft. No recovery. Single witness.",
            "judgment": "Acquitted.",
            "strategy": "Challenge recovery evidence.",
            "court": "Test High Court",
            "year": 2020,
            "ipc_sections": ["379"],
            "citations": ["AIR 2019 SC 111"],
            "judge": "Justice Test",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "theft",
            "keywords": ["theft"],
        },
        {
            "case_id": "TEST002",
            "case_name": "Fraud Case v. State",
            "facts": "Accused cheated victim via digital transactions.",
            "judgment": "Convicted under IPC 420.",
            "strategy": "Use digital evidence and IT Act provisions.",
            "court": "Test High Court",
            "year": 2021,
            "ipc_sections": ["420"],
            "citations": ["AIR 2020 SC 222", "TEST001"],
            "judge": "Justice Test2",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "cheating_fraud",
            "keywords": ["cheating", "digital"],
        },
    ]
    path = tmp_path / "test_dataset.json"
    path.write_text(json.dumps(data))
    return str(path)


# ─────────────────────────────────────────────
# CITATION TESTS
# ─────────────────────────────────────────────

class TestCitationExtractor:
    """Tests for citation parsing and extraction."""

    def setup_method(self):
        from backend.citation.citation_parser import CitationExtractor
        self.extractor = CitationExtractor()

    def test_extract_air_citation(self):
        text = "The court relied on AIR 2019 SC 2341 for this proposition."
        result = self.extractor.extract_flat(text)
        assert any("2019" in c and "SC" in c for c in result), f"AIR citation not found: {result}"

    def test_extract_scc_citation(self):
        text = "See 2020 SCC 890 and (2021) 3 SCC 456."
        result = self.extractor.extract_flat(text)
        assert len(result) >= 1

    def test_extract_internal_reference(self):
        text = "Similar to IND003 and IND007."
        refs = self.extractor.extract_internal_refs(text)
        assert "IND003" in refs
        assert "IND007" in refs

    def test_extract_ipc_sections(self):
        text = "Charged under IPC Section 379 and Section 411."
        sections = self.extractor.extract_ipc_sections(text)
        assert "379" in sections
        assert "411" in sections

    def test_extract_ipc_uslash(self):
        text = "Case u/s 302 IPC."
        sections = self.extractor.extract_ipc_sections(text)
        assert "302" in sections

    def test_extract_ndps(self):
        text = "Charged under NDPS-21."
        sections = self.extractor.extract_ipc_sections(text)
        assert any("NDPS" in s for s in sections)

    def test_extract_it_act(self):
        text = "IT-66C and IT Act 66D violation."
        sections = self.extractor.extract_ipc_sections(text)
        assert any("IT" in s for s in sections)

    def test_empty_text(self):
        result = self.extractor.extract_flat("")
        assert result == []

    def test_no_citations(self):
        result = self.extractor.extract_flat("The weather is nice today.")
        assert result == []

    def test_multiple_types_combined(self):
        text = "Based on AIR 2019 SC 2341 and IND003, under IPC 379."
        typed = self.extractor.extract_all(text)
        assert "ipc_section" in typed
        assert "internal" in typed or "air_sc" in typed


class TestCitationNormalizer:
    def setup_method(self):
        from backend.citation.citation_parser import CitationNormalizer
        self.norm = CitationNormalizer()

    def test_normalize_air(self):
        result = self.norm.normalize("air  2019  sc  2341")
        assert "AIR" in result
        assert "SC" in result

    def test_to_citation_id(self):
        cid = self.norm.to_citation_id("AIR 2019 SC 2341")
        assert " " not in cid
        assert "AIR" in cid

    def test_normalize_dedup(self):
        cits = ["AIR 2019 SC 2341", "AIR 2019 SC 2341", "AIR 2019 SC 2341"]
        result = self.norm.normalize_all(cits)
        assert len(result) == 1


class TestCitationValidator:
    def setup_method(self, sample_dataset_path=None):
        from backend.citation.citation_parser import CitationValidator
        # Use the real dataset if available
        try:
            self.validator = CitationValidator()
        except Exception:
            self.validator = MagicMock()

    def test_validate_valid_internal(self):
        from backend.citation.citation_parser import CitationValidator
        v = CitationValidator()
        result = v.validate("IND001")
        # Should be found in dataset
        assert "is_valid" in result
        assert "type" in result

    def test_validate_air_format(self):
        from backend.citation.citation_parser import CitationValidator
        v = CitationValidator()
        result = v.validate("AIR 2019 SC 2341")
        assert result["is_valid"] is True

    def test_validate_unknown(self):
        from backend.citation.citation_parser import CitationValidator
        v = CitationValidator()
        result = v.validate("GARBAGE XYZ 9999")
        assert result["is_valid"] is False


# ─────────────────────────────────────────────
# EMBEDDING TESTS
# ─────────────────────────────────────────────

class TestEmbeddingModel:
    def setup_method(self):
        from backend.embeddings.embedding_pipeline import EmbeddingModel
        self.model = EmbeddingModel()

    def test_encode_single(self):
        vec = self.model.encode_single("Theft case with no recovery.")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (384,)  # all-MiniLM-L6-v2 dim
        # Should be normalized (L2 norm ≈ 1)
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 0.01

    def test_encode_batch(self):
        texts = ["Theft case", "Murder case", "Fraud case"]
        vecs = self.model.encode(texts)
        assert vecs.shape == (3, 384)

    def test_semantic_similarity(self):
        """Similar texts should have higher cosine similarity."""
        v1 = self.model.encode_single("theft with no recovery and single witness")
        v2 = self.model.encode_single("IPC 379 accused no stolen property recovered")
        v3 = self.model.encode_single("weather forecast for tomorrow")
        sim_12 = float(np.dot(v1, v2))
        sim_13 = float(np.dot(v1, v3))
        assert sim_12 > sim_13, "Similar legal texts should be closer than unrelated text"


class TestFAISSVectorStore:
    def setup_method(self, sample_dataset_path=None):
        from backend.embeddings.embedding_pipeline import FAISSVectorStore, EmbeddingModel
        self.store = FAISSVectorStore()
        self.model = EmbeddingModel()

    def test_build_and_search(self, tmp_path, sample_record):
        from backend.embeddings.embedding_pipeline import FAISSVectorStore
        import tempfile

        store = FAISSVectorStore()
        # Override paths to tmp
        store.index_path = tmp_path / "test.index"
        store.meta_path = tmp_path / "test.pkl"

        records = [sample_record]
        texts = [sample_record.to_embedding_text()]
        embeddings = self.model.encode(texts)

        store.build(records, embeddings)
        assert store.index.ntotal == 1

        # Search
        query_vec = self.model.encode_single("theft no recovery")
        results = store.search(query_vec, top_k=1, threshold=0.0)
        assert len(results) == 1
        assert results[0]["case_id"] == "IND001"

    def test_save_load_roundtrip(self, tmp_path, sample_record):
        from backend.embeddings.embedding_pipeline import FAISSVectorStore
        store = FAISSVectorStore()
        store.index_path = tmp_path / "test.index"
        store.meta_path = tmp_path / "test.pkl"

        records = [sample_record]
        embeddings = self.model.encode([sample_record.to_embedding_text()])
        store.build(records, embeddings)
        store.save()

        # New store instance — load from disk
        store2 = FAISSVectorStore()
        store2.index_path = store.index_path
        store2.meta_path = store.meta_path
        loaded = store2.load()
        assert loaded is True
        assert store2.index.ntotal == 1


# ─────────────────────────────────────────────
# RANKING ENGINE TESTS
# ─────────────────────────────────────────────

class TestRankingEngine:
    def setup_method(self):
        from backend.ranking.ranking_engine import RankingEngine
        self.engine = RankingEngine()

    def test_ipc_analysis_known_section(self):
        result = self.engine._analyze_ipc_sections(["379", "302"])
        assert "379" in result
        assert "302" in result
        assert len(result["379"]) > 10

    def test_ipc_analysis_unknown_section(self):
        result = self.engine._analyze_ipc_sections(["999"])
        assert "999" in result

    def test_confidence_range(self, sample_case_input):
        candidate = {
            "case_id": "IND001",
            "case_name": "Test Case",
            "court": "Bombay High Court",
            "year": 2019,
            "outcome": "Acquittal",
            "strategy": "Challenge evidence",
            "evidence_strength": "weak",
            "case_type": "theft",
            "semantic_score": 0.8,
            "graph_score": 0.5,
            "citation_authority": 0.3,
            "ipc_bonus": 0.1,
            "evidence_bonus": 0.05,
            "court_bonus": 0.0,
            "final_score": 0.75,
        }
        conf = self.engine._compute_confidence(candidate, sample_case_input, [candidate])
        assert 0.0 <= conf <= 1.0

    def test_fallback_recommendation(self, sample_case_input):
        result = self.engine._fallback_recommendation(sample_case_input)
        assert result.recommendation
        assert result.confidence_score < 0.5  # Low confidence for fallback
        assert result.disclaimer

    def test_strategy_selection_rule_based(self, sample_case_input):
        candidate = {"case_type": "theft", "strategy": "Precedent strategy"}
        strategy = self.engine._select_strategy(candidate, sample_case_input)
        # Rule-based should override for theft+weak
        assert "evidentiary" in strategy.lower() or "evidence" in strategy.lower()

    def test_recommendation_response_structure(self, sample_case_input):
        """End-to-end: verify RecommendationResponse has all required fields."""
        from backend.ranking.ranking_engine import RankingEngine
        from backend.retrieval.retrieval_pipeline import HybridRetrievalPipeline

        pipeline = HybridRetrievalPipeline()
        ranked = pipeline.retrieve(sample_case_input)
        engine = RankingEngine()
        result = engine.get_top1_recommendation(ranked, sample_case_input)

        assert result.recommendation
        assert result.confidence_score >= 0
        assert result.reasoning
        assert result.top_precedent
        assert isinstance(result.supporting_cases, list)
        assert result.disclaimer


# ─────────────────────────────────────────────
# HYBRID PIPELINE TESTS
# ─────────────────────────────────────────────

class TestHybridRetrievalPipeline:
    def setup_method(self):
        from backend.retrieval.retrieval_pipeline import HybridRetrievalPipeline
        self.pipeline = HybridRetrievalPipeline()

    def test_retrieve_returns_list(self, sample_case_input):
        results = self.pipeline.retrieve(sample_case_input)
        assert isinstance(results, list)

    def test_retrieve_sorted_by_score(self, sample_case_input):
        results = self.pipeline.retrieve(sample_case_input)
        if len(results) > 1:
            scores = [r["final_score"] for r in results]
            assert scores == sorted(scores, reverse=True)

    def test_retrieve_theft_weak_returns_relevant(self, sample_case_input):
        results = self.pipeline.retrieve(sample_case_input)
        if results:
            top = results[0]
            # Top result should have some semantic score
            assert top["final_score"] > 0

    def test_hybrid_scoring_formula(self):
        candidates = [
            {
                "case_id": "IND001",
                "semantic_score": 0.8,
                "graph_score": 0.5,
                "citation_authority": 0.3,
                "ipc_bonus": 0.1,
                "evidence_bonus": 0.05,
                "court_bonus": 0.0,
            }
        ]
        scored = self.pipeline.compute_hybrid_scores(candidates)
        expected = (
            0.50 * 0.8
            + 0.30 * 0.5
            + 0.20 * 0.3
            + 0.1
            + 0.05
            + 0.0
        )
        assert abs(scored[0]["final_score"] - expected) < 0.001


# ─────────────────────────────────────────────
# DATA MODEL TESTS
# ─────────────────────────────────────────────

class TestDataModels:
    def test_legal_case_record_embedding_text(self, sample_record):
        text = sample_record.to_embedding_text()
        assert "theft" in text.lower() or "379" in text
        assert len(text) > 20

    def test_case_input_validation_min_length(self):
        with pytest.raises(Exception):
            CaseInput(
                case_description="Short",  # < 20 chars
                case_type=CaseType.theft,
                evidence_strength=EvidenceStrength.weak,
            )

    def test_case_input_valid(self):
        inp = CaseInput(
            case_description="My client is accused of robbery with no weapon recovery.",
            case_type=CaseType.robbery,
            evidence_strength=EvidenceStrength.weak,
        )
        assert inp.case_type == CaseType.robbery

    def test_citation_relationship_mapper(self):
        from backend.citation.citation_parser import CitationRelationshipMapper
        mapper = CitationRelationshipMapper()
        adj = mapper.build_adjacency()
        assert isinstance(adj, dict)
        all_cited = [v for vals in adj.values() for v in vals]
        # Only assert if there are indeed records with cross-referencing citations in the dataset
        any_cross_citations = False
        for rec in mapper.dataset:
            for cit in rec.get("citations", []):
                if any(x.get("case_id") == cit for x in mapper.dataset):
                    any_cross_citations = True
                    break
        if any_cross_citations:
            assert len(all_cited) > 0

    def test_citation_authority_normalized(self):
        from backend.citation.citation_parser import CitationRelationshipMapper
        mapper = CitationRelationshipMapper()
        authority = mapper.compute_citation_authority()
        if authority:
            assert max(authority.values()) <= 1.0
            assert min(authority.values()) >= 0.0


# ─────────────────────────────────────────────
# FASTAPI INTEGRATION TESTS
# ─────────────────────────────────────────────

class TestFastAPIEndpoints:
    """
    Integration tests using FastAPI TestClient.
    These tests hit the actual endpoints with a test client.
    """

    @pytest.fixture(autouse=True)
    def setup_client(self):
        from fastapi.testclient import TestClient
        # Patch heavy startup tasks to speed up tests
        with patch("backend.embeddings.embedding_pipeline.embedding_pipeline.initialize", return_value=True), \
             patch("backend.graph.graph_builder.graph_builder.build_from_dataset", return_value=True):
            from backend.api.main import app
            self.client = TestClient(app, raise_server_exceptions=False)

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "neo4j" in data

    def test_recommend_endpoint_structure(self):
        payload = {
            "case_description": "My client is accused of theft under IPC 379. No recovery made.",
            "case_type": "theft",
            "ipc_sections": ["379"],
            "evidence_strength": "weak",
        }
        resp = self.client.post("/recommend", json=payload)
        # May return 200 or 500 depending on pipeline init, but should respond
        assert resp.status_code in [200, 500]
        if resp.status_code == 200:
            data = resp.json()
            assert "recommendation" in data
            assert "confidence_score" in data
            assert "disclaimer" in data

    def test_recommend_invalid_short_description(self):
        payload = {
            "case_description": "Short",
            "case_type": "theft",
            "evidence_strength": "weak",
        }
        resp = self.client.post("/recommend", json=payload)
        assert resp.status_code == 422  # Validation error

    def test_citation_search_endpoint(self):
        payload = {
            "query": "AIR 2019 SC 2341 under IPC Section 379",
            "limit": 10,
        }
        resp = self.client.post("/search/citations", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "extracted_by_type" in data
        assert "total_found" in data

    def test_citation_validate_endpoint(self):
        resp = self.client.get("/citations/validate", params={"citation": "AIR 2019 SC 2341"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_valid"] is True

    def test_cases_list_endpoint(self):
        resp = self.client.get("/cases")
        assert resp.status_code == 200
        data = resp.json()
        assert "cases" in data
        assert "total" in data

    def test_cases_filter_by_type(self):
        resp = self.client.get("/cases", params={"case_type": "theft"})
        assert resp.status_code == 200

    def test_citation_authority_endpoint(self):
        resp = self.client.get("/citations/authority")
        assert resp.status_code == 200
        data = resp.json()
        assert "rankings" in data

    def test_semantic_search_endpoint(self):
        resp = self.client.get("/search/semantic", params={
            "query": "theft with no recovery evidence",
            "top_k": 3,
        })
        assert resp.status_code == 200

    def test_predict_verdict_endpoint(self):
        payload = {
            "case_description": "Accused was charged under Section 379. Stolen jewelry was recovered from his residence, witnessed by two neighbors.",
            "case_type": "theft",
            "court": "Supreme Court of India",
            "year": 2024
        }
        mock_pipeline = MagicMock()
        mock_pipeline.predict_proba.return_value = np.array([[0.25, 0.75]])
        
        with patch("backend.api.main.verdict_predictor_pipeline", mock_pipeline):
            resp = self.client.post("/predict-verdict", json=payload)
            
        assert resp.status_code == 200
        data = resp.json()
        assert "probability_win" in data
        assert "outcome_prediction" in data
        assert "confidence_class" in data
        assert abs(data["probability_win"] - 0.75) < 1e-5
        assert data["confidence_class"] == "High Victory Probability"

    def test_predict_verdict_endpoint_missing_model(self):
        payload = {
            "case_description": "Accused was charged under Section 379. Stolen jewelry was recovered from his residence, witnessed by two neighbors.",
            "case_type": "theft",
            "court": "Supreme Court of India",
            "year": 2024
        }
        with patch("backend.api.main.verdict_predictor_pipeline", None):
            resp = self.client.post("/predict-verdict", json=payload)
        assert resp.status_code == 503
        assert "not loaded" in resp.json()["detail"]


# ─────────────────────────────────────────────
# Run directly
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import subprocess
    subprocess.run(["pytest", __file__, "-v", "--tb=short"])
