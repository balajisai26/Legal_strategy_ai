"""
citation_parser.py — Citation Parsing & Extraction Engine
==========================================================
MODULE: Citation Intelligence Layer

CONCEPT:
  Legal citations follow structured patterns in Indian law:
  - Supreme Court: "AIR YYYY SC NNNN" or "YYYY SCC NNN"  
  - High Courts: "YYYY HC NAME NNN"
  - Internal cross-refs: case_id strings like "IND001"

  This module:
  1. Extracts citations using compiled regex patterns
  2. Normalizes them to canonical form
  3. Validates them against the known dataset
  4. Builds citation frequency and authority weights

ARCHITECTURE:
  Raw Text → RegexEngine → CitationExtractor
           → CitationNormalizer → CitationValidator
           → CitationGraph (nodes + edges)

OPTIMIZATION:
  - Compiled regex patterns (faster repeated matching)
  - Deduplication before storage
  - Batch processing with pandas vectorized ops
"""

import re
import json
from typing import List, Dict, Set, Tuple, Optional
from pathlib import Path
from loguru import logger
from backend.core.config import settings


# ─────────────────────────────────────────────
# Compiled Regex Patterns
# ─────────────────────────────────────────────

CITATION_PATTERNS = {
    # AIR Year Court Number  e.g. "AIR 2019 SC 2341"
    "air_sc": re.compile(
        r"\bAIR\s+(\d{4})\s+(SC|Bom|Del|Mad|Cal|All|Raj|Ker|Kar|MP|P&H|Guj|AP|Tel)\s+(\d+)\b",
        re.IGNORECASE,
    ),
    # SCC citations e.g. "2018 SCC 567" or "(2020) 3 SCC 456"
    "scc": re.compile(
        r"\(?\b(\d{4})\)?\s+(?:\d+\s+)?SCC\s+(\d+)\b",
        re.IGNORECASE,
    ),
    # CrLJ citations
    "crlj": re.compile(
        r"\b(\d{4})\s+Cr\.?L\.?J\.?\s+(\d+)\b",
        re.IGNORECASE,
    ),
    # Internal dataset case IDs e.g. "IND001", "IND012"
    "internal": re.compile(
        r"\bIND\d{3,4}\b",
        re.IGNORECASE,
    ),
    # IPC Section references e.g. "IPC 379", "Section 420", "u/s 302"
    "ipc_section": re.compile(
        r"(?:IPC|Section|Sec\.|u/s|under\s+section)\s+(\d+[A-Za-z]?(?:/\d+[A-Za-z]?)*)",
        re.IGNORECASE,
    ),
    # NDPS Act references
    "ndps": re.compile(
        r"\bNDPS[-\s](\d+[A-Za-z]?)\b",
        re.IGNORECASE,
    ),
    # IT Act references
    "it_act": re.compile(
        r"\bIT[-\s](66[A-Za-z]?|67[A-Za-z]?|43[A-Za-z]?)\b",
        re.IGNORECASE,
    ),
}


# ─────────────────────────────────────────────
# CitationExtractor
# ─────────────────────────────────────────────

class CitationExtractor:
    """
    Extracts all legal citations from raw text using compiled regex patterns.
    
    Example:
        extractor = CitationExtractor()
        citations = extractor.extract("Ref: AIR 2019 SC 2341 and IND003")
        # → ["AIR 2019 SC 2341", "IND003"]
    """

    def extract_all(self, text: str) -> Dict[str, List[str]]:
        """
        Extract all citation types from text.
        
        Returns:
            Dict mapping citation type → list of matched strings
        """
        results: Dict[str, List[str]] = {}
        for pattern_name, pattern in CITATION_PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                # Flatten tuple matches (from groups) to strings
                flat = []
                for m in matches:
                    if isinstance(m, tuple):
                        flat.append(" ".join(str(g) for g in m if g))
                    else:
                        flat.append(str(m))
                results[pattern_name] = list(set(flat))
        return results

    def extract_flat(self, text: str) -> List[str]:
        """
        Extract all citations as a flat deduplicated list.
        Useful for embedding and graph storage.
        """
        all_citations: Set[str] = set()
        for pattern_name, pattern in CITATION_PATTERNS.items():
            raw_matches = pattern.findall(text)
            for m in raw_matches:
                if isinstance(m, tuple):
                    joined = " ".join(str(g) for g in m if g)
                    all_citations.add(joined.strip())
                else:
                    all_citations.add(str(m).strip())
        return sorted(all_citations)

    def extract_ipc_sections(self, text: str) -> List[str]:
        """Extract only IPC section numbers from text."""
        sections = []
        for match in CITATION_PATTERNS["ipc_section"].finditer(text):
            sections.append(match.group(1).strip())
        # Also match NDPS
        for match in CITATION_PATTERNS["ndps"].finditer(text):
            sections.append(f"NDPS-{match.group(1)}")
        # Also match IT Act
        for match in CITATION_PATTERNS["it_act"].finditer(text):
            sections.append(f"IT-{match.group(1)}")
        return list(set(sections))

    def extract_internal_refs(self, text: str) -> List[str]:
        """Extract internal dataset case references like IND001."""
        return CITATION_PATTERNS["internal"].findall(text)


# ─────────────────────────────────────────────
# CitationNormalizer
# ─────────────────────────────────────────────

class CitationNormalizer:
    """
    Normalizes extracted citations to a canonical form.
    Removes whitespace inconsistencies, standardizes capitalization.
    
    Example:
        normalize("air  2019 sc 2341") → "AIR 2019 SC 2341"
        normalize("IND003") → "IND003"
    """

    COURT_ABBR_MAP = {
        "supreme court": "SC",
        "bombay": "Bom",
        "delhi": "Del",
        "madras": "Mad",
        "calcutta": "Cal",
        "allahabad": "All",
    }

    def normalize(self, citation: str) -> str:
        """Normalize a single citation string."""
        # Collapse multiple spaces
        citation = re.sub(r"\s+", " ", citation.strip())
        # Uppercase common prefixes
        citation = re.sub(r"\bair\b", "AIR", citation, flags=re.IGNORECASE)
        citation = re.sub(r"\bscc\b", "SCC", citation, flags=re.IGNORECASE)
        citation = re.sub(r"\bind\b", "IND", citation, flags=re.IGNORECASE)
        citation = re.sub(r"\bsc\b", "SC", citation, flags=re.IGNORECASE)
        
        # Standardize other known HC abbreviations to proper case
        for hc in ["Bom", "Del", "Mad", "Cal", "All", "Raj", "Ker", "Kar", "MP", "Guj", "AP", "Tel"]:
            citation = re.sub(r"\b" + hc + r"\b", hc, citation, flags=re.IGNORECASE)
        return citation.strip()

    def normalize_all(self, citations: List[str]) -> List[str]:
        """Normalize a list of citations, deduplicating after normalization."""
        normalized = [self.normalize(c) for c in citations]
        return list(set(normalized))

    def to_citation_id(self, citation: str) -> str:
        """
        Convert a citation to a stable ID for Neo4j node key.
        
        Example:
            "AIR 2019 SC 2341" → "AIR_2019_SC_2341"
        """
        clean = re.sub(r"[^\w]", "_", citation.strip())
        clean = re.sub(r"_+", "_", clean)
        return clean.upper().strip("_")


# ─────────────────────────────────────────────
# CitationValidator
# ─────────────────────────────────────────────

class CitationValidator:
    """
    Validates citations against the known dataset.
    
    - Internal citations (IND001...) validated against loaded dataset.
    - External citations (AIR, SCC) validated by format regex only.
    - Returns validation report with is_valid, confidence.
    """

    def __init__(self, dataset_path: Optional[str] = None):
        self._known_case_ids: Set[str] = set()
        self._known_citations: Set[str] = set()
        dataset_path = dataset_path or settings.dataset_path
        self._load_known(dataset_path)

    def _load_known(self, path: str):
        """Load known case IDs and citations from dataset."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                dataset = json.load(f)
            for record in dataset:
                self._known_case_ids.add(record["case_id"].upper())
                for cit in record.get("citations", []):
                    self._known_citations.add(cit.strip().upper())
            logger.info(
                f"Validator loaded {len(self._known_case_ids)} cases, "
                f"{len(self._known_citations)} known citations."
            )
        except FileNotFoundError:
            logger.warning(f"Dataset not found at {path}; validation disabled.")

    def validate(self, citation: str) -> Dict:
        """
        Validate a single citation.
        
        Returns:
            {is_valid, type, confidence, message}
        """
        cit_upper = citation.strip().upper()

        # Check internal reference
        if re.match(r"^IND\d+$", cit_upper):
            is_valid = cit_upper in self._known_case_ids
            return {
                "citation": citation,
                "is_valid": is_valid,
                "type": "internal",
                "confidence": 1.0 if is_valid else 0.0,
                "message": "Found in dataset" if is_valid else "Not in dataset",
            }

        # Check known external citations
        if cit_upper in self._known_citations:
            return {
                "citation": citation,
                "is_valid": True,
                "type": "external_known",
                "confidence": 0.95,
                "message": "Matched in citation registry",
            }

        # Format-validate external citations
        if CITATION_PATTERNS["air_sc"].match(citation):
            return {
                "citation": citation,
                "is_valid": True,
                "type": "air_format",
                "confidence": 0.7,
                "message": "Valid AIR citation format",
            }
        if CITATION_PATTERNS["scc"].match(citation):
            return {
                "citation": citation,
                "is_valid": True,
                "type": "scc_format",
                "confidence": 0.7,
                "message": "Valid SCC citation format",
            }

        return {
            "citation": citation,
            "is_valid": False,
            "type": "unknown",
            "confidence": 0.0,
            "message": "Unrecognized citation format",
        }

    def validate_batch(self, citations: List[str]) -> List[Dict]:
        """Validate a batch of citations."""
        return [self.validate(c) for c in citations]


# ─────────────────────────────────────────────
# CitationRelationshipMapper
# ─────────────────────────────────────────────

class CitationRelationshipMapper:
    """
    Builds a citation adjacency map from the full dataset.
    Used to populate Neo4j CITES edges and compute PageRank-style
    citation authority scores.
    
    Citation authority: cases cited more often by other cases
    are treated as higher-authority precedents.
    """

    def __init__(self, dataset_path: Optional[str] = None):
        dataset_path = dataset_path or settings.dataset_path
        self.dataset = self._load(dataset_path)
        self.extractor = CitationExtractor()
        self.normalizer = CitationNormalizer()

    def _load(self, path: str) -> List[Dict]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Dataset not found: {path}")
            return []

    def build_adjacency(self) -> Dict[str, List[str]]:
        """
        Build {case_id → [cited_case_ids]} adjacency dict
        considering only internal cross-references.
        """
        adjacency: Dict[str, List[str]] = {}
        for record in self.dataset:
            cid = record["case_id"]
            refs = []
            for cit in record.get("citations", []):
                if re.match(r"^IND\d+$", cit.strip().upper()):
                    refs.append(cit.strip().upper())
            adjacency[cid] = refs
        return adjacency

    def compute_citation_authority(self) -> Dict[str, float]:
        """
        Compute a simple citation authority score for each case.
        Authority = number of times a case is cited by others,
        normalized to [0, 1].
        
        Used in the ranking algorithm to boost strategies from
        frequently-cited precedents.
        """
        adjacency = self.build_adjacency()
        in_degree: Dict[str, int] = {}

        for case_id, cited_list in adjacency.items():
            for cited in cited_list:
                in_degree[cited] = in_degree.get(cited, 0) + 1

        if not in_degree:
            return {}

        max_degree = max(in_degree.values())
        return {k: v / max_degree for k, v in in_degree.items()}

    def get_citation_pairs(self) -> List[Tuple[str, str]]:
        """
        Return all (citing_case_id, cited_case_id) pairs for
        populating Neo4j CITES relationships.
        """
        adjacency = self.build_adjacency()
        pairs = []
        for case_id, cited_list in adjacency.items():
            for cited in cited_list:
                pairs.append((case_id, cited))
        return pairs


# ─────────────────────────────────────────────
# Convenience singleton exports
# ─────────────────────────────────────────────

extractor = CitationExtractor()
normalizer = CitationNormalizer()
validator = CitationValidator()
mapper = CitationRelationshipMapper()
