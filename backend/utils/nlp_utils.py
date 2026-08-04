"""
nlp_utils.py — Legal NLP Preprocessing Utilities
==================================================
MODULE: NLP Text Processing Layer

CONCEPT:
  Legal text requires specialized NLP preprocessing:
  - Named Entity Recognition (NER) for person, court, date entities
  - Legal term tokenization (IPC sections, case names)
  - Stop word removal adapted for legal domain
  - Text normalization for consistent embedding input

TOOLS:
  - spaCy: NER, POS tagging, dependency parsing
  - regex: Legal pattern extraction
  - Custom legal stop words

USAGE:
  from backend.utils.nlp_utils import legal_nlp
  doc = legal_nlp.process("State v. Ramesh charged under IPC 379")
  entities = legal_nlp.extract_entities(doc)
"""

import re
from typing import List, Dict, Tuple, Optional
from loguru import logger

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except Exception:
    logger.warning("spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")
    nlp = None
    SPACY_AVAILABLE = False


# ─────────────────────────────────────────────
# Legal Domain Stop Words
# ─────────────────────────────────────────────

LEGAL_STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "that", "this",
    "these", "those", "it", "its", "he", "she", "they", "them", "their",
    "said", "also", "such", "any", "all", "both", "each", "few", "more",
    "most", "other", "some", "than", "then", "there", "when", "where",
    "which", "who", "whom", "whose",
}

# Legal terms to preserve (never remove as stop words)
LEGAL_PRESERVE_TERMS = {
    "ipc", "crpc", "cpc", "ndps", "evidence", "accused", "witness",
    "prosecution", "defense", "conviction", "acquittal", "bail", "appeal",
    "section", "act", "court", "judge", "judgment", "petition", "fir",
    "complaint", "cognizance", "trial", "hearing", "verdict", "sentence",
    "imprisonment", "fine", "probation", "pardon", "remission",
}


# ─────────────────────────────────────────────
# LegalNLP
# ─────────────────────────────────────────────

class LegalNLP:
    """
    NLP processor for legal text.

    Provides:
    - Entity extraction (persons, courts, dates, organizations)
    - Legal term keyword extraction
    - Text cleaning and normalization
    - Case name parsing
    """

    def __init__(self):
        self._nlp = nlp
        self._available = SPACY_AVAILABLE

    def process(self, text: str):
        """
        Process text with spaCy NLP pipeline.
        Returns spaCy Doc object or None if spaCy unavailable.
        """
        if not self._available or not text:
            return None
        return self._nlp(text[:10000])  # limit for safety

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from legal text.

        Returns:
            Dict with keys: persons, organizations, courts, dates, locations
        """
        entities: Dict[str, List[str]] = {
            "persons": [],
            "organizations": [],
            "courts": [],
            "dates": [],
            "locations": [],
        }

        if self._available:
            doc = self.process(text)
            if doc:
                for ent in doc.ents:
                    label = ent.label_
                    text_val = ent.text.strip()
                    if label == "PERSON":
                        entities["persons"].append(text_val)
                    elif label == "ORG":
                        # Detect courts
                        if any(w in text_val.lower() for w in ["court", "tribunal", "bench"]):
                            entities["courts"].append(text_val)
                        else:
                            entities["organizations"].append(text_val)
                    elif label == "DATE":
                        entities["dates"].append(text_val)
                    elif label in ("GPE", "LOC"):
                        entities["locations"].append(text_val)

        # Regex-based court detection (supplements spaCy)
        court_pattern = re.compile(
            r"(?:Supreme Court|High Court|Sessions Court|Magistrate Court|"
            r"Family Court|Cyber Court|Consumer Forum|Tribunal)[^\.\n]*",
            re.IGNORECASE,
        )
        for match in court_pattern.finditer(text):
            court_name = match.group(0).strip()[:80]
            if court_name not in entities["courts"]:
                entities["courts"].append(court_name)

        # Deduplicate
        return {k: list(set(v)) for k, v in entities.items()}

    def extract_keywords(self, text: str, top_n: int = 15) -> List[str]:
        """
        Extract top legal keywords from text.

        Uses TF-like scoring: noun phrases and legal terms
        score higher than common words.
        """
        keywords: Dict[str, int] = {}

        if self._available:
            doc = self.process(text)
            if doc:
                for token in doc:
                    word = token.lemma_.lower()
                    if (
                        not token.is_stop
                        and not token.is_punct
                        and len(word) > 2
                        and word not in LEGAL_STOP_WORDS
                    ):
                        # Boost legal preserve terms
                        boost = 3 if word in LEGAL_PRESERVE_TERMS else 1
                        keywords[word] = keywords.get(word, 0) + boost

                # Also extract noun chunks (phrases)
                for chunk in doc.noun_chunks:
                    phrase = chunk.text.lower().strip()
                    if len(phrase) > 3 and phrase not in LEGAL_STOP_WORDS:
                        keywords[phrase] = keywords.get(phrase, 0) + 2
        else:
            # Fallback: simple word frequency
            words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
            for w in words:
                if w not in LEGAL_STOP_WORDS:
                    keywords[w] = keywords.get(w, 0) + 1

        sorted_kw = sorted(keywords.items(), key=lambda x: x[1], reverse=True)
        return [kw for kw, _ in sorted_kw[:top_n]]

    def normalize_text(self, text: str) -> str:
        """
        Normalize legal text for consistent embedding:
        - Lowercase
        - Remove special chars (keep alphanumeric + spaces)
        - Collapse whitespace
        - Expand common legal abbreviations
        """
        # Expand abbreviations
        abbrev_map = {
            r"\bu/s\b": "under section",
            r"\bv\.\b": "versus",
            r"\bHC\b": "High Court",
            r"\bSC\b": "Supreme Court",
            r"\bSCC\b": "Supreme Court Cases",
            r"\bCr\.?\s?P\.?C\.?\b": "Criminal Procedure Code",
            r"\bI\.?P\.?C\.?\b": "Indian Penal Code",
            r"\bFIR\b": "First Information Report",
        }
        for pattern, replacement in abbrev_map.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        # Lowercase and clean
        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9\s.,;:()/]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def parse_case_name(self, case_name: str) -> Dict[str, str]:
        """
        Parse "Plaintiff v. Defendant" style case names.

        Returns:
            {plaintiff, defendant, raw}
        """
        patterns = [
            r"^(.+?)\s+v\.?\s+(.+)$",          # X v. Y
            r"^(.+?)\s+versus\s+(.+)$",          # X versus Y
            r"^State\s+(?:of\s+\w+)?\s+v\.?\s+(.+)$",  # State v. Accused
        ]
        for pattern in patterns:
            m = re.match(pattern, case_name.strip(), re.IGNORECASE)
            if m:
                if m.lastindex == 1:
                    return {"plaintiff": "State", "defendant": m.group(1), "raw": case_name}
                return {"plaintiff": m.group(1), "defendant": m.group(2), "raw": case_name}
        return {"plaintiff": "", "defendant": "", "raw": case_name}

    def build_legal_query(
        self,
        facts: str,
        ipc_sections: List[str],
        evidence_strength: str,
        case_type: str,
    ) -> str:
        """
        Build an optimized query string for embedding search.
        Combines key legal signals into a compact, embedding-friendly text.
        """
        parts = []

        # Normalize and truncate facts
        clean_facts = self.normalize_text(facts)[:400]
        parts.append(clean_facts)

        # Add IPC section context
        if ipc_sections:
            ipc_str = "Indian Penal Code sections " + ", ".join(ipc_sections)
            parts.append(ipc_str)

        # Evidence signal
        ev_map = {
            "weak": "insufficient evidence circumstantial no recovery single witness",
            "moderate": "partial evidence documentary testimony",
            "strong": "digital forensic evidence recovery eyewitness CCTV",
        }
        parts.append(ev_map.get(evidence_strength, evidence_strength))

        # Case type signal
        type_map = {
            "theft": "theft stolen property dishonest taking",
            "murder": "homicide death injury intention malice aforethought",
            "cheating_fraud": "cheating fraud deception dishonest inducement",
            "domestic_violence": "cruelty dowry harassment matrimonial",
            "narcotics": "narcotic drug possession NDPS controlled substance",
            "robbery": "robbery force violence fear theft combined",
            "commercial_dispute": "contract breach commercial agreement",
            "family_matrimonial": "matrimonial maintenance divorce custody",
            "cyber_crime": "cybercrime digital fraud IT Act",
        }
        parts.append(type_map.get(case_type, case_type))

        return " ".join(parts)


# Singleton
legal_nlp = LegalNLP()
