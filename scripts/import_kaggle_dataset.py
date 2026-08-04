#!/usr/bin/env python3
"""
import_kaggle_dataset.py — Custom Dataset Import & RAG Reindexing Utility
========================================================================
This utility imports external legal datasets (e.g. from Kaggle) in CSV or JSON 
formats, maps the headers, extracts missing fields (such as IPC sections and 
citations) using the system's regex parser, generates rule-based strategies 
if absent, validates every record against the Pydantic system models, and 
rebuilds the FAISS vector database.

Usage:
    python scripts/import_kaggle_dataset.py --file path/to/dataset.csv
    python scripts/import_kaggle_dataset.py --file path/to/dataset.json --mapping "facts:text,case_name:Title"
"""

import sys
import os
import json
import argparse
import time
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
import pandas as pd
from backend.core.config import settings
from backend.core.models import LegalCaseRecord, CaseType, EvidenceStrength, Outcome
from backend.citation.citation_parser import CitationExtractor

# Standard synonym-based column auto-mapper dictionary
AUTO_MAPPER = {
    "case_id": ["case_id", "caseid", "id", "record_id", "uid"],
    "case_name": ["case_name", "casename", "title", "name", "party_names", "parties"],
    "facts": ["facts", "fact", "facts_summary", "text", "description", "details", "case_facts"],
    "judgment": ["judgment", "decision", "held", "ruling", "judgement", "outcome_text"],
    "court": ["court", "court_name", "bench", "jurisdiction"],
    "year": ["year", "decision_year", "date", "judgment_date"],
    "outcome": ["outcome", "verdict", "disposition", "status"],
    "ipc_sections": ["ipc_sections", "sections", "ipc", "charges"],
    "citations": ["citations", "citation", "referenced_cases", "ref"],
    "judge": ["judge", "judges", "honorable_judge"],
    "strategy": ["strategy", "defense_strategy", "legal_strategy", "recommendation"],
    "evidence_strength": ["evidence_strength", "strength", "evidence_quality"],
    "case_type": ["case_type", "category", "crime_type", "type"],
    "keywords": ["keywords", "keyword", "tags", "tags_list"]
}


def parse_arguments():
    parser = argparse.ArgumentParser(description="Kaggle/External Dataset Importer for Legal Strategy AI")
    parser.add_argument(
        "-f", "--file",
        required=True,
        help="Path to the custom Kaggle CSV or JSON dataset file"
    )
    parser.add_argument(
        "-o", "--output",
        default=settings.dataset_path,
        help=f"Target output JSON dataset path (defaults to settings.dataset_path: {settings.dataset_path})"
    )
    parser.add_argument(
        "--mapping",
        help="Custom column mapping as a comma-separated key:value string (e.g. 'facts:text,case_name:Title')"
    )
    parser.add_argument(
        "--skip-rebuild",
        action="store_true",
        help="Skip automatic FAISS database reindexing after successful import"
    )
    return parser.parse_args()


def detect_column_mappings(df_columns: List[str], custom_mapping_str: Optional[str] = None) -> Dict[str, str]:
    """Dynamically map dataframe column names to schema keys using custom inputs and auto synonyms."""
    mapping = {}
    
    # Process custom mapping if provided
    if custom_mapping_str:
        for pair in custom_mapping_str.split(","):
            if ":" in pair:
                schema_key, col_name = pair.split(":", 1)
                schema_key = schema_key.strip()
                col_name = col_name.strip()
                if col_name in df_columns:
                    mapping[schema_key] = col_name
                    logger.info(f"Custom mapping applied: {schema_key} -> '{col_name}'")
                else:
                    logger.warning(f"Custom mapped column '{col_name}' not found in file headers.")
                    
    # Auto-detect remaining fields
    for schema_key, synonyms in AUTO_MAPPER.items():
        if schema_key in mapping:
            continue
            
        # Try exact match or common synonyms case-insensitively
        for col in df_columns:
            if col.lower() in [syn.lower() for syn in synonyms] or col.lower() == schema_key.lower():
                mapping[schema_key] = col
                logger.info(f"Auto-detected mapping: {schema_key} -> '{col}'")
                break
                
    return mapping


def infer_case_type(facts_text: str) -> CaseType:
    """Intelligently infer case type from facts text keywords."""
    text_lower = facts_text.lower()
    if any(k in text_lower for k in ["theft", "stole", "robbed", "robbery", "stolen", "burglary"]):
        return CaseType.theft
    elif any(k in text_lower for k in ["murder", "killed", "homicide", "killing", "death", "302"]):
        return CaseType.murder
    elif any(k in text_lower for k in ["cheat", "cheating", "fraud", "forge", "forgery", "420", "deceive"]):
        return CaseType.cheating_fraud
    elif any(k in text_lower for k in ["dowry", "cruelty", "matrimonial", "domestic violence", "498a", "husband", "wife"]):
        return CaseType.domestic_violence
    elif any(k in text_lower for k in ["narcotics", "drug", "drugs", "ndps", "contraband", "heroin", "ganja"]):
        return CaseType.narcotics
    elif any(k in text_lower for k in ["commercial", "contract", "breach", "business", "company", "invoice"]):
        return CaseType.commercial_dispute
    elif any(k in text_lower for k in ["cyber", "hacking", "hacked", "ip spoofing", "online fraud", "phishing", "it act"]):
        return CaseType.cyber_crime
    elif any(k in text_lower for k in ["divorce", "maintenance", "marriage", "custody"]):
        return CaseType.family_matrimonial
    return CaseType.other


def infer_evidence_strength(facts_text: str) -> EvidenceStrength:
    """Infer evidence strength based on standard prosecution vulnerabilities in legal facts."""
    text_lower = facts_text.lower()
    weak_signals = ["no recovery", "sole witness", "single witness", "uncorroborated", "circumstantial", "procedural violation", "delayed", "poor lighting"]
    strong_signals = ["cctv", "forensic", "dna", "fingerprint", "recovery made", "recovered", "whatsapp chats", "bank statements", "confession"]
    
    weak_count = sum(1 for s in weak_signals if s in text_lower)
    strong_count = sum(1 for s in strong_signals if s in text_lower)
    
    if weak_count > strong_count:
        return EvidenceStrength.weak
    elif strong_count > weak_count:
        return EvidenceStrength.strong
    return EvidenceStrength.moderate


def infer_outcome(facts_text: str, judgment_text: str) -> Outcome:
    """Infer case outcome from text analysis."""
    text = (facts_text + " " + judgment_text).lower()
    if any(k in text for k in ["acquitted", "acquittal", "quashed", "set aside", "discharged"]):
        return Outcome.acquittal
    elif any(k in text for k in ["convicted", "conviction", "upheld", "sentenced", "guilty"]):
        return Outcome.conviction
    elif any(k in text for k in ["pending", "trial ongoing", "sub-judice"]):
        return Outcome.pending
    return Outcome.other


def generate_legal_strategy(facts: str, case_type: CaseType, outcome: Outcome) -> str:
    """Dynamically generate a high-quality, rule-based legal strategy if missing."""
    facts_lower = facts.lower()
    
    if case_type == CaseType.theft:
        if "recovery" in facts_lower or "recovered" in facts_lower:
            return "Challenge authenticity/chain of custody of recovered items; audit witness credibility."
        return "Challenge evidentiary reliability due to lack of recovery evidence and sole witness testimony without corroboration."
        
    elif case_type == CaseType.murder:
        if "circumstantial" in facts_lower or "last seen" in facts_lower:
            return "Break circumstantial evidence chain by proving last-seen theory is incomplete; challenge motive and demand forensic corroboration."
        return "Challenge the credibility of eyewitness accounts and push for strict validation of forensic and medical reports."
        
    elif case_type == CaseType.cheating_fraud:
        return "Establish presence or lack of dishonest intent at the inception of transactions; distinguish civil breach of contract from criminal fraud."
        
    elif case_type == CaseType.domestic_violence:
        return "Establish lack of physical or mental corroborating evidence; build case chronology to counter false matrimonial harassment allegations."
        
    elif case_type == CaseType.narcotics:
        return "Challenge procedural compliance under NDPS Section 50 and attack chain of custody through delayed laboratory submissions."
        
    elif case_type == CaseType.commercial_dispute:
        return "Establish lack of contract performance obligations or construct force majeure defense; utilize email trails to prove commercial understanding."
        
    elif case_type == CaseType.cyber_crime:
        return "Audit device fingerprints and metadata; challenge IP attribution by arguing possibility of IP spoofing or shared device networks."
        
    # General fallback based on outcome
    if outcome == Outcome.acquittal:
        return "Leverage weak prosecution evidence, highlighting lack of corroboration, absence of independent witnesses, and procedural lapses."
    return "Consolidate precedent-based rulings matching the facts, and request mitigation or discharge based on lack of criminal intent."


def extract_keywords(facts: str, case_type: str) -> List[str]:
    """Extract standard keywords from facts text."""
    words = facts.lower().split()
    # Simple deduplicated list of nouns/adjectives > 4 characters
    stopwords = {"about", "there", "their", "under", "which", "after", "before", "these", "those", "accused", "complainant"}
    candidates = []
    for w in words:
        cleaned = ''.join(c for c in w if c.isalnum())
        if len(cleaned) > 4 and cleaned not in stopwords:
            candidates.append(cleaned)
            
    # Get top 5 most common keywords and include case type
    freq = {}
    for c in candidates:
        freq[c] = freq.get(c, 0) + 1
    sorted_keywords = sorted(freq.keys(), key=lambda x: freq[x], reverse=True)[:6]
    
    if case_type not in sorted_keywords:
        sorted_keywords.insert(0, case_type)
    return sorted_keywords[:5]


def main():
    args = parse_arguments()
    start_time = time.time()
    
    file_path = Path(args.file)
    if not file_path.exists():
        logger.error(f"Kaggle/external dataset file not found at: {file_path}")
        sys.exit(1)
        
    logger.info(f"Loading external dataset from: {file_path}...")
    
    # 1. Load file based on extension
    try:
        if file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path)
        elif file_path.suffix.lower() == ".json":
            df = pd.read_json(file_path)
        else:
            logger.error(f"Unsupported file format: {file_path.suffix}. Please provide a CSV or JSON file.")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to read dataset file: {e}")
        sys.exit(1)
        
    row_count = len(df)
    logger.info(f"Loaded {row_count} records. Columns present: {list(df.columns)}")
    
    # 2. Detect column mapping
    mapping = detect_column_mappings(list(df.columns), args.mapping)
    
    # Verify we at least have 'facts' mapped (critical for embedding)
    if "facts" not in mapping:
        logger.error(
            "CRITICAL ERROR: Could not map the 'facts' column (synonyms tried: facts, text, description, etc.). "
            "Please provide a manual mapping using the --mapping argument, e.g. --mapping 'facts:your_facts_column_name'"
        )
        sys.exit(1)
        
    logger.info(f"Mapped schema fields: {mapping}")
    
    # Initialize citation extractor
    extractor = CitationExtractor()
    imported_records = []
    
    # 3. Process each record
    logger.info("Processing and validating records...")
    for idx, row in df.iterrows():
        # Get raw facts
        facts_val = str(row[mapping["facts"]]) if pd.notna(row[mapping["facts"]]) else ""
        if not facts_val or len(facts_val.strip()) < 20:
            logger.warning(f"Row {idx}: Facts content empty or too short. Skipping.")
            continue
            
        # Extract or generate values
        case_id = str(row[mapping["case_id"]]) if "case_id" in mapping and pd.notna(row[mapping["case_id"]]) else f"KAG{str(idx + 1).zfill(3)}"
        case_name = str(row[mapping["case_name"]]) if "case_name" in mapping and pd.notna(row[mapping["case_name"]]) else f"Kaggle Precedent Case #{idx + 1}"
        judgment = str(row[mapping["judgment"]]) if "judgment" in mapping and pd.notna(row[mapping["judgment"]]) else "Detailed judgment text not provided in source."
        court = str(row[mapping["court"]]) if "court" in mapping and pd.notna(row[mapping["court"]]) else "Supreme Court of India"
        
        # Parse year
        year = 2023
        if "year" in mapping and pd.notna(row[mapping["year"]]):
            try:
                # Extract 4-digit year
                val = str(row[mapping["year"]])
                years = [int(s) for s in val.split() if s.isdigit() and len(s) == 4]
                if years:
                    year = years[0]
                else:
                    year = int(float(val))
            except ValueError:
                pass
                
        # Parse or generate outcome
        outcome = Outcome.other
        if "outcome" in mapping and pd.notna(row[mapping["outcome"]]):
            val = str(row[mapping["outcome"]]).strip().lower()
            if "acquitted" in val or "acquittal" in val:
                outcome = Outcome.acquittal
            elif "convict" in val:
                outcome = Outcome.conviction
            elif "pending" in val:
                outcome = Outcome.pending
        else:
            outcome = infer_outcome(facts_val, judgment)
            
        # Parse or generate Case Type
        case_type = CaseType.other
        if "case_type" in mapping and pd.notna(row[mapping["case_type"]]):
            try:
                case_type = CaseType(str(row[mapping["case_type"]]).lower().strip())
            except ValueError:
                case_type = infer_case_type(facts_val)
        else:
            case_type = infer_case_type(facts_val)
            
        # Parse or generate Evidence Strength
        evidence_strength = EvidenceStrength.moderate
        if "evidence_strength" in mapping and pd.notna(row[mapping["evidence_strength"]]):
            try:
                evidence_strength = EvidenceStrength(str(row[mapping["evidence_strength"]]).lower().strip())
            except ValueError:
                evidence_strength = infer_evidence_strength(facts_val)
        else:
            evidence_strength = infer_evidence_strength(facts_val)
            
        # Auto-extract IPC sections and Citations using our regex engine
        ipc_sections = []
        if "ipc_sections" in mapping and pd.notna(row[mapping["ipc_sections"]]):
            val = row[mapping["ipc_sections"]]
            if isinstance(val, list):
                ipc_sections = [str(x) for x in val]
            elif isinstance(val, str):
                ipc_sections = [x.strip() for x in val.split(",") if x.strip()]
        else:
            ipc_sections = extractor.extract_ipc_sections(facts_val)
            
        citations = []
        if "citations" in mapping and pd.notna(row[mapping["citations"]]):
            val = row[mapping["citations"]]
            if isinstance(val, list):
                citations = [str(x) for x in val]
            elif isinstance(val, str):
                citations = [x.strip() for x in val.split(",") if x.strip()]
        else:
            citations = extractor.extract_flat(facts_val + " " + judgment)
            
        judge = str(row[mapping["judge"]]) if "judge" in mapping and pd.notna(row[mapping["judge"]]) else "Hon'ble Justice"
        
        # Parse or generate strategy
        strategy = ""
        if "strategy" in mapping and pd.notna(row[mapping["strategy"]]):
            strategy = str(row[mapping["strategy"]]).strip()
            
        if not strategy or len(strategy) < 10:
            strategy = generate_legal_strategy(facts_val, case_type, outcome)
            
        keywords = []
        if "keywords" in mapping and pd.notna(row[mapping["keywords"]]):
            val = row[mapping["keywords"]]
            if isinstance(val, list):
                keywords = [str(x) for x in val]
            elif isinstance(val, str):
                keywords = [x.strip() for x in val.split(",") if x.strip()]
        else:
            keywords = extract_keywords(facts_val, case_type.value)
            
        # 4. Construct internal data model to validate schema
        try:
            record = LegalCaseRecord(
                case_id=case_id,
                case_name=case_name,
                facts=facts_val,
                judgment=judgment,
                strategy=strategy,
                court=court,
                year=year,
                ipc_sections=ipc_sections,
                citations=citations,
                judge=judge,
                outcome=outcome.value,
                evidence_strength=evidence_strength.value,
                case_type=case_type.value,
                keywords=keywords
            )
            imported_records.append(record.model_dump())
        except Exception as validation_err:
            logger.error(f"Row {idx} failed schema validation: {validation_err}")
            continue

    logger.info(f"Successfully validated {len(imported_records)} / {row_count} records.")
    
    if not imported_records:
        logger.error("No valid records found or validated. Aborting import.")
        sys.exit(1)
        
    # 5. Overwrite/save the formatted records
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(imported_records, f, indent=2, ensure_ascii=False)
        
    logger.info(f"✓ Saved imported dataset JSON directly to: {output_path}")
    
    # 6. Rebuild FAISS index
    if not args.skip_rebuild:
        logger.info("Triggering FAISS vector index rebuild...")
        try:
            setup_script = Path(__file__).parent / "setup_system.py"
            cmd = [sys.executable, str(setup_script), "--skip-neo4j", "--rebuild-index"]
            logger.info(f"Running command: {' '.join(cmd)}")
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info("✓ FAISS Vector Store successfully rebuilt!")
            logger.info("Setup system output summary:")
            print("\n".join(result.stdout.split("\n")[-15:]))
            
        except subprocess.CalledProcessError as err:
            logger.error(f"Failed to rebuild FAISS index: {err.stderr}")
            sys.exit(1)
            
    elapsed = time.time() - start_time
    logger.info(f"✓ Dataset Import and Reindexing complete! Total execution time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
