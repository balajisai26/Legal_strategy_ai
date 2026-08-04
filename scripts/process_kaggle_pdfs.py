#!/usr/bin/env python3
"""
process_kaggle_pdfs.py — Programmatically unzips, parses, and preprocesses PDF judgments
from legal-dataset-sc-judgments-india-19502024.zip.
"""

import sys
import os
import re
import json
import zipfile
from pathlib import Path
from typing import List, Dict, Any

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from pypdf import PdfReader
from backend.core.models import LegalCaseRecord, CaseType, EvidenceStrength, Outcome
from backend.citation.citation_parser import CitationExtractor

# Initialize CitationExtractor
citation_extractor = CitationExtractor()

def clean_case_name(filename: str) -> str:
    """Clean filename into a readable case name."""
    # Extract basename without path
    name = Path(filename).stem
    # Remove suffix like '_on_12_May_2024_1' or similar
    name = re.sub(r'_on_\d+_\w+_\d+.*$', '', name, flags=re.IGNORECASE)
    # Replace underscores with spaces
    name = name.replace("_", " ")
    # Replace ' vs ' or ' v ' with ' v. '
    name = re.sub(r'\s+vs\s+', ' v. ', name, flags=re.IGNORECASE)
    name = re.sub(r'\s+v\s+', ' v. ', name, flags=re.IGNORECASE)
    return name.strip()

def infer_case_type(text: str) -> CaseType:
    """Infer case type from facts text keywords."""
    text_lower = text.lower()
    if any(k in text_lower for k in ["theft", "stole", "robbed", "robbery", "stolen", "burglary", "378", "379", "380", "411"]):
        return CaseType.theft
    elif any(k in text_lower for k in ["murder", "killed", "homicide", "killing", "death", "302", "304", "120b"]):
        return CaseType.murder
    elif any(k in text_lower for k in ["cheat", "cheating", "fraud", "forge", "forgery", "420", "deceive", "breach of trust", "406", "468"]):
        return CaseType.cheating_fraud
    elif any(k in text_lower for k in ["dowry", "cruelty", "matrimonial", "domestic violence", "498a", "husband", "wife", "nuptial"]):
        return CaseType.domestic_violence
    elif any(k in text_lower for k in ["narcotics", "drug", "drugs", "ndps", "contraband", "heroin", "ganja", "cannabis", "commercial quantity"]):
        return CaseType.narcotics
    elif any(k in text_lower for k in ["dacoity", "loot", "armed robbery", "392", "395", "397"]):
        return CaseType.robbery
    elif any(k in text_lower for k in ["commercial", "contract", "breach", "business", "company", "invoice", "arbitration", "specific performance"]):
        return CaseType.commercial_dispute
    elif any(k in text_lower for k in ["cyber", "hacking", "hacked", "ip spoofing", "online fraud", "phishing", "it act", "66d", "67"]):
        return CaseType.cyber_crime
    elif any(k in text_lower for k in ["divorce", "maintenance", "marriage", "custody", "alimony", "guardianship"]):
        return CaseType.family_matrimonial
    return CaseType.other

def infer_evidence_strength(text: str) -> EvidenceStrength:
    """Infer evidence strength based on standard prosecution vulnerabilities in legal facts."""
    text_lower = text.lower()
    weak_signals = ["no recovery", "sole witness", "single witness", "uncorroborated", "circumstantial", "procedural violation", "delayed", "poor lighting", "hostile witness"]
    strong_signals = ["cctv", "forensic", "dna", "fingerprint", "recovery made", "recovered", "whatsapp chats", "bank statements", "confession", "eyewitness"]
    
    weak_count = sum(1 for s in weak_signals if s in text_lower)
    strong_count = sum(1 for s in strong_signals if s in text_lower)
    
    if weak_count > strong_count:
        return EvidenceStrength.weak
    elif strong_count > weak_count:
        return EvidenceStrength.strong
    return EvidenceStrength.moderate

def infer_outcome(text: str) -> Outcome:
    """Infer case outcome from text analysis."""
    text_lower = text.lower()
    
    # We look for indicators of victory for the appellant / accused
    victory_keywords = [
        "acquitted", "acquittal", "quashed", "set aside", "discharged", 
        "appeal allowed", "conviction set aside", "not guilty", "released", 
        "suit decreed", "petition allowed"
    ]
    defeat_keywords = [
        "dismissed", "rejected", "upheld", "convicted", "conviction", 
        "guilty", "sentenced", "imprisonment", "appeal dismissed"
    ]
    
    # Score the text based on proximity to the end of the text
    # In Supreme Court judgments, the final verdict is usually in the last 15% of the text.
    end_portion = text_lower[-int(len(text_lower)*0.20):] if len(text_lower) > 5000 else text_lower
    
    victory_score = sum(3 if k in end_portion else (1 if k in text_lower else 0) for k in victory_keywords)
    defeat_score = sum(3 if k in end_portion else (1 if k in text_lower else 0) for k in defeat_keywords)
    
    if victory_score > defeat_score:
        return Outcome.acquittal
    elif defeat_score > victory_score:
        return Outcome.conviction
    return Outcome.other

def generate_legal_strategy(facts: str, case_type: CaseType, outcome: Outcome) -> str:
    """Dynamically generate a high-quality, rule-based legal strategy if missing."""
    facts_lower = facts.lower()
    
    if case_type == CaseType.theft:
        if "recovery" in facts_lower or "recovered" in facts_lower:
            return "Challenge authenticity/chain of custody of recovered items; audit witness credibility and examine independent recovery witnesses."
        return "Challenge evidentiary reliability due to lack of recovery evidence and sole witness testimony without independent corroboration."
        
    elif case_type == CaseType.murder:
        if "circumstantial" in facts_lower or "last seen" in facts_lower:
            return "Break circumstantial evidence chain by proving last-seen theory is incomplete; challenge motive and demand forensic corroboration of time of death."
        return "Challenge the credibility of eyewitness accounts, highlight inter-se contradictions in testimonies, and push for validation of medical reports."
        
    elif case_type == CaseType.cheating_fraud:
        return "Establish presence or lack of dishonest intent at the inception of transactions; distinguish civil breach of contract from criminal fraud (IPC 420)."
        
    elif case_type == CaseType.domestic_violence:
        return "Establish lack of physical or mental corroborating evidence; build case chronology to counter exaggerated or vague matrimonial allegations under IPC 498A."
        
    elif case_type == CaseType.narcotics:
        return "Challenge strict procedural compliance under NDPS Section 50 (search options) and attack chain of custody through delayed laboratory submissions."
        
    elif case_type == CaseType.commercial_dispute:
        return "Establish lack of contract performance obligations or construct force majeure defense; utilize contemporaneous correspondence to prove commercial intent."
        
    elif case_type == CaseType.cyber_crime:
        return "Audit device fingerprints and metadata; challenge IP attribution by arguing possibility of IP spoofing or shared/compromised local networks."
        
    # General fallback based on outcome
    if outcome == Outcome.acquittal:
        return "Leverage weak prosecution evidence, highlighting lack of corroboration, absence of independent witnesses, and critical procedural lapses."
    return "Consolidate precedent-based rulings matching the facts, and request mitigation or discharge based on lack of criminal intent."

def extract_keywords(text: str, case_type: str) -> List[str]:
    """Extract keywords from text."""
    words = text.lower().split()
    stopwords = {"about", "there", "their", "under", "which", "after", "before", "these", "those", "accused", "complainant", "appellant", "respondent", "court", "judgment"}
    candidates = []
    for w in words:
        cleaned = ''.join(c for c in w if c.isalnum())
        if len(cleaned) > 5 and cleaned not in stopwords:
            candidates.append(cleaned)
            
    freq = {}
    for c in candidates:
        freq[c] = freq.get(c, 0) + 1
    sorted_keywords = sorted(freq.keys(), key=lambda x: freq[x], reverse=True)[:6]
    
    if case_type not in sorted_keywords:
        sorted_keywords.insert(0, case_type)
    return sorted_keywords[:5]

def main():
    zip_path = Path("legal-dataset-sc-judgments-india-19502024.zip")
    if not zip_path.exists():
        logger.error(f"Kaggle zip file not found at: {zip_path.absolute()}")
        sys.exit(1)
        
    logger.info("Opening Kaggle judgments zip archive...")
    
    target_years = list(range(1985, 2025))
    years_to_files = {year: [] for year in target_years}
    
    # 1. Open the zip and scan files
    with zipfile.ZipFile(zip_path, 'r') as z:
        all_files = z.namelist()
        for f in all_files:
            if f.lower().endswith('.pdf'):
                # Search for a 4-digit year folder in the path
                match = re.search(r'/(\d{4})/', f)
                if match:
                    y = int(match.group(1))
                    if y in years_to_files:
                        years_to_files[y].append(f)
                        
        # Select 2 files from each target year to represent 40 years of jurisprudence
        selected_files = []
        files_per_year = 2
        for year in target_years:
            files_for_year = years_to_files[year]
            if not files_for_year:
                logger.warning(f"No PDFs found in zip for year {year}")
                continue
            selected_files.extend([(year, f) for f in files_for_year[:files_per_year]])
            
        total_target = len(selected_files)
        logger.info(f"Selected {total_target} PDF judgments representing 40 years (1985-2024, {files_per_year} per year) for processing.")
        
        extracted_records = []
        temp_dir = Path("data/temp_extracted")
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        for idx, (year, pdf_path_in_zip) in enumerate(selected_files):
            logger.info(f"[{idx+1}/{total_target}] Extracting and parsing {pdf_path_in_zip} (Year: {year})...")
            
            try:
                # Extract file to temp folder
                temp_file_path = temp_dir / Path(pdf_path_in_zip).name
                with open(temp_file_path, "wb") as f_out:
                    f_out.write(z.read(pdf_path_in_zip))
                    
                # Read PDF using pypdf
                reader = PdfReader(temp_file_path)
                full_text = ""
                for page in reader.pages:
                    text_content = page.extract_text()
                    if text_content:
                        full_text += text_content + "\n"
                        
                # Clean up temp file immediately
                if temp_file_path.exists():
                    os.remove(temp_file_path)
                    
                full_text = full_text.strip()
                
                # Validation check on text length
                if len(full_text) < 1500:
                    logger.warning(f"Extracted text too short ({len(full_text)} chars) for {pdf_path_in_zip}. Skipping.")
                    continue
                    
                # 2. Preprocess & Partition into Facts vs Judgment
                facts_split_idx = min(4000, len(full_text) // 3)
                facts_text = full_text[:facts_split_idx].strip()
                judgment_text = full_text[facts_split_idx:].strip()
                
                # Inferences
                case_type = infer_case_type(full_text)
                evidence_strength = infer_evidence_strength(full_text)
                outcome = infer_outcome(full_text)
                
                # Generate Strategy
                strategy = generate_legal_strategy(facts_text, case_type, outcome)
                
                # Keywords
                keywords = extract_keywords(facts_text, case_type.value)
                
                # Extract IPC sections & Citations using the system extractor
                ipc_sections = citation_extractor.extract_ipc_sections(full_text[:6000]) # search first 6000 chars for efficiency
                citations = citation_extractor.extract_flat(full_text)
                
                case_name = clean_case_name(pdf_path_in_zip)
                case_id = f"KAG{str(len(extracted_records) + 1).zfill(3)}"
                
                # 3. Build data model
                record = LegalCaseRecord(
                    case_id=case_id,
                    case_name=case_name,
                    facts=facts_text,
                    judgment=judgment_text[:10000],  # Keep judgment summary reasonable in JSON size
                    strategy=strategy,
                    court="Supreme Court of India",
                    year=year,
                    ipc_sections=ipc_sections[:5],  # Limit to top 5
                    citations=citations[:5],        # Limit to top 5
                    judge="Hon'ble Justice",
                    outcome=outcome.value,
                    evidence_strength=evidence_strength.value,
                    case_type=case_type.value,
                    keywords=keywords
                )
                
                extracted_records.append(record.model_dump())
                logger.info(f"✓ Processed: {case_name} ({year}) | Type: {case_type.value} | Outcome: {outcome.value}")
                
            except Exception as e:
                logger.error(f"Error processing {pdf_path_in_zip}: {e}")
                continue
                
        # Clean up temp dir
        if temp_dir.exists():
            try:
                temp_dir.rmdir()
            except Exception:
                pass
            
        logger.info(f"Successfully compiled {len(extracted_records)} Kaggle records spanning 40 years.")
        
        # 4. Merge into existing dataset
        dataset_path = Path("data/raw/indian_legal_dataset.json")
        if not dataset_path.exists():
            logger.error(f"Base dataset not found at: {dataset_path.absolute()}")
            sys.exit(1)
            
        with open(dataset_path, "r", encoding="utf-8") as f:
            base_dataset = json.load(f)
            
        logger.info(f"Loaded existing dataset with {len(base_dataset)} cases.")
        
        # Filter existing Kaggle imports to avoid duplicates
        base_dataset = [r for r in base_dataset if not r["case_id"].startswith("KAG")]
        
        # Append our new Kaggle cases
        for idx, rec in enumerate(extracted_records):
            new_id = f"KAG{str(idx + 1).zfill(3)}"
            rec["case_id"] = new_id
            base_dataset.append(rec)
            
        # Save merged dataset
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(base_dataset, f, indent=2, ensure_ascii=False)
            
        logger.info(f"✓ Saved updated dataset to {dataset_path}. Total cases now: {len(base_dataset)}")

if __name__ == "__main__":
    main()
