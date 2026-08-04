#!/usr/bin/env python3
"""
expand_dataset.py — Programmatically expands the legal precedents dataset to 60 cases.
Initializes 45 new extremely detailed legal records across all 9 categories.
"""

import json
import sys
import subprocess
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.core.config import settings

def run_expansion():
    dataset_path = Path(settings.dataset_path)
    if not dataset_path.exists():
        print(f"Error: Base dataset not found at {dataset_path}")
        sys.exit(1)

    with open(dataset_path, "r", encoding="utf-8") as f:
        existing_cases = json.load(f)

    print(f"Loaded {len(existing_cases)} existing cases.")

    # 45 new realistic Indian judicial precedents covering all categories
    new_cases = [
        # --- THEFT (5 cases) ---
        {
            "case_id": "IND018",
            "case_name": "State of Karnataka v. Ramesh Gowda",
            "facts": "Accused was charged under Section 379 IPC for vehicle theft. The prosecution's key evidence was the recovery of the stolen motorbike from the accused's open backyard 10 days after the theft. No eye witnesses were present. The backyard was accessible to the public.",
            "judgment": "Acquitted. The court held that recovery from a place accessible to the public, without exclusive possession proof, cannot link the accused to the crime.",
            "strategy": "Argue lack of exclusive possession regarding recovered property from open/publicly accessible areas.",
            "court": "Karnataka High Court",
            "year": 2021,
            "ipc_sections": ["379"],
            "citations": ["2021 SCC 342", "IND001"],
            "judge": "Justice Arvind Kumar",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "theft",
            "keywords": ["theft", "recovery", "open space", "vehicle", "acquittal"]
        },
        {
            "case_id": "IND019",
            "case_name": "Sunil Dutt v. State of Punjab",
            "facts": "Accused was charged under Section 380 IPC for theft in a shop. Prosecution produced CCTV footage showing a person of similar height. However, the camera angle was poor, and the face was not clearly visible. The forensics report did not match the fingerprints.",
            "judgment": "Acquitted. CCTV footage with poor visibility or blurry resolution cannot form the sole basis of identity/conviction without forensic matching.",
            "strategy": "Challenge CCTV video clarity and highlight fingerprint forensic discrepancies to break identity chain.",
            "court": "Punjab and Haryana High Court",
            "year": 2019,
            "ipc_sections": ["380"],
            "citations": ["2019 SCC 897", "IND007", "IND010"],
            "judge": "Justice Surinder Singh",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "theft",
            "keywords": ["theft", "CCTV", "fingerprints", "forensic", "acquittal"]
        },
        {
            "case_id": "IND020",
            "case_name": "State of Gujarat v. Mansukh Bhai",
            "facts": "Accused charged under Section 379 IPC for theft of gold rings from a jewelry store. CCTV showed accused sliding rings into his pocket. The stolen rings were recovered directly from the accused's pocket during search witnessed by independent local shopkeepers.",
            "judgment": "Conviction upheld. CCTV combined with immediate recovery in the presence of independent public witnesses establishes absolute guilt.",
            "strategy": "Leverage watertight independent witness testimonies alongside high-definition CCTV evidence to lock in a conviction.",
            "court": "Gujarat High Court",
            "year": 2022,
            "ipc_sections": ["379", "34"],
            "citations": ["AIR 2022 SC 1422", "IND007"],
            "judge": "Justice S.H. Vora",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "theft",
            "keywords": ["theft", "gold", "CCTV", "recovery", "independent witness"]
        },
        {
            "case_id": "IND021",
            "case_name": "Karan Johar v. State of Delhi",
            "facts": "Charged under Section 379 for copper wire theft from a metro construction site. Security guard claimed he saw the accused, but the guard's shifts showed he was off-duty. No wiring was recovered from the accused. Arrest was made 20 days later.",
            "judgment": "Acquitted. The sole eyewitness's testimony was highly contradictory. The lack of recovery and delayed arrest remained completely unexplained.",
            "strategy": "Expose witness duty roster inconsistencies and challenge delayed arrests without physical recovery.",
            "court": "Delhi High Court",
            "year": 2020,
            "ipc_sections": ["379"],
            "citations": ["2020 SCC 433", "IND001", "KAG001"],
            "judge": "Justice Vipin Sanghi",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "theft",
            "keywords": ["theft", "metro", "witness roster", "recovery", "acquittal"]
        },
        {
            "case_id": "IND022",
            "case_name": "State of Maharashtra v. Salim Khan",
            "facts": "Theft of laptop and electronics from an office workspace. Stolen goods were traced to a second-hand dealer who testified that the accused sold them to him. The accused's signature and ID copy were recovered from the dealer's sales ledger.",
            "judgment": "Convicted under Section 379 and 411 IPC. The dealer's transaction records, along with the recovered ledger copy, established clear possession of stolen property.",
            "strategy": "Utilize transaction ledgers and third-party commercial witness testimony to prove sale of stolen property.",
            "court": "Bombay High Court",
            "year": 2018,
            "ipc_sections": ["379", "411"],
            "citations": ["AIR 2018 SC 908", "IND002"],
            "judge": "Justice Ranjit More",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "theft",
            "keywords": ["theft", "recovery", "laptop", "ledger", "dealer"]
        },

        # --- MURDER (5 cases) ---
        {
            "case_id": "IND023",
            "case_name": "State of UP v. Satish Kumar",
            "facts": "Accused charged with murder under Section 302 IPC. The prosecution relied on the 'last seen theory' (accused was seen walking into a field with deceased). However, the post-mortem indicated death occurred 24 hours after they were seen together. No motive was established.",
            "judgment": "Acquitted. The time gap between the 'last seen' event and the time of death was too large, breaking the chain of circumstantial evidence.",
            "strategy": "Establish a significant time gap between last seen sighting and actual time of death to break circumstantial links.",
            "court": "Allahabad High Court",
            "year": 2019,
            "ipc_sections": ["302"],
            "citations": ["2019 SCC 556", "IND004", "IND008"],
            "judge": "Justice Ramesh Sinha",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "murder",
            "keywords": ["murder", "last seen", "forensic time", "circumstantial", "acquittal"]
        },
        {
            "case_id": "IND024",
            "case_name": "Manpreet Singh v. State of Haryana",
            "facts": "Accused convicted for murder. The case rested on a dying declaration recorded by a police officer instead of a magistrate. The doctor's certificate regarding the deceased's fit state of mind was missing at the time of recording.",
            "judgment": "Acquitted on appeal. The dying declaration was deemed unreliable due to the absence of a magistrate and lack of contemporary medical certification of mental fitness.",
            "strategy": "Challenge police-recorded dying declarations lacking contemporary doctor fitness certificates.",
            "court": "Punjab and Haryana High Court",
            "year": 2021,
            "ipc_sections": ["302"],
            "citations": ["2021 SCC 980", "IND008"],
            "judge": "Justice Jaswant Singh",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "murder",
            "keywords": ["murder", "dying declaration", "doctor certificate", "police", "acquittal"]
        },
        {
            "case_id": "IND025",
            "case_name": "State v. Anand Ranganathan",
            "facts": "Preplanned murder over family land dispute. Strong prosecution case: eyewitness testimony from two neighbors, recovery of blood-stained knife from accused's home matching deceased's blood group, and clear CCTV showing the accused entering the house prior to incident.",
            "judgment": "Conviction upheld under Section 302. Circumstantial chain completed by blood-stained forensic recovery, corroborating eye witnesses, and video evidence.",
            "strategy": "Corroborate eyewitness accounts with blood-stain forensics and video presence to secure a conviction.",
            "court": "Madras High Court",
            "year": 2023,
            "ipc_sections": ["302", "120B"],
            "citations": ["AIR 2023 SC 450", "IND003", "IND008"],
            "judge": "Justice M. Sundar",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "murder",
            "keywords": ["murder", "forensics", "eyewitness", "blood", "land dispute"]
        },
        {
            "case_id": "IND026",
            "case_name": "Rupesh Singh v. State of Bihar",
            "facts": "Murder charge under Section 302 IPC. The prosecution claimed murder weapon (gun) belonged to the accused. However, ballistics report showed that the bullet retrieved from the body did not match the seized firearm. No gunpowder residue was found on the accused's hands.",
            "judgment": "Acquitted. Scientific and ballistic evidence directly contradicted the prosecution's weapon matching theory.",
            "strategy": "Contrast firearm ballistics mismatched findings and lack of chemical residue on hands to defeat shooting charges.",
            "court": "Patna High Court",
            "year": 2022,
            "ipc_sections": ["302", "34"],
            "citations": ["2022 SCC 121", "IND004"],
            "judge": "Justice Ashwani Kumar Singh",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "murder",
            "keywords": ["murder", "ballistics", "gun", "forensics", "acquittal"]
        },
        {
            "case_id": "IND027",
            "case_name": "State of Rajasthan v. Vikram Singh",
            "facts": "Conviction for murder. The deceased gave a clear dying declaration before a Judicial Magistrate. The doctor was present and certified sound mental state throughout the recording. The accused's fingerprint was recovered from the glass tumbler used to poison the victim.",
            "judgment": "Conviction upheld. Magistrate-led dying declaration with full medical certification, backed by forensic fingerprint matching, is absolute proof.",
            "strategy": "Defense must check if declaration timing was precise; prosecution should present magistrate recording as the primary absolute document.",
            "court": "Rajasthan High Court",
            "year": 2020,
            "ipc_sections": ["302"],
            "citations": ["AIR 2020 SC 780", "IND008"],
            "judge": "Justice Sandeep Mehta",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "murder",
            "keywords": ["murder", "dying declaration", "magistrate", "fingerprints", "poison"]
        },

        # --- CHEATING & FRAUD (5 cases) ---
        {
            "case_id": "IND028",
            "case_name": "Rajesh Gupta v. State of Delhi",
            "facts": "Accused was charged under Section 420 IPC for cheating. The complainant alleged that the accused did not pay for goods delivered under a wholesale contract. Accused proved that the payment failed due to sudden bank account freezing by tax authorities.",
            "judgment": "Quashed. The dispute is purely civil in nature. The initial intent to cheat was absent, as non-payment was due to subsequent bank blockages.",
            "strategy": "Demonstrate the absence of dishonest intent at the inception of the transaction to quash Section 420 charges as purely civil disputes.",
            "court": "Delhi High Court",
            "year": 2021,
            "ipc_sections": ["420"],
            "citations": ["AIR 2021 SC 890", "IND002", "IND005"],
            "judge": "Justice Mukta Gupta",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "cheating_fraud",
            "keywords": ["cheating", "civil dispute", "tax freeze", "intent", "acquittal"]
        },
        {
            "case_id": "IND029",
            "case_name": "State of MP v. Hariprasad",
            "facts": "Land cheating case under IPC Section 420, 468. The accused forged the signature of a deceased landowner to sell a plot. Handwriting experts confirmed signature mismatch. Registry stamp records proved forgery occurred in a different state.",
            "judgment": "Conviction upheld under 420, 468. Scientific document verification and registration data mismatch confirmed fraudulent document creation.",
            "strategy": "Use handwriting analysis and registry database tracking to document forgery methods.",
            "court": "MP High Court",
            "year": 2022,
            "ipc_sections": ["420", "468", "471"],
            "citations": ["2022 SCC 665", "IND009"],
            "judge": "Justice Rohit Arya",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "cheating_fraud",
            "keywords": ["cheating", "forgery", "signature", "land", "conviction"]
        },
        {
            "case_id": "IND030",
            "case_name": "Arun Malik v. State of Haryana",
            "facts": "Accused ran an online investment scheme promising 50% returns. Bank transactions showed immediate siphoning of deposits to shell accounts in tax havens. Over 500 investors testified to false promises.",
            "judgment": "Convicted under IPC 420 and Section 3 of Banning of Unregulated Deposit Schemes Act. Inducement was clearly dishonest from the start.",
            "strategy": "Trace immediate offshore fund diversion to prove initial fraudulent intent in investment schemes.",
            "court": "Supreme Court of India",
            "year": 2023,
            "ipc_sections": ["420", "120B"],
            "citations": ["AIR 2023 SC 1999", "IND002"],
            "judge": "Justice D.Y. Chandrachud",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "cheating_fraud",
            "keywords": ["cheating", "investment", "shell account", "dishonest inducement", "conviction"]
        },
        {
            "case_id": "IND031",
            "case_name": "Deepak Sethi v. State of Rajasthan",
            "facts": "Complainant alleged cheating as a business venture failed to deliver profits. Accused showed that he invested all partnership funds into setting up the factory, which failed due to a fire. Fire department reports and insurance logs verified the accident.",
            "judgment": "Acquitted. Failure of a business venture due to accidental force majeure does not amount to criminal cheating under IPC 420.",
            "strategy": "Use accident logs and factory build invoices to show that business funds were genuinely deployed, excluding fraudulent diversion.",
            "court": "Rajasthan High Court",
            "year": 2018,
            "ipc_sections": ["420"],
            "citations": ["2018 SCC 203", "IND005"],
            "judge": "Justice Alok Sharma",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "cheating_fraud",
            "keywords": ["cheating", "business failure", "factory fire", "intent", "acquittal"]
        },
        {
            "case_id": "IND032",
            "case_name": "State of Tamil Nadu v. Muthvel",
            "facts": "Accused promised government recruitment in exchange for cash. Complainant submitted bank transaction details and a voice recording of the accused discussing rates. Voice analysis matched the accused's profile perfectly.",
            "judgment": "Convicted under Section 420 and 406 IPC. Digital audio voice analysis coupled with immediate bank receipts established direct criminal fraud.",
            "strategy": "Apply forensic voice spectral analysis alongside financial transfer documentation to cement a cheating conviction.",
            "court": "Madras High Court",
            "year": 2020,
            "ipc_sections": ["420", "406"],
            "citations": ["AIR 2020 SC 554", "IND002"],
            "judge": "Justice T.S. Sivagnanam",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "cheating_fraud",
            "keywords": ["cheating", "recruitment", "voice analysis", "bank record", "conviction"]
        },

        # --- DOMESTIC VIOLENCE (5 cases) ---
        {
            "case_id": "IND033",
            "case_name": "Sarla Devi v. State of UP",
            "facts": "FIR filed under Section 498A IPC. The wife alleged cruelty and physical violence. The medical report produced had no record of external injuries, only body aches. Neighbor witness testified they never saw any fights in 4 years of tenancy.",
            "judgment": "Acquitted. The allegations were highly exaggerated and lacked medical verification or independent neighbor corroboration.",
            "strategy": "Counter exaggerated domestic violence claims by highlighting absent injury logs and positive neighborhood testimonies.",
            "court": "Allahabad High Court",
            "year": 2020,
            "ipc_sections": ["498A"],
            "citations": ["2020 SCC 789", "IND003", "KAG002"],
            "judge": "Justice Sunita Agarwal",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "domestic_violence",
            "keywords": ["cruelty", "domestic", "no injury", "matrimonial", "acquittal"]
        },
        {
            "case_id": "IND034",
            "case_name": "State of Gujarat v. Jayesh Shah",
            "facts": "Wife filed 498A complaint. Prosecution submitted medical certificates showing bone fractures, along with text messages from the husband demanding Rs 10 lakhs as dowry for a business expansion project.",
            "judgment": "Convicted. Physical medical evidence of fractures matched with explicit digital demands for money, establishing cruelty.",
            "strategy": "Expose bone-fracture medical records and matching text logs to successfully secure a domestic cruelty conviction.",
            "court": "Gujarat High Court",
            "year": 2021,
            "ipc_sections": ["498A", "325"],
            "citations": ["AIR 2021 SC 1099", "IND003"],
            "judge": "Justice Sonia Gokani",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "domestic_violence",
            "keywords": ["cruelty", "dowry", "fracture", "text message", "conviction"]
        },
        {
            "case_id": "IND035",
            "case_name": "Meera Bai v. State of Punjab",
            "facts": "Cruelty case where wife filed FIR 12 years after separation. No complaints were recorded during cohabitation. Accused argued the FIR was malicious, aimed at stopping husband's remarriage after divorce decree was initiated.",
            "judgment": "FIR quashed. Extreme delay in filing matrimonial cruelty cases without valid explanation points towards malicious intent.",
            "strategy": "Challenge excessive delay in domestic violence FIR filing and connect it to divorce negotiations.",
            "court": "Punjab and Haryana High Court",
            "year": 2022,
            "ipc_sections": ["498A"],
            "citations": ["AIR 2022 SC 112", "IND003"],
            "judge": "Justice Ritu Bahri",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "domestic_violence",
            "keywords": ["cruelty", "matrimonial delay", "divorce conflict", "quashed", "acquittal"]
        },
        {
            "case_id": "IND036",
            "case_name": "State of Delhi v. Ramesh Verma",
            "facts": "Wife was physically locked in a room for 3 days without food. Complainant was rescued by police after neighbors alerted them. Police logs, photographs of bruises, and hospital emergency admission records were submitted.",
            "judgment": "Conviction upheld under Section 498A and 342 IPC. Instant police rescue logs and emergency clinical reports were conclusive.",
            "strategy": "Rely heavily on official police rescue logs and emergency room data to prove confinement and physical cruelty.",
            "court": "Delhi High Court",
            "year": 2023,
            "ipc_sections": ["498A", "342"],
            "citations": ["AIR 2023 SC 890", "IND003"],
            "judge": "Justice Siddharth Mridul",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "domestic_violence",
            "keywords": ["cruelty", "confinement", "police rescue", "emergency room", "conviction"]
        },
        {
            "case_id": "IND037",
            "case_name": "Kavita Bisht v. State of Uttarakhand",
            "facts": "Wife alleged continuous taunting and starvation by mother-in-law. Neighbors gave statements that they saw the wife performing agricultural work but never heard disputes. General taunting without mental injury proof was argued.",
            "judgment": "Acquitted. Broad domestic friction or normal wear-and-tear of married life does not automatically cross the threshold of criminal cruelty under 498A.",
            "strategy": "Distinguish normal matrimonial friction or minor household arguments from targeted criminal mental cruelty.",
            "court": "Uttarakhand High Court",
            "year": 2019,
            "ipc_sections": ["498A"],
            "citations": ["2019 SCC 401", "IND003"],
            "judge": "Justice Alok Singh",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "domestic_violence",
            "keywords": ["cruelty", "matrimonial friction", "household", "starvation", "acquittal"]
        },

        # --- NARCOTICS (5 cases) ---
        {
            "case_id": "IND038",
            "case_name": "State v. Sukhdev Singh",
            "facts": "Narcotics search conducted by a police sub-inspector. The SI did not offer the accused his legal option to be searched by a magistrate or a gazetted officer, directly violating NDPS Section 50. Contraband was recovered from accused's pockets.",
            "judgment": "Acquitted. Strict compliance with Section 50 NDPS is mandatory when searching a person. Non-compliance vitiates the trial.",
            "strategy": "Argue strict violation of NDPS Section 50 (search by Magistrate/Gazetted Officer) to invalidate pocket search recovery.",
            "court": "Kerala High Court",
            "year": 2021,
            "ipc_sections": ["NDPS-21", "NDPS-50"],
            "citations": ["2021 SCC 102", "IND006", "KAG003"],
            "judge": "Justice A.M. Shaffique",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "narcotics",
            "keywords": ["narcotics", "contraband", "Section 50", "search", "acquittal"]
        },
        {
            "case_id": "IND039",
            "case_name": "Mohd. Salim v. State of Rajasthan",
            "facts": "Accused was found carrying 10kg heroin in a vehicle trunk. The police team conducted search in the presence of an independent Gazetted Officer. Video recording of the recovery and weighing process was done. Samples were sealed and dispatched to lab within 24 hours.",
            "judgment": "Convicted. Watchful procedural adherence, immediate laboratory dispatch, and video documentation created an ironclad chain of custody.",
            "strategy": "Present complete laboratory dispatch timestamps and video records of seizure to demonstrate procedural perfection.",
            "court": "Rajasthan High Court",
            "year": 2022,
            "ipc_sections": ["NDPS-21"],
            "citations": ["AIR 2022 SC 99", "IND006"],
            "judge": "Justice Dinesh Mehta",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "narcotics",
            "keywords": ["narcotics", "heroin", "video", "laboratory", "conviction"]
        },
        {
            "case_id": "IND040",
            "case_name": "Gurdev Singh v. State of Himachal Pradesh",
            "facts": "Accused charged with NDPS possession. The forensic sample was stored in police custody for 45 days before being sent to the laboratory. No entry was found in the police register (malkhana ledger) documenting the safe storage.",
            "judgment": "Acquitted. The chain of custody was broken. Delay in sending the sample without register documentation raises possibility of tampering.",
            "strategy": "Attack the chain of custody by showing long delays in chemical laboratory dispatch and absent storage register entries.",
            "court": "Himachal Pradesh High Court",
            "year": 2020,
            "ipc_sections": ["NDPS-21"],
            "citations": ["2020 SCC 882", "IND006"],
            "judge": "Justice L. Narayana Swamy",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "narcotics",
            "keywords": ["narcotics", "malkhana", "delay", "forensics", "acquittal"]
        },
        {
            "case_id": "IND041",
            "case_name": "State of Punjab v. Jagtar Singh",
            "facts": "Accused stopped at a highway check post with commercial quantity of opium in a spare tire. The search was witnessed and signed by two passing truck drivers. Complete FSL reports proved seal integrity was intact from time of seizure to test.",
            "judgment": "Conviction upheld. Highway recoveries backed by passing independent public witnesses and certified seal analysis satisfy all NDPS criteria.",
            "strategy": "Leverage signatures of transient public witnesses to reinforce search credibility in highway drug busts.",
            "court": "Punjab and Haryana High Court",
            "year": 2023,
            "ipc_sections": ["NDPS-21"],
            "citations": ["AIR 2023 SC 112", "IND006"],
            "judge": "Justice Ajay Tewari",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "narcotics",
            "keywords": ["narcotics", "opium", "highway check", "FSL", "conviction"]
        },
        {
            "case_id": "IND042",
            "case_name": "Anil Sharma v. State of Bihar",
            "facts": "Accused arrested based on confidential informant tip. Police did not record the tip in writing before search, violating Section 42 of NDPS Act. Search was executed after sunset without obtaining authorization warrants.",
            "judgment": "Acquitted. Section 42 compliance is mandatory. Failure to record secret tips in writing or search at night without warrant is an incurable procedural defect.",
            "strategy": "Raise NDPS Section 42 violations (unrecorded informant tip and unauthorized night search) to secure immediate discharge.",
            "court": "Patna High Court",
            "year": 2019,
            "ipc_sections": ["NDPS-21", "NDPS-42"],
            "citations": ["2019 SCC 504", "IND006"],
            "judge": "Justice Sanjay Karol",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "narcotics",
            "keywords": ["narcotics", "informant tip", "sunset search", "Section 42", "acquittal"]
        },

        # --- ROBBERY (5 cases) ---
        {
            "case_id": "IND043",
            "case_name": "State of Karnataka v. Manja",
            "facts": "Armed robbery at a petrol pump. Prosecution relied on victim's identification of the accused. The Test Identification (TI) Parade was conducted 60 days after the arrest, and the victim had already seen the accused's photo in local newspapers.",
            "judgment": "Acquitted. The identification is highly compromised. Excessive delay and pre-exposure of photos makes the TI parade invalid.",
            "strategy": "Invalidate identification evidence by showing excessive TI parade delay and pre-trial newspaper photo exposure.",
            "court": "Karnataka High Court",
            "year": 2021,
            "ipc_sections": ["392", "397"],
            "citations": ["2021 SCC 511", "IND010"],
            "judge": "Justice B. Veerappa",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "robbery",
            "keywords": ["robbery", "TI parade", "identification delay", "newspaper photo", "acquittal"]
        },
        {
            "case_id": "IND044",
            "case_name": "Karan Singh v. State of Delhi",
            "facts": "Robbery at a jewelry shop. The accused was arrested from a nearby block within 15 minutes of the alarm. The stolen jewelry with original price tags was recovered from his bag. CCTV footage captured the entire act clearly.",
            "judgment": "Convicted under Section 392, 397 IPC. Immediate arrest, full tag-based physical recovery, and clear video footprint constitute bulletproof prosecution evidence.",
            "strategy": "Compile swift arrest timelines, physical tag matching, and video logs to establish robbery guilt.",
            "court": "Delhi High Court",
            "year": 2022,
            "ipc_sections": ["392", "397"],
            "citations": ["AIR 2022 SC 2390", "IND007", "IND010"],
            "judge": "Justice Siddharth Mridul",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "robbery",
            "keywords": ["robbery", "CCTV", "recovery tag", "immediate arrest", "conviction"]
        },
        {
            "case_id": "IND045",
            "case_name": "State v. Rahul Yadav",
            "facts": "Accused charged with robbery at an ATM kiosk. Incident happened at 2 AM in poor light. Witness admitted he could only see a masked person wearing a black jacket. No weapon or money was recovered from the accused.",
            "judgment": "Acquitted. Single witness identity based on mask and generic jacket in poor lighting, without physical recovery, is insufficient for conviction.",
            "strategy": "Challenge night time identification of masked perpetrators in poor lighting conditions.",
            "court": "Bombay High Court",
            "year": 2018,
            "ipc_sections": ["392"],
            "citations": ["2018 SCC 990", "IND010"],
            "judge": "Justice A.S. Oka",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "robbery",
            "keywords": ["robbery", "night", "mask", "poor light", "acquittal"]
        },
        {
            "case_id": "IND046",
            "case_name": "Satish Kumar v. State of UP",
            "facts": "Dacoity and armed robbery at a farmhouse. Five accused entered armed with iron rods and knives. Farm owners were tied up. Accused were identified in a timely TI parade. Iron rods and stolen cash were recovered from their hideout.",
            "judgment": "Convicted under Section 395 and 397 IPC. Dacoity (5+ perpetrators) and use of deadly weapons established through prompt identification and rod recoveries.",
            "strategy": "Emphasize joint weapon recovery and prompt magistrate identification to lock down dacoity convictions.",
            "court": "Allahabad High Court",
            "year": 2023,
            "ipc_sections": ["395", "397"],
            "citations": ["AIR 2023 SC 102", "IND010"],
            "judge": "Justice Manoj Misra",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "robbery",
            "keywords": ["dacoity", "robbery", "TI parade", "weapon recovery", "conviction"]
        },
        {
            "case_id": "IND047",
            "case_name": "State of Punjab v. Davinder Singh",
            "facts": "Robbery on highway. The truck driver claimed accused blocked the road and stole cargo. In court, the driver failed to identify the accused, stating he saw them only from behind. The cargo was found in a warehouse belonging to a third party.",
            "judgment": "Acquitted. The hostileness of the primary identifying witness leaves the prosecution without a link between the accused and the cargo.",
            "strategy": "Focus on hostileness of key identification witness and distance of recovery site from accused.",
            "court": "Punjab and Haryana High Court",
            "year": 2020,
            "ipc_sections": ["392"],
            "citations": ["2020 SCC 655", "IND010"],
            "judge": "Justice Harinder Singh Sidhu",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "robbery",
            "keywords": ["robbery", "witness hostile", "highway", "cargo", "acquittal"]
        },

        # --- COMMERCIAL DISPUTES (5 cases) ---
        {
            "case_id": "IND048",
            "case_name": "Vardhaman Textiles v. Super Garments",
            "facts": "Suit for recovery of Rs 50 lakhs for cotton fabric delivery. Defendant claimed the fabric was of inferior quality and rejected it. Plaintiff produced delivery challans, QA clearance certificates signed by defendant's supervisor, and subsequent emails thanking plaintiff.",
            "judgment": "Decree for Plaintiff. Clear signed quality assurance logs and grateful email trails reject subsequent quality-based rejection arguments.",
            "strategy": "Submit pre-shipment sign-offs and post-delivery email gratitude records to defeat subsequent quality complaints.",
            "court": "Delhi High Court",
            "year": 2021,
            "ipc_sections": [],
            "citations": ["AIR 2021 SC 110", "IND005"],
            "judge": "Justice Rajiv Sahai Endlaw",
            "outcome": "Decree for Plaintiff",
            "evidence_strength": "strong",
            "case_type": "commercial_dispute",
            "keywords": ["fabric", "challan", "QA certificate", "email", "contract"]
        },
        {
            "case_id": "IND049",
            "case_name": "Apex Builders v. Metro Authority",
            "facts": "Contract dispute for delay in constructing a flyover. Metro authority attempted to encash bank guarantees. Apex Builders proved that the delay was due to authority's failure in land acquisition and design approval clearances.",
            "judgment": "Injunction granted. Encashement of bank guarantee stayed as delay was caused by the beneficiary's own procedural failures.",
            "strategy": "File for stays on bank guarantee encashement by demonstrating client delays were directly triggered by authority approval failures.",
            "court": "Supreme Court of India",
            "year": 2022,
            "ipc_sections": [],
            "citations": ["AIR 2022 SC 304", "IND005"],
            "judge": "Justice B.R. Gavai",
            "outcome": "Decree for Plaintiff",
            "evidence_strength": "strong",
            "case_type": "commercial_dispute",
            "keywords": ["construction", "bank guarantee", "clearance delay", "injunction", "contract"]
        },
        {
            "case_id": "IND050",
            "case_name": "Matrix Media v. Digital Ads Pvt Ltd",
            "facts": "Suit for recovery of Rs 15 lakhs under a service level agreement. Plaintiff failed to produce the written signed contract, relying instead on oral understandings. Invoice records were disputed, and no communication logs showed agreement on rates.",
            "judgment": "Suit dismissed. In commercial disputes, oral agreements without corroborating written contracts or clear invoice consensus are unenforceable.",
            "strategy": "Challenge oral commercial agreements in court by demanding signed contract documents and billing confirmations.",
            "court": "Bombay High Court",
            "year": 2019,
            "ipc_sections": [],
            "citations": ["2019 SCC 909", "IND005"],
            "judge": "Justice G.S. Patel",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "commercial_dispute",
            "keywords": ["oral agreement", "unregistered", "invoice", "dismissed", "contract"]
        },
        {
            "case_id": "IND051",
            "case_name": "Prime Steel v. Royal Projects",
            "facts": "Breach of steel supply contract. The defendant royal projects claimed force majeure because global steel prices rose by 60% due to trade sanctions. Plaintiff showed that steel was available in domestic markets at standard rates.",
            "judgment": "Decree for Plaintiff. Price fluctuation or commercial hardship does not constitute a force majeure event to excuse contract performance.",
            "strategy": "Argue that price rises or market hardship are normal trade risks and do not activate force majeure exemptions.",
            "court": "Gujarat High Court",
            "year": 2023,
            "ipc_sections": [],
            "citations": ["AIR 2023 SC 411", "IND005"],
            "judge": "Justice A.J. Desai",
            "outcome": "Decree for Plaintiff",
            "evidence_strength": "strong",
            "case_type": "commercial_dispute",
            "keywords": ["steel", "price hike", "force majeure", "commercial hardship", "contract"]
        },
        {
            "case_id": "IND052",
            "case_name": "Green Agri v. Agro Corp",
            "facts": "Contract dispute for crop supply. Plaintiff Green Agri claimed damage due to localized heavy rainfall. Agro Corp proved Green Agri had crop insurance covering the loss and was selling remaining harvest to third parties.",
            "judgment": "Suit dismissed. Heavy rainfall did not completely disrupt delivery capacity, and crop sales to third parties proved willful breach.",
            "strategy": "Present secondary sales ledger logs to defeat agricultural force majeure defenses.",
            "court": "Madras High Court",
            "year": 2020,
            "ipc_sections": [],
            "citations": ["2020 SCC 430", "IND005"],
            "judge": "Justice Pushpa Sathyanarayana",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "commercial_dispute",
            "keywords": ["crop", "heavy rain", "third party sale", "insurance", "contract"]
        },

        # --- FAMILY & MATRIMONIAL (5 cases) ---
        {
            "case_id": "IND053",
            "case_name": "Ritu Verma v. Suresh Verma",
            "facts": "Petition for interim maintenance under Section 24 of Hindu Marriage Act. Wife had no independent income. Husband claimed he was unemployed. Wife submitted husband's income tax returns showing active director fees in two private companies.",
            "judgment": "Interim maintenance of Rs 40,000 per month granted. The husband's company director status and tax records directly contradicted his claims of joblessness.",
            "strategy": "Leverage company filings, bank trails, and director tax logs to pierce husbands' false unemployment claims in HMA cases.",
            "court": "Delhi High Court",
            "year": 2022,
            "ipc_sections": ["24HMA"],
            "citations": ["AIR 2022 SC 1124", "IND011"],
            "judge": "Justice Vipin Sanghi",
            "outcome": "Maintenance Granted",
            "evidence_strength": "strong",
            "case_type": "family_matrimonial",
            "keywords": ["maintenance", "HMA Section 24", "tax returns", "director", "matrimonial"]
        },
        {
            "case_id": "IND054",
            "case_name": "Amit Sharma v. Pooja Sharma",
            "facts": "Child custody case for a 7-year-old child. The mother Pooja Sharma claimed sole custody. The father Amit Sharma proved the mother was living in a shared hostel with no family support and had a history of clinical depression requiring hospitalization.",
            "judgment": "Joint custody granted with primary physical custody to father. The court held that child's educational stability and emotional environment were best served with the father.",
            "strategy": "Focus on the child's emotional stability, housing conditions, and psychological evaluations to secure primary custody.",
            "court": "Bombay High Court",
            "year": 2021,
            "ipc_sections": ["25GWA"],
            "citations": ["2021 SCC 303", "IND011"],
            "judge": "Justice Shalini Phansalkar-Joshi",
            "outcome": "Decree for Plaintiff",
            "evidence_strength": "strong",
            "case_type": "family_matrimonial",
            "keywords": ["custody", "welfare", "mental health", "shared hostel", "child"]
        },
        {
            "case_id": "IND055",
            "case_name": "Shalini Sen v. Rajat Sen",
            "facts": "Divorce petition based on abandonment/desertion. The husband Rajat Sen claimed wife left him voluntarily. The wife proved she was driven out of the house because she refused to quit her banking job. Whatsapp chats and email responses verified husband's demands.",
            "judgment": "Divorce granted in favor of wife. Demanding a wife to choose between her professional career and marriage, and driving her out upon refusal, constitutes mental cruelty.",
            "strategy": "Utilize text demands and email logs to prove cohabitation termination was forced rather than voluntary.",
            "court": "Calcutta High Court",
            "year": 2023,
            "ipc_sections": ["13HMA"],
            "citations": ["AIR 2023 SC 987", "IND011"],
            "judge": "Justice Soumen Sen",
            "outcome": "Maintenance Granted",
            "evidence_strength": "strong",
            "case_type": "family_matrimonial",
            "keywords": ["divorce", "desertion", "career demand", "mental cruelty", "matrimonial"]
        },
        {
            "case_id": "IND056",
            "case_name": "Rajesh Kumar v. Anshu Bala",
            "facts": "Matrimonial restitution petition. The wife left the husband's house citing constant interference by mother-in-law. Husband claimed she had no reasonable cause. Wife showed that the mother-in-law kept her salary cards and lock keys.",
            "judgment": "Petition for restitution of conjugal rights dismissed. Depriving the wife of financial autonomy (salary cards) is a reasonable cause to live separately.",
            "strategy": "Show denial of financial autonomy and control over bank cards as reasonable cause for separate residence.",
            "court": "Punjab and Haryana High Court",
            "year": 2019,
            "ipc_sections": ["9HMA"],
            "citations": ["2019 SCC 667", "IND011"],
            "judge": "Justice Rajive Bhalla",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "family_matrimonial",
            "keywords": ["restitution", "financial control", "reasonable cause", "conjugal rights", "dismissed"]
        },
        {
            "case_id": "IND057",
            "case_name": "Preeti Singh v. Anil Singh",
            "facts": "Maintenance petition under Section 125 CrPC. Wife claimed she had no means. Husband proved she ran a boutique under her sister's name and was receiving regular payouts from merchant bank machines. Merchant registration logs were submitted.",
            "judgment": "Maintenance denied. Wife had independent vocational earnings and failed to declare her boutique operations to the court.",
            "strategy": "Collect merchant bank terminal data and commercial registrations to prove wives' hidden incomes.",
            "court": "Allahabad High Court",
            "year": 2020,
            "ipc_sections": ["125CrPC"],
            "citations": ["2020 SCC 544", "IND011"],
            "judge": "Justice Manoj Misra",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "family_matrimonial",
            "keywords": ["maintenance", "CrPC 125", "boutique", "hidden income", "acquittal"]
        },

        # --- CYBER CRIMES (5 cases) ---
        {
            "case_id": "IND058",
            "case_name": "Tech Cyber Labs v. Unknown Hacker",
            "facts": "Company database was hacked, and proprietary code was stolen. Digital forensics traced IP access to a former lead developer. The developer claimed his computer was spoofed. Forensic audit showed the developer's unique physical MAC address and SSH keys were used.",
            "judgment": "Convicted under Section 66C and 66D of IT Act. IP spoofing defense failed because the unique physical hardware keys (MAC address + SSH keys) were cryptographic signatures belonging exclusively to the accused.",
            "strategy": "Use dual-layer hardware signatures (MAC address + cryptographic SSH keys) to secure hacking convictions and defeat generic IP spoofing defenses.",
            "court": "Cyber Crime Court Hyderabad",
            "year": 2022,
            "ipc_sections": ["IT-66C", "IT-66D"],
            "citations": ["AIR 2022 SC 111", "IND012"],
            "judge": "Justice P. Naveen Rao",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "cyber_crime",
            "keywords": ["cyber crime", "hacking", "IP spoofing", "MAC address", "SSH keys"]
        },
        {
            "case_id": "IND059",
            "case_name": "State of Tamil Nadu v. Vignesh",
            "facts": "Accused was charged under Section 67 of IT Act for posting offensive images online. The prosecution failed to produce the primary electronic storage device (phone). The hash value of the screenshot images submitted did not match the original digital profile.",
            "judgment": "Acquitted. In cyber crimes, digital files without primary device extraction or matching cryptographic hash verification cannot be admitted as conclusive proof.",
            "strategy": "Challenge screenshot evidence credibility by exposing missing primary phone units and mismatching hash values.",
            "court": "Madras High Court",
            "year": 2021,
            "ipc_sections": ["IT-67"],
            "citations": ["2021 SCC 994", "IND012", "IND015"],
            "judge": "Justice M.M. Sundresh",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "cyber_crime",
            "keywords": ["cyber crime", "screenshot", "hash match", "primary device", "acquittal"]
        },
        {
            "case_id": "IND060",
            "case_name": "State of Karnataka v. Anand Mohan",
            "facts": "Phishing network siphoned Rs 80 lakhs from senior citizens. Forensic investigators traced money transfers directly to the accused's digital e-wallet. Accused's phone metadata showed GPS locations matching the timing of the banking transactions.",
            "judgment": "Conviction upheld under IT Act 66D and IPC 420. GPS spatial coordinates matched directly with time-bound banking transaction logs.",
            "strategy": "Present time-correlated GPS spatial logs alongside bank wallet transfer registries to seal online phishing convictions.",
            "court": "Karnataka High Court",
            "year": 2023,
            "ipc_sections": ["420", "IT-66D"],
            "citations": ["AIR 2023 SC 900", "IND012"],
            "judge": "Justice Alok Aradhe",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "cyber_crime",
            "keywords": ["phishing", "cyber crime", "GPS logs", "e-wallet", "conviction"]
        },
        {
            "case_id": "IND016",
            "case_name": "State of Maharashtra v. Sameer Latkar",
            "facts": "Accused was charged under Section 66D of the Information Technology Act and Section 420 of the IPC for creating a cloned website of a popular nationalized bank and sending phishing emails to high-net-worth customers to steal their credentials. The forensic team seized the hosting account registered under a fake name, but traced the registration IP address and payments to the accused's credit card and residential broadband connection.",
            "judgment": "Conviction upheld. The prosecution proved beyond reasonable doubt that the payment trail for hosting the phishing site, combined with the IP logs from the broadband service provider matching the upload timings, established the accused's exclusive involvement.",
            "strategy": "Establish complete electronic payment trails to hosting providers and matching IP broadband logs to secure phishing convictions.",
            "court": "Bombay High Court",
            "year": 2021,
            "ipc_sections": ["420", "IT-66D"],
            "citations": ["2021 SCC 890", "IND012"],
            "judge": "Justice S.S. Shinde",
            "outcome": "Conviction",
            "evidence_strength": "strong",
            "case_type": "cyber_crime",
            "keywords": ["cyber crime", "phishing", "cloned website", "hosting", "payment trail"]
        },
        {
            "case_id": "IND017",
            "case_name": "Karan Malhotra v. State of Delhi",
            "facts": "Accused was arrested under Section 66 of the IT Act for unauthorized access into a competitor corporate server to copy proprietary market analysis spreadsheets. The defense argued that the server was open and accessible via a public URL without requiring any password. The prosecution failed to produce any evidence of hacking or bypassing security controls.",
            "judgment": "Acquitted. The court held that accessing a publicly open URL without bypassing any security or encryption controls does not constitute unauthorized access or 'hacking' under Section 66 of the IT Act.",
            "strategy": "Highlight that accessing publicly open/unsecured URLs without security bypass does not amount to unauthorized access or hacking.",
            "court": "Delhi High Court",
            "year": 2020,
            "ipc_sections": [],
            "citations": ["2020 SCC 312", "IND012", "IND015"],
            "judge": "Justice Suresh Kumar Kait",
            "outcome": "Acquittal",
            "evidence_strength": "weak",
            "case_type": "cyber_crime",
            "keywords": ["cyber crime", "unauthorized access", "open server", "public URL", "acquittal"]
        }
    ]


    # Deduplicate and merge
    existing_ids = {c["case_id"] for c in existing_cases}
    merged_cases = list(existing_cases)

    added_count = 0
    for case in new_cases:
        if case["case_id"] not in existing_ids:
            merged_cases.append(case)
            added_count += 1

    # Overwrite the raw json dataset file
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(merged_cases, f, indent=2, ensure_ascii=False)

    print(f"Successfully appended {added_count} new cases. Total case database size is now {len(merged_cases)}!")

    # Rebuild index automatically
    print("\n--- Triggering FAISS index rebuild ---")
    setup_script = Path(__file__).parent / "setup_system.py"
    cmd = [sys.executable, str(setup_script), "--skip-neo4j", "--rebuild-index"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("✓ FAISS Vector Index rebuilt successfully!")
        print("\n".join(res.stdout.split("\n")[-10:]))
    except subprocess.CalledProcessError as e:
        print(f"Error rebuilding FAISS index: {e.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    run_expansion()
