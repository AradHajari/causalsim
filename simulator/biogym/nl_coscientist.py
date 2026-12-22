"""Natural-Language Co-Scientist Command Router (inspired by Recursion LOWE & Stanford Biomni).

Deterministically parses plain-English biologist instructions into live executable BioGym OS
API actions & target UI tabs — zero hallucination, instant latency, 100% transparent routing!

Examples:
  - "Find drugs for Alzheimer's with BBB penetration" -> Tab 2 (Pan-Disease Lab: ALZHEIMERS, BBB=True)
  - "Design a novel low-hERG TYK2 inhibitor sparing JAK2" -> Tab 4 (ChemRL-Gym: target=TYK2, avoid=[JAK2])
  - "Simulate 28-day sequential Daraxonrasib + Everolimus + Defactinib in PAAD" -> Tab 3 (PK-PD Timeline)
  - "Rescue Adagrasib in LUAD with autonomous agent" -> Tab 1 (Autonomous Agent: LUAD, Adagrasib)
  - "Run CRISPR resistance scan for Inavolisib in BRCA" -> Tab 6 (Virtual CRISPR: BRCA, Inavolisib)
  - "Check ADMET and hERG toxicity of COc1cc2..." -> Tab 4 (ADMET-Gym 23-endpoint profiler)
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from simulator.biogym.chem_generator import TARGET_SEED_LIBRARY
from simulator.biogym.pandisease_engine import DISEASE_PRESETS

COHORT_KEYWORDS = {
    "PAAD": ["paad", "pancreatic", "pdac", "pancreas"],
    "LUAD": ["luad", "lung", "nsclc"],
    "BRCA": ["brca", "breast", "her2"],
    "COADREAD": ["coadread", "colorectal", "colon", "crc"],
    "OV": ["ovarian", " ov "],
    "UCEC": ["ucec", "endometrial", "uterine"],
    "GBM": ["gbm", "glioblastoma", "brain tumor"],
    "SKCM": ["skcm", "melanoma", "skin"],
}

DISEASE_KEYWORDS = {
    "IPF": ["ipf", "pulmonary fibrosis", "lung fibrosis", "fibrosis"],
    "ALZHEIMERS": ["alzheimer", "dementia", "tau", "amyloid", "neuroinflammation"],
    "PARKINSONS": ["parkinson", "lrrk2", "dopamin"],
    "MASH": ["mash", "nash", "fatty liver", "masld", "liver fibrosis", "steato"],
    "RHEUMATOID_ARTHRITIS": ["rheumatoid", "arthritis", "autoimmune"],
    "IBD": ["ibd", "ulcerative colitis", "colitis", "crohn", "bowel"],
    "HEART_FAILURE": ["heart failure", "hfpef", "cardiac", "cardiovascular"],
    "T2D_OBESITY": ["diabetes", "t2d", "obesity", "metabolic", "glp1"],
    "CYTOKINE_STORM": ["sepsis", "cytokine storm", "hyper-inflammatory"],
    "ANTIVIRAL_HOST": ["antiviral", "virus", "viral", "covid", "influenza", "pandemic"],
}

KNOWN_DRUGS = [
    "Daraxonrasib", "Adagrasib", "Sotorasib", "MRTX1133", "Everolimus", "Inavolisib",
    "Alpelisib", "Capivasertib", "Trametinib", "Osimertinib", "Erlotinib", "Gefitinib",
    "Palbociclib", "Defactinib", "RMC-4630", "Gedatolisib", "Sapanisertib", "Avutometinib",
    "Vemurafenib", "Encorafenib", "Dabrafenib", "Cetuximab", "Venetoclax", "Navitoclax",
    "Olaparib", "Talazoparib", "Linsitinib", "Dasatinib", "Ruxolitinib", "BI-3406",
]


def route_natural_language_command(query: str) -> Dict[str, Any]:
    """Translate a biologist's natural-language prompt into a structured tab + action + parameters."""
    q = str(query or "").strip()
    ql = f" {q.lower()} "

    # Detect SMILES token if pasted
    smi_match = None
    for tok in q.split():
        tc = tok.strip(",.;:'\"()")
        if len(tc) >= 10 and any(ch in tc for ch in "()=#[]") and sum(c.isalpha() for c in tc) >= 4:
            if not tc.startswith("http"):
                smi_match = tc
                break

    # Detect oncology cohort
    cohort = "PAAD"
    for coh, kws in COHORT_KEYWORDS.items():
        if any(kw in ql for kw in kws):
            cohort = coh
            break

    # Detect drugs mentioned
    drugs_found = [d for d in KNOWN_DRUGS if d.lower() in ql]

    # Detect target gene (for de novo design)
    target_found = None
    avoid_found: List[str] = []
    tokens_up = re.findall(r"\b[A-Z0-9]{2,8}\b", q.upper())
    spare_m = re.search(r"(?:sparing|avoid|selective over|vs)\s+([A-Za-z0-9, ]{2,20})", q, flags=re.I)
    if spare_m:
        for tg in re.findall(r"\b[A-Z0-9]{2,8}\b", spare_m.group(1).upper()):
            if tg in TARGET_SEED_LIBRARY or tg in ("JAK2", "JAK3", "ERBB2", "PIK3CB", "ROCK1", "AURKA"):
                avoid_found.append(tg)
    for tok in tokens_up:
        if tok in TARGET_SEED_LIBRARY and tok not in avoid_found:
            target_found = tok
            break

    req_bbb = any(k in ql for k in ("bbb", "brain", "cns", "alzheimer", "parkinson", "gbm"))

    # 1. Explicit De Novo Molecule Generation / Lead Opt
    if any(k in ql for k in ("design", "generate", "de novo", "optimize molecule", "scaffold hop", "lead opt", "invent", "make a drug", "new inhibitor")):
        tg = target_found or ("GSK3B" if "alzheimer" in ql else ("ROCK2" if "fibrosis" in ql or "ipf" in ql else ("TYK2" if "autoimmune" in ql else "EGFR")))
        mode = "scaffold_hop" if "hop" in ql or "novel scaffold" in ql else "lead_opt"
        return {
            "intent": "denovo_design",
            "tab": "chem",
            "endpoint": "/v1/biogym/denovo_optimize",
            "params": {
                "target_gene": tg,
                "seed_smiles": smi_match,
                "avoid_targets": avoid_found,
                "require_bbb": req_bbb,
                "novelty_mode": mode,
                "n_generations": 5,
            },
            "explanation": f"Routing to ChemRL-Gym De Novo Studio: optimizing a PAINS-free, low-hERG/DILI {tg} inhibitor"
                           + (f" sparing {', '.join(avoid_found)}" if avoid_found else "")
                           + (" with CNS BBB+ penetration" if req_bbb else "") + ".",
        }

    # 2. Explicit ADMET / Tox profiling of a SMILES
    if smi_match and any(k in ql for k in ("admet", "tox", "herg", "dili", "ames", "cyp", "bbb", "profile", "score", "check")):
        return {
            "intent": "admet_profile",
            "tab": "chem",
            "endpoint": "/v1/biogym/admet_profile",
            "params": {"smiles": smi_match},
            "explanation": f"Profiling SMILES across all 23 TDC-trained ADMET/PK/Tox ensembles & ColdStart-DTI v2.",
        }

    # 3. Temporal PK-PD / Timeline / Sequential / 3-4 Drug Regimen
    if any(k in ql for k in ("day", "week", "timeline", "schedule", "pk", "pk-pd", "pkpd", "sequential", "washout", "triple", "3-drug", "4-drug", "intermittent", "survival", "kaplan", "ddi", "resistance evolution")) or len(drugs_found) >= 3:
        m_days = re.search(r"(\d+)\s*[- ]?\s*day", ql)
        horizon = int(m_days.group(1)) if m_days else 28
        reg_drugs = drugs_found[:4] if drugs_found else ["Daraxonrasib", "Everolimus", "Defactinib"]
        return {
            "intent": "temporal_pkpd",
            "tab": "pkpd",
            "endpoint": "/v1/biogym/simulate_pkpd",
            "params": {
                "cancer_type": cohort,
                "horizon_days": max(7, min(180, horizon)),
                "drugs": [{"drug_name": d, "dose_frac_cmax": 0.75, "interval_h": 24, "days_on": 5 if "intermittent" in ql else 7, "days_off": 2 if "intermittent" in ql else 0} for d in reg_drugs],
            },
            "explanation": f"Launching {horizon}-day Temporal PK-PD, CYP DDI & Clonal Evolution simulation for {' + '.join(reg_drugs)} in {cohort}.",
        }

    # 4. Virtual CRISPR Resistance & Novel Targets
    if any(k in ql for k in ("crispr", "knockout", "escape", "resistance", "undrugged", "novel target")):
        anchor = drugs_found[0] if drugs_found else ("Adagrasib" if cohort == "LUAD" else ("Inavolisib" if cohort == "BRCA" else "Daraxonrasib"))
        return {
            "intent": "crispr_scan",
            "tab": "crispr",
            "endpoint": "/v1/genome_crispr_resistance_scan",
            "params": {"cancer_type": cohort, "anchor_drug": anchor},
            "explanation": f"Running non-TSG Virtual CRISPR resistance & undrugged CoM IP scan for {anchor} in TCGA {cohort}.",
        }

    # 5. CellGemma 20K-gene / Transcriptomic check
    if "cellgemma" in ql or "transcriptom" in ql or "20k" in ql or "cytokine" in ql and "storm" not in ql:
        drug = drugs_found[0] if drugs_found else "Everolimus"
        return {
            "intent": "cellgemma",
            "tab": "pandisease",
            "endpoint": "/v1/biogym/cellgemma_predict",
            "params": {"drug_name": drug, "disease_panel": "autoimmune_cytokine_calm"},
            "explanation": f"Routing to Pan-Disease Lab + local CellGemma-e4b 20,000-gene transcriptomic predictor for {drug}.",
        }

    # 6. Active Learning / Wet-Lab Upload / Benchmarks / 3D Structure
    if any(k in ql for k in ("active learning", "upload", "plate", "wet-lab", "next experiment")):
        return {
            "intent": "active_learning",
            "tab": "trial",
            "endpoint": "/v1/biogym/active_learning",
            "params": {},
            "explanation": "Opening Clinical Trial & Wet-Lab Active Learning closed-loop plate recommender.",
        }
    if any(k in ql for k in ("benchmark", "boltz", "3d", "leaderboard", "notebook", "campaign")):
        return {
            "intent": "benchmarks",
            "tab": "bench",
            "endpoint": "/v1/biogym/benchmarks",
            "params": {},
            "explanation": "Opening Live Benchmarks, Boltz-2 3D Structural Complexes & Persistent Lab Notebook.",
        }

    # 7. Pan-Disease Discovery (Non-Oncology Preset OR Open Targets Live Search)
    for dkey, kws in DISEASE_KEYWORDS.items():
        if any(kw in ql for kw in kws):
            return {
                "intent": "pandisease",
                "tab": "pandisease",
                "endpoint": "/v1/biogym/pandisease_discover",
                "params": {"disease_query": dkey, "requires_bbb": req_bbb or DISEASE_PRESETS[dkey]["requires_bbb"]},
                "explanation": f"Launching Universal Pan-Disease Discovery for {DISEASE_PRESETS[dkey]['name']} (Open Targets 26.09 + ChEMBL 37 + ADMET-Gym + ClinicalTrials.gov).",
            }

    if any(k in ql for k in ("disease", "repurpos", "treat ", "cure ", "drugs for ", "find drugs")):
        m_for = re.search(r"(?:for|treat|cure|in)\s+([A-Za-z0-9 '\-]{3,40})", q, flags=re.I)
        dq = m_for.group(1).strip() if m_for else q
        return {
            "intent": "pandisease",
            "tab": "pandisease",
            "endpoint": "/v1/biogym/pandisease_discover",
            "params": {"disease_query": dq},
            "explanation": f"Querying Open Targets 26.09 live for '{dq}' + screening ChEMBL 37 & 23-endpoint ADMET-Gym.",
        }

    # 8. Trial Waterfall / CDx
    if any(k in ql for k in ("waterfall", "cdx", "biomarker", "stratif", "cohort")):
        anchor = drugs_found[0] if drugs_found else "Daraxonrasib"
        partner = drugs_found[1] if len(drugs_found) >= 2 else "Everolimus"
        return {
            "intent": "trial_rescue",
            "tab": "trial",
            "endpoint": "/v1/trial_rescue_cohort",
            "params": {"cancer_type": cohort, "anchor_drug": anchor, "partner_drug": partner},
            "explanation": f"Simulating full TCGA {cohort} trial rescue ({anchor} + {partner}) with automated CDx stratification.",
        }

    # 9. Default: Autonomous 4-Stage Rescue Agent
    anchor = drugs_found[0] if drugs_found else ("Adagrasib" if cohort == "LUAD" else ("Inavolisib" if cohort == "BRCA" else "Daraxonrasib"))
    return {
        "intent": "autonomous_agent",
        "tab": "agent",
        "endpoint": "/v1/gym/stream_autonomous_agent",
        "params": {"cancer_type": cohort, "anchor_drug": anchor},
        "explanation": f"Launching live 4-stage Autonomous Oncology Rescue Agent for {anchor} in TCGA {cohort}.",
    }
