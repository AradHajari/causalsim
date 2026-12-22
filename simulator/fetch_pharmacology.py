"""Fetch and harmonize real quantitative drug-target pharmacology (PubChem BioAssay pIC50/pKi/pKd,
OpenTargets curated MOA & clinical stage, PRISM/GDSC annotations, and canonical SMILES)
for all GDSC Combinations, Merck/O'Neil 2016, AZ-DREAM, and FDA/Clinical Oncology Expansion drugs.

Zero fabricated Ki/IC50 values: every biochemical affinity is extracted directly from
NCBI PubChem BioAssay (which aggregates ChEMBL, BindingDB, and primary biochemical screens)
mapped via Entrez GeneID -> HGNC symbol, supplemented by OpenTargets/GDSC/PRISM target annotations.
"""

from __future__ import annotations

import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(".")
OUT_DIR = ROOT / "data_external" / "phaseC"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CATALOG_JSON = OUT_DIR / "drug_pharmacology_catalog.json"

# Canonical synonym overrides for PubChem / OpenTargets resolution
QUERY_ALIASES: Dict[str, str] = {
    "Nutlin-3a (-)": "Nutlin-3a",
    "Wee1 Inhibitor": "681640",  # Calbiochem Wee1 inhibitor II / MK-1775 class
    "MK-1775": "Adavosertib",
    "5-Fluorouracil": "Fluorouracil",
    "5-FU": "Fluorouracil",
    "ABT-888": "Veliparib",
    "AZD1775": "Adavosertib",
    "BEZ-235": "Dactolisib",
    "Carboplatinum": "Carboplatin",
    "MITOMYCINE": "Mitomycin C",
    "MK-4827": "Niraparib",
    "MK-8669": "Ridaforolimus",
    "MK-8776": "SCH 900776",
    "PD325901": "Mirdametinib",
    "ZOLINZA": "Vorinostat",
    "SN-38": "SN-38",
    "JQ1": "(+)-JQ1",
    "SB216763": "SB 216763",
    "SB505124": "SB 505124",
    "GSK269962A": "GSK269962",
    "KU-55933": "KU-55933",
    "NU7441": "NU 7441",
    "PF-4708671": "PF-4708671",
    "RO-3306": "RO-3306",
    "ZM447439": "ZM 447439",
    "LGK974": "WNT974",
    "MRK-003": "MRK-003",
    "L778123": "L-778123",
    "MK-4541": "MK-4541",
    "MK-5108": "MK-5108",
    "ZEN-3694": "ZEN-3694",
    "ABBV-744": "ABBV-744",
    "MRTX1133": "MRTX1133",
    "ZN-c3": "Azenosertib",
    "Xentuzumab": "Xentuzumab",
}

# Curated canonical target gene symbols for well-known oncology agents/chemos
# (used ONLY to map GDSC/PRISM/text target names cleanly to HGNC symbols + DNA_DAMAGE sensor;
# NEVER fabricates Ki values—if no biochemical pIC50 exists in PubChem, marked as annotated_only)
TEXT_TARGET_TO_HGNC: Dict[str, List[str]] = {
    "PI3Kalpha": ["PIK3CA"],
    "PI3Kbeta": ["PIK3CB"],
    "PI3K (class 1)": ["PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG"],
    "PI3K (beta sparing)": ["PIK3CA", "PIK3CD", "PIK3CG"],
    "MTORC1": ["MTOR", "RPTOR"],
    "MTORC2": ["MTOR", "RICTOR"],
    "IR": ["INSR"],
    "p38": ["MAPK14", "MAPK11"],
    "JNK2": ["MAPK9"],
    "ERK1": ["MAPK3"],
    "ERK2": ["MAPK1"],
    "MEK1": ["MAP2K1"],
    "MEK2": ["MAP2K2"],
    "S6K1": ["RPS6KB1"],
    "DNAPK": ["PRKDC"],
    "BCL-XL": ["BCL2L1"],
    "BCL-W": ["BCL2L2"],
    "HSP90": ["HSP90AA1", "HSP90AB1"],
    "Proteasome": ["PSMB5", "PSMB1", "PSMB2"],
    "PDGFR": ["PDGFRA", "PDGFRB"],
    "VEGFR": ["KDR", "FLT1", "FLT4"],
    "RAF": ["BRAF", "RAF1"],
    "ABL": ["ABL1"],
    "Ephrins": ["EPHA2", "EPHB4"],
    "HDAC inhibitor Class I": ["HDAC1", "HDAC2", "HDAC3", "HDAC8"],
    "IIa": ["HDAC4", "HDAC5", "HDAC7", "HDAC9"],
    "IIb": ["HDAC6", "HDAC10"],
    "IV": ["HDAC11"],
    "DNA crosslinker": ["DNA_DAMAGE"],
    "DNA alkylating agent": ["DNA_DAMAGE"],
    "Antimetabolite (DNA & RNA)": ["TYMS", "DNA_DAMAGE"],
    "Pyrimidine antimetabolite": ["RRM1", "TYMS", "DNA_DAMAGE"],
    "Microtubule stabiliser": ["TUBB", "TUBA1A"],
    "Microtubule destabiliser": ["TUBB", "TUBA1A"],
    "TOP1": ["TOP1", "DNA_DAMAGE"],
}

# FDA-approved & late-stage clinical oncology expansion assets for Zero-Shot Virtual Screening
CLINICAL_EXPANSION_DRUGS: Dict[str, Dict[str, Any]] = {
    # AKT / PI3K / mTOR
    "Capivasertib": {"targets": ["AKT1", "AKT2", "AKT3"], "moa": "Pan-AKT inhibitor", "stage": "FDA_APPROVED", "pathway": "PI3K/AKT/mTOR"},
    "Ipatasertib": {"targets": ["AKT1", "AKT2", "AKT3"], "moa": "Pan-AKT inhibitor", "stage": "PHASE_3", "pathway": "PI3K/AKT/mTOR"},
    "Inavolisib": {"targets": ["PIK3CA"], "moa": "PI3Kalpha inhibitor/degrader", "stage": "FDA_APPROVED", "pathway": "PI3K/AKT/mTOR"},
    "Copanlisib": {"targets": ["PIK3CA", "PIK3CD"], "moa": "PI3Kalpha/delta inhibitor", "stage": "FDA_APPROVED", "pathway": "PI3K/AKT/mTOR"},
    "Everolimus": {"targets": ["MTOR"], "moa": "mTORC1 inhibitor", "stage": "FDA_APPROVED", "pathway": "PI3K/AKT/mTOR"},
    "Sapanisertib": {"targets": ["MTOR"], "moa": "mTORC1/2 kinase inhibitor", "stage": "PHASE_2", "pathway": "PI3K/AKT/mTOR"},
    "Xentuzumab": {"targets": ["IGF1R", "INSR"], "moa": "IGF-1/2 neutralizing mAb (functional IGF1R/INSR blockade)", "stage": "PHASE_2", "pathway": "IGF1R signaling", "is_biologic": True},
    "Teprotumumab": {"targets": ["IGF1R"], "moa": "IGF1R blocking mAb", "stage": "FDA_APPROVED", "pathway": "IGF1R signaling", "is_biologic": True},
    # HER2 / EGFR / RTK
    "Tucatinib": {"targets": ["ERBB2"], "moa": "Selective HER2 TKI", "stage": "FDA_APPROVED", "pathway": "EGFR/HER2 signaling"},
    "Neratinib": {"targets": ["ERBB2", "EGFR", "ERBB4"], "moa": "Irreversible pan-HER TKI", "stage": "FDA_APPROVED", "pathway": "EGFR/HER2 signaling"},
    "Osimertinib": {"targets": ["EGFR"], "moa": "3rd-gen EGFR TKI", "stage": "FDA_APPROVED", "pathway": "EGFR/HER2 signaling"},
    "Lazertinib": {"targets": ["EGFR"], "moa": "3rd-gen EGFR TKI", "stage": "FDA_APPROVED", "pathway": "EGFR/HER2 signaling"},
    "Erdafitinib": {"targets": ["FGFR1", "FGFR2", "FGFR3", "FGFR4"], "moa": "Pan-FGFR TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Pemigatinib": {"targets": ["FGFR1", "FGFR2", "FGFR3"], "moa": "FGFR1/2/3 TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Futibatinib": {"targets": ["FGFR1", "FGFR2", "FGFR3", "FGFR4"], "moa": "Covalent FGFR1-4 TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Capmatinib": {"targets": ["MET"], "moa": "MET TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Tepotinib": {"targets": ["MET"], "moa": "MET TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Cabozantinib": {"targets": ["MET", "KDR", "AXL", "RET", "KIT"], "moa": "Multi-RTK (MET/VEGFR2/AXL) TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Lenvatinib": {"targets": ["KDR", "FGFR1", "FGFR2", "FGFR3", "PDGFRA", "KIT", "RET"], "moa": "Multi-RTK TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Regorafenib": {"targets": ["KDR", "RAF1", "BRAF", "KIT", "RET", "PDGFRB"], "moa": "Multi-kinase/RAF TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Sunitinib": {"targets": ["KDR", "PDGFRA", "PDGFRB", "KIT", "FLT3"], "moa": "Multi-RTK TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Lorlatinib": {"targets": ["ALK", "ROS1"], "moa": "3rd-gen ALK/ROS1 TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Alectinib": {"targets": ["ALK", "RET"], "moa": "ALK TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Selpercatinib": {"targets": ["RET"], "moa": "Selective RET TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Ponatinib": {"targets": ["ABL1", "FGFR1", "KDR", "PDGFRA", "SRC"], "moa": "Pan-BCR-ABL/FGFR TKI", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Bemcentinib": {"targets": ["AXL"], "moa": "Selective AXL TKI", "stage": "PHASE_2", "pathway": "RTK signaling"},
    # RAS / RAF / MEK / ERK / SHP2 / PKC
    "Sotorasib": {"targets": ["KRAS"], "moa": "KRAS G12C covalent inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Adagrasib": {"targets": ["KRAS"], "moa": "KRAS G12C covalent inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "MRTX1133": {"targets": ["KRAS"], "moa": "KRAS G12D non-covalent inhibitor", "stage": "PHASE_1", "pathway": "ERK MAPK signaling"},
    "RMC-4630": {"targets": ["PTPN11"], "moa": "SHP2 allosteric inhibitor", "stage": "PHASE_2", "pathway": "ERK MAPK signaling"},
    "TNO155": {"targets": ["PTPN11"], "moa": "SHP2 allosteric inhibitor", "stage": "PHASE_2", "pathway": "ERK MAPK signaling"},
    "Encorafenib": {"targets": ["BRAF", "RAF1"], "moa": "BRAF V600 inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Vemurafenib": {"targets": ["BRAF"], "moa": "BRAF V600 inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Tovorafenib": {"targets": ["BRAF", "RAF1"], "moa": "Type II pan-RAF inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Binimetinib": {"targets": ["MAP2K1", "MAP2K2"], "moa": "MEK1/2 inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Cobimetinib": {"targets": ["MAP2K1", "MAP2K2"], "moa": "MEK1/2 inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Selumetinib": {"targets": ["MAP2K1", "MAP2K2"], "moa": "MEK1/2 inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Mirdametinib": {"targets": ["MAP2K1", "MAP2K2"], "moa": "MEK1/2 inhibitor", "stage": "FDA_APPROVED", "pathway": "ERK MAPK signaling"},
    "Avutometinib": {"targets": ["BRAF", "RAF1", "MAP2K1", "MAP2K2"], "moa": "RAF/MEK clamp", "stage": "PHASE_3", "pathway": "ERK MAPK signaling"},
    "Ulixertinib": {"targets": ["MAPK1", "MAPK3"], "moa": "ERK1/2 kinase inhibitor", "stage": "PHASE_2", "pathway": "ERK MAPK signaling"},
    "Darovasertib": {"targets": ["PRKCA", "PRKCB", "PRKCD", "PRKCE", "PRKCQ"], "moa": "PKC inhibitor", "stage": "PHASE_3", "pathway": "PKC/MAPK signaling"},
    "Defactinib": {"targets": ["PTK2", "PTK2B"], "moa": "FAK/PYK2 inhibitor", "stage": "PHASE_3", "pathway": "FAK/Cytoskeleton"},
    # Chromatin / Epigenetics / BET / HDAC / EZH2 / Menin
    "ZEN-3694": {"targets": ["BRD2", "BRD3", "BRD4"], "moa": "Clinical pan-BET inhibitor", "stage": "PHASE_2", "pathway": "Chromatin/BET"},
    "ABBV-744": {"targets": ["BRD2", "BRD3", "BRD4"], "moa": "BD2-selective BET inhibitor", "stage": "PHASE_1", "pathway": "Chromatin/BET"},
    "Pelabresib": {"targets": ["BRD2", "BRD3", "BRD4"], "moa": "Clinical BET inhibitor", "stage": "PHASE_3", "pathway": "Chromatin/BET"},
    "Panobinostat": {"targets": ["HDAC1", "HDAC2", "HDAC3", "HDAC6"], "moa": "Pan-HDAC inhibitor", "stage": "FDA_APPROVED", "pathway": "Chromatin/HDAC"},
    "Romidepsin": {"targets": ["HDAC1", "HDAC2"], "moa": "Class I HDAC inhibitor", "stage": "FDA_APPROVED", "pathway": "Chromatin/HDAC"},
    "Tucidinostat": {"targets": ["HDAC1", "HDAC2", "HDAC3", "HDAC10"], "moa": "Class I/IIb HDAC inhibitor", "stage": "PHASE_3", "pathway": "Chromatin/HDAC"},
    "Tazemetostat": {"targets": ["EZH2"], "moa": "EZH2 methyltransferase inhibitor", "stage": "FDA_APPROVED", "pathway": "Chromatin/PRC2"},
    "Revumenib": {"targets": ["MEN1"], "moa": "Menin-KMT2A inhibitor", "stage": "FDA_APPROVED", "pathway": "Chromatin/Menin"},
    # Cell Cycle / DDR / PARP / ATR / WEE1 / CHK1 / CDK
    "Abemaciclib": {"targets": ["CDK4", "CDK6"], "moa": "CDK4/6 inhibitor", "stage": "FDA_APPROVED", "pathway": "Cell cycle"},
    "Dinaciclib": {"targets": ["CDK1", "CDK2", "CDK5", "CDK9"], "moa": "Pan-CDK inhibitor", "stage": "PHASE_3", "pathway": "Cell cycle"},
    "Adavosertib": {"targets": ["WEE1"], "moa": "WEE1 kinase inhibitor", "stage": "PHASE_2", "pathway": "Cell cycle/DDR"},
    "Azenosertib": {"targets": ["WEE1"], "moa": "Selective WEE1 inhibitor (ZN-c3)", "stage": "PHASE_2", "pathway": "Cell cycle/DDR"},
    "Prexasertib": {"targets": ["CHEK1", "CHEK2"], "moa": "CHK1/2 inhibitor", "stage": "PHASE_2", "pathway": "Cell cycle/DDR"},
    "Ceralasertib": {"targets": ["ATR"], "moa": "ATR kinase inhibitor", "stage": "PHASE_3", "pathway": "DDR"},
    "Berzosertib": {"targets": ["ATR"], "moa": "ATR kinase inhibitor", "stage": "PHASE_2", "pathway": "DDR"},
    "Camonsertib": {"targets": ["ATR"], "moa": "ATR kinase inhibitor", "stage": "PHASE_2", "pathway": "DDR"},
    "Talazoparib": {"targets": ["PARP1", "PARP2"], "moa": "PARP1/2 inhibitor (high trapping)", "stage": "FDA_APPROVED", "pathway": "DDR"},
    "Niraparib": {"targets": ["PARP1", "PARP2"], "moa": "PARP1/2 inhibitor", "stage": "FDA_APPROVED", "pathway": "DDR"},
    "Rucaparib": {"targets": ["PARP1", "PARP2"], "moa": "PARP1/2 inhibitor", "stage": "FDA_APPROVED", "pathway": "DDR"},
    "Saruparib": {"targets": ["PARP1"], "moa": "Selective PARP1 inhibitor", "stage": "PHASE_3", "pathway": "DDR"},
    # Apoptosis / p53 / Nuclear Receptors / Metabolism / JAK-STAT
    "Idasanutlin": {"targets": ["MDM2"], "moa": "MDM2-p53 inhibitor", "stage": "PHASE_3", "pathway": "p53/Apoptosis"},
    "Milademetan": {"targets": ["MDM2"], "moa": "MDM2-p53 inhibitor", "stage": "PHASE_3", "pathway": "p53/Apoptosis"},
    "Brigimadlin": {"targets": ["MDM2"], "moa": "MDM2-p53 inhibitor", "stage": "PHASE_3", "pathway": "p53/Apoptosis"},
    "S63845": {"targets": ["MCL1"], "moa": "MCL1 BH3 mimetic", "stage": "PHASE_1", "pathway": "Apoptosis"},
    "Sonrotoclax": {"targets": ["BCL2"], "moa": "Next-gen BCL2 inhibitor", "stage": "PHASE_3", "pathway": "Apoptosis"},
    "Enzalutamide": {"targets": ["AR"], "moa": "Androgen receptor antagonist", "stage": "FDA_APPROVED", "pathway": "Hormone/Nuclear Receptor"},
    "Apalutamide": {"targets": ["AR"], "moa": "Androgen receptor antagonist", "stage": "FDA_APPROVED", "pathway": "Hormone/Nuclear Receptor"},
    "Fulvestrant": {"targets": ["ESR1"], "moa": "Selective ER degrader (SERD)", "stage": "FDA_APPROVED", "pathway": "Hormone/Nuclear Receptor"},
    "Elacestrant": {"targets": ["ESR1"], "moa": "Oral SERD", "stage": "FDA_APPROVED", "pathway": "Hormone/Nuclear Receptor"},
    "Belzutifan": {"targets": ["EPAS1"], "moa": "HIF-2alpha inhibitor", "stage": "FDA_APPROVED", "pathway": "Hypoxia/Metabolism"},
    "Ivosidenib": {"targets": ["IDH1"], "moa": "Mutant IDH1 inhibitor", "stage": "FDA_APPROVED", "pathway": "Metabolism"},
    "Vorasidenib": {"targets": ["IDH1", "IDH2"], "moa": "Dual IDH1/2 inhibitor", "stage": "FDA_APPROVED", "pathway": "Metabolism"},
    "Fedratinib": {"targets": ["JAK2", "FLT3"], "moa": "JAK2 inhibitor", "stage": "FDA_APPROVED", "pathway": "JAK/STAT"},
    "Tofacitinib": {"targets": ["JAK1", "JAK3", "JAK2"], "moa": "JAK1/3 inhibitor", "stage": "FDA_APPROVED", "pathway": "JAK/STAT"},
    "Gilteritinib": {"targets": ["FLT3", "AXL"], "moa": "FLT3/AXL inhibitor", "stage": "FDA_APPROVED", "pathway": "RTK signaling"},
    "Ibrutinib": {"targets": ["BTK", "EGFR", "ERBB2"], "moa": "BTK covalent inhibitor", "stage": "FDA_APPROVED", "pathway": "Kinase/BTK"},
    "Carfilzomib": {"targets": ["PSMB5"], "moa": "Irreversible proteasome inhibitor", "stage": "FDA_APPROVED", "pathway": "Proteostasis"},
}


def load_entrez_to_hgnc() -> Dict[str, str]:
    """Load exact human Entrez GeneID -> HGNC symbol map from DepMap 24Q4 expression columns."""
    cols = pd.read_csv(
        ROOT / "data_external" / "DepMap24Q4_OmicsExpressionProteinCodingGenesTPMLogp1.csv",
        nrows=0,
    ).columns.tolist()
    mapping: Dict[str, str] = {}
    pat = re.compile(r"^(.+?)\s+\((\d+)\)$")
    for c in cols[1:]:
        m = pat.match(c)
        if m:
            mapping[m.group(2)] = m.group(1)
    # Also add CRISPR columns for any extra symbols
    cols2 = pd.read_csv(
        ROOT / "data_external" / "DepMap24Q4_CRISPRGeneEffect.csv",
        nrows=0,
    ).columns.tolist()
    for c in cols2[1:]:
        m = pat.match(c)
        if m and m.group(2) not in mapping:
            mapping[m.group(2)] = m.group(1)
    return mapping


def parse_text_targets(raw: str) -> List[str]:
    """Parse comma-separated target strings from GDSC/PRISM into HGNC gene symbols."""
    if not raw or pd.isna(raw):
        return []
    out: List[str] = []
    for part in re.split(r"[,;/|]", str(raw)):
        tok = part.strip()
        if not tok or tok.lower() in {"others", "other", "none", "na", "nan"}:
            continue
        if tok in TEXT_TARGET_TO_HGNC:
            out.extend(TEXT_TARGET_TO_HGNC[tok])
        else:
            # Clean gene symbol check
            clean = tok.upper().replace(" ", "")
            if re.match(r"^[A-Z0-9][A-Z0-9-]{1,12}$", clean):
                out.append(clean)
    return sorted(set(out))


def pubchem_resolve_name(name: str, session: requests.Session) -> Tuple[Optional[int], Optional[str]]:
    """Resolve drug name -> (PubChem CID, CanonicalSMILES)."""
    q = QUERY_ALIASES.get(name, name)
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{requests.utils.quote(q)}/property/CanonicalSMILES,ConnectivitySMILES/JSON"
    for attempt in range(3):
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                props = r.json().get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    cid = int(p["CID"])
                    smi = p.get("CanonicalSMILES") or p.get("SMILES") or p.get("ConnectivitySMILES")
                    return cid, smi
            elif r.status_code == 404:
                return None, None
            elif r.status_code in (429, 503):
                time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.3)
    return None, None


def pubchem_resolve_cid(cid: int, session: requests.Session) -> Tuple[Optional[str], Optional[str]]:
    """Resolve PubChem CID -> (Title/Name, CanonicalSMILES)."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/Title,CanonicalSMILES,ConnectivitySMILES/JSON"
    for attempt in range(3):
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                props = r.json().get("PropertyTable", {}).get("Properties", [])
                if props:
                    p = props[0]
                    smi = p.get("CanonicalSMILES") or p.get("SMILES") or p.get("ConnectivitySMILES")
                    return p.get("Title"), smi
            elif r.status_code in (429, 503):
                time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.3)
    return None, None


def pubchem_fetch_bioassays(
    cid: int, entrez_to_hgnc: Dict[str, str], session: requests.Session
) -> Dict[str, float]:
    """Fetch quantitative biochemical pIC50/pKi/pKd (-log10 M) per HGNC gene from PubChem BioAssay."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/assaysummary/JSON"
    vals_by_gene: Dict[str, List[float]] = {}
    for attempt in range(3):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200:
                tbl = r.json().get("Table", {})
                cols = tbl.get("Columns", {}).get("Column", [])
                rows = tbl.get("Row", [])
                if not cols or not rows:
                    return {}
                idx_out = cols.index("Activity Outcome") if "Activity Outcome" in cols else -1
                idx_gid = cols.index("Target GeneID") if "Target GeneID" in cols else -1
                idx_val = cols.index("Activity Value [uM]") if "Activity Value [uM]" in cols else -1
                idx_name = cols.index("Activity Name") if "Activity Name" in cols else -1
                for row in rows:
                    cell = row.get("Cell", [])
                    if len(cell) <= max(idx_out, idx_gid, idx_val, idx_name):
                        continue
                    if idx_out >= 0 and cell[idx_out] != "Active":
                        continue
                    gid = str(cell[idx_gid]).strip() if idx_gid >= 0 else ""
                    if gid not in entrez_to_hgnc:
                        continue
                    act_name = str(cell[idx_name]).upper() if idx_name >= 0 else ""
                    if not any(k in act_name for k in ("IC50", "KI", "KD", "EC50", "POTENCY", "AC50")):
                        continue
                    raw_um = str(cell[idx_val]).strip() if idx_val >= 0 else ""
                    if not raw_um:
                        continue
                    try:
                        um = float(raw_um)
                    except ValueError:
                        continue
                    if um <= 0 or um > 100.0:  # ignore >100 uM noise
                        continue
                    # pIC50 = -log10(um * 1e-6) = 6 - log10(um), clamped to [4.0, 11.0]
                    pic50 = max(4.0, min(11.0, 6.0 - math.log10(um)))
                    gene = entrez_to_hgnc[gid]
                    vals_by_gene.setdefault(gene, []).append(pic50)
                break
            elif r.status_code == 404:
                return {}
            elif r.status_code in (429, 503):
                time.sleep(0.6 * (attempt + 1))
        except Exception:
            time.sleep(0.3)
    # Aggregate using 75th percentile (captures robust biochemical potency across redundant assays
    # without letting one outlier assay dominate)
    out: Dict[str, float] = {}
    for g, vs in vals_by_gene.items():
        if len(vs) >= 1:
            out[g] = round(float(np.percentile(vs, 75)), 3)
    return out


def opentargets_fetch_moa(name: str, session: requests.Session) -> Dict[str, Any]:
    """Query OpenTargets GraphQL for curated ChEMBL ID, clinical stage, and primary target symbols."""
    q_name = QUERY_ALIASES.get(name, name)
    q1 = """
    query($q: String!) {
      search(queryString: $q, entityNames: ["drug"], page: {index: 0, size: 3}) {
        hits { id name }
      }
    }
    """
    try:
        r = session.post(
            "https://api.platform.opentargets.org/api/v4/graphql",
            json={"query": q1, "variables": {"q": q_name}},
            timeout=15,
        )
        if not r.ok:
            return {}
        hits = r.json().get("data", {}).get("search", {}).get("hits", [])
        if not hits:
            return {}
        # Prefer exact case-insensitive match
        best = hits[0]
        for h in hits:
            if h["name"].lower() == q_name.lower() or h["name"].lower() == name.lower():
                best = h
                break
        # Reject loose unrelated matches unless substring
        if q_name.lower() not in best["name"].lower() and best["name"].lower() not in q_name.lower():
            return {}
        cid = best["id"]
        q2 = """
        query($id: String!) {
          drug(chemblId: $id) {
            id name drugType maximumClinicalStage
            mechanismsOfAction {
              rows {
                mechanismOfAction
                actionType
                targets { approvedSymbol }
              }
            }
          }
        }
        """
        r2 = session.post(
            "https://api.platform.opentargets.org/api/v4/graphql",
            json={"query": q2, "variables": {"id": cid}},
            timeout=15,
        )
        if not r2.ok:
            return {}
        drug = r2.json().get("data", {}).get("drug")
        if not drug:
            return {}
        targets: List[str] = []
        moas: List[str] = []
        action_types: List[str] = []
        for row in (drug.get("mechanismsOfAction") or {}).get("rows", []):
            if row.get("mechanismOfAction"):
                moas.append(row["mechanismOfAction"])
            if row.get("actionType"):
                action_types.append(row["actionType"])
            for t in row.get("targets", []):
                if t.get("approvedSymbol"):
                    targets.append(t["approvedSymbol"])
        return {
            "chembl_id": drug.get("id"),
            "ot_name": drug.get("name"),
            "drug_type": drug.get("drugType"),
            "clinical_stage": drug.get("maximumClinicalStage"),
            "ot_targets": sorted(set(targets)),
            "ot_moa": "; ".join(sorted(set(moas))),
            "action_types": sorted(set(action_types)),
        }
    except Exception:
        return {}


def load_local_prism_smiles_targets() -> Dict[str, Dict[str, Any]]:
    """Extract local SMILES and target annotations from PRISM 19Q4 + PRISM 24Q2."""
    info: Dict[str, Dict[str, Any]] = {}
    p19 = pd.read_csv(
        ROOT / "data_external" / "PRISM19Q4_Secondary_AUC.csv",
        usecols=["name", "smiles", "target", "moa", "phase"],
    ).drop_duplicates("name")
    for _, row in p19.iterrows():
        n = str(row["name"]).strip().lower()
        if not n or n == "nan":
            continue
        info[n] = {
            "smiles": None if pd.isna(row["smiles"]) else str(row["smiles"]),
            "prism_targets": parse_text_targets(row["target"]),
            "moa": None if pd.isna(row["moa"]) else str(row["moa"]),
            "phase": None if pd.isna(row["phase"]) else str(row["phase"]),
        }
    p24 = pd.read_csv(ROOT / "data_external" / "PRISM24Q2_Compound_List.csv")
    for _, row in p24.iterrows():
        n = str(row["Drug.Name"]).strip().lower()
        if not n or n == "nan":
            continue
        entry = info.setdefault(n, {})
        if not entry.get("prism_targets"):
            entry["prism_targets"] = parse_text_targets(row.get("repurposing_target", ""))
        if not entry.get("moa") and not pd.isna(row.get("MOA")):
            entry["moa"] = str(row["MOA"])
    return info


def build_catalog(force: bool = False) -> Dict[str, Dict[str, Any]]:
    if CATALOG_JSON.exists() and not force:
        with open(CATALOG_JSON) as f:
            return json.load(f)

    print("[Phase 1] Loading Entrez->HGNC map and local GDSC/PRISM/O'Neil/AZ-DREAM drug lists...")
    entrez_to_hgnc = load_entrez_to_hgnc()
    prism_local = load_local_prism_smiles_targets()

    # 1. Collect GDSC 65 drugs
    orig = pd.read_csv(
        ROOT / "data_external" / "GDSC_Comb_Original_fitted.csv",
        usecols=["ANCHOR_NAME", "ANCHOR_TARGET", "ANCHOR_PATHWAY", "ANCHOR_DRUG_TYPE",
                 "LIBRARY_NAME", "LIBRARY_TARGET", "LIBRARY_PATHWAY", "LIBRARY_DRUG_TYPE"],
        low_memory=False,
    )
    orig = orig[~orig["ANCHOR_NAME"].str.contains(r"\|", na=False) & ~orig["LIBRARY_NAME"].str.contains(r"\|", na=False)]
    drugs_meta: Dict[str, Dict[str, Any]] = {}
    for prefix in ("ANCHOR", "LIBRARY"):
        sub = orig[[f"{prefix}_NAME", f"{prefix}_TARGET", f"{prefix}_PATHWAY", f"{prefix}_DRUG_TYPE"]].drop_duplicates(f"{prefix}_NAME")
        for _, r in sub.iterrows():
            name = str(r[f"{prefix}_NAME"]).strip()
            e = drugs_meta.setdefault(name, {"sources": set(), "annotated_targets": set()})
            e["sources"].add("GDSC")
            e["gdsc_target_raw"] = str(r[f"{prefix}_TARGET"])
            e["pathway"] = str(r[f"{prefix}_PATHWAY"])
            e["drug_type"] = str(r[f"{prefix}_DRUG_TYPE"])
            e["annotated_targets"].update(parse_text_targets(r[f"{prefix}_TARGET"]))

    # 2. Collect O'Neil 38 drugs
    os_df = pd.read_csv(ROOT / "data_external" / "ext_replication" / "oneil_summary_idx.csv")
    od_df = pd.read_csv(ROOT / "data_external" / "ext_replication" / "oneil_drugs.csv")
    active_ids = set(os_df["drug_row_idx"]) | set(os_df["drug_col_idx"])
    for _, r in od_df[od_df["id"].isin(active_ids)].iterrows():
        name = str(r["name"]).strip()
        e = drugs_meta.setdefault(name, {"sources": set(), "annotated_targets": set()})
        e["sources"].add("ONEIL")

    # 3. Collect Clinical Expansion drugs
    for name, info in CLINICAL_EXPANSION_DRUGS.items():
        e = drugs_meta.setdefault(name, {"sources": set(), "annotated_targets": set()})
        e["sources"].add("CLINICAL_EXPANSION")
        e["annotated_targets"].update(info["targets"])
        e.setdefault("pathway", info["pathway"])
        e["clinical_stage"] = info["stage"]
        e["moa"] = info["moa"]
        e["is_biologic"] = info.get("is_biologic", False)

    # 4. Collect AZ-DREAM 96 CIDs (store under key "CID:<num>")
    az = pd.read_csv(ROOT / "data_external" / "ext_replication" / "original_synergy_data.csv", usecols=["CID_1", "CID_2"])
    az_cids = sorted({int(str(x).replace("CIDs", "").replace("CID", "")) for x in set(az["CID_1"]) | set(az["CID_2"])})
    for cid in az_cids:
        key = f"CID:{cid}"
        e = drugs_meta.setdefault(key, {"sources": set(), "annotated_targets": set(), "pubchem_cid": cid})
        e["sources"].add("AZ_DREAM")

    print(f"[Phase 1] Total unique drug entries to enrich: {len(drugs_meta)} (GDSC + O'Neil + Clinical + AZ-DREAM CIDs)")

    # Enrich via parallel workers (rate-friendly 6 threads for NCBI PubChem + OpenTargets)
    def enrich_one(name: str, meta: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "CellGemmaPhaseC/0.1 (research)"})
        rec: Dict[str, Any] = {
            "name": name,
            "sources": sorted(meta["sources"]),
            "pathway": meta.get("pathway", "Unknown"),
            "drug_type": meta.get("drug_type", "Targeted"),
            "clinical_stage": meta.get("clinical_stage"),
            "moa": meta.get("moa"),
            "is_biologic": bool(meta.get("is_biologic", False)),
            "annotated_targets": sorted(meta["annotated_targets"]),
            "pubchem_cid": meta.get("pubchem_cid"),
            "smiles": None,
            "chembl_id": None,
            "bioassay_pic50": {},
        }

        # Local PRISM lookup
        pl = prism_local.get(name.lower()) or prism_local.get(QUERY_ALIASES.get(name, "").lower())
        if pl:
            if pl.get("smiles"):
                rec["smiles"] = pl["smiles"]
            if pl.get("prism_targets"):
                rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | set(pl["prism_targets"]))
            if not rec["moa"] and pl.get("moa"):
                rec["moa"] = pl["moa"]

        # PubChem resolution
        if rec["pubchem_cid"] is not None:
            title, smi = pubchem_resolve_cid(int(rec["pubchem_cid"]), sess)
            if title:
                rec["pubchem_title"] = title
            if smi:
                rec["smiles"] = smi
        elif not rec["is_biologic"]:
            cid, smi = pubchem_resolve_name(name, sess)
            rec["pubchem_cid"] = cid
            if smi and not rec["smiles"]:
                rec["smiles"] = smi

        # OpenTargets curated MOA + clinical stage
        ot_query = rec.get("pubchem_title") if name.startswith("CID:") and rec.get("pubchem_title") else name
        ot = opentargets_fetch_moa(ot_query, sess)
        if ot:
            rec["chembl_id"] = ot.get("chembl_id")
            if ot.get("clinical_stage") and not rec["clinical_stage"]:
                rec["clinical_stage"] = ot["clinical_stage"]
            if ot.get("ot_moa") and not rec["moa"]:
                rec["moa"] = ot["ot_moa"]
            if ot.get("ot_targets"):
                rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | set(ot["ot_targets"]))
            rec["ot_targets"] = ot.get("ot_targets", [])
            rec["action_types"] = ot.get("action_types", [])

        # Quantitative PubChem BioAssay pIC50/pKi/pKd
        if rec["pubchem_cid"] is not None:
            rec["bioassay_pic50"] = pubchem_fetch_bioassays(int(rec["pubchem_cid"]), entrez_to_hgnc, sess)

        # Normalize O'Neil cytotoxic chemotherapy targets where PubChem lacks single-gene targets
        low = (rec.get("pubchem_title") or name).lower()
        if any(k in low for k in ["cisplatin", "carboplatin", "oxaliplatin", "temozolomide", "cyclophosphamide", "mitomycin"]):
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"DNA_DAMAGE"})
        if any(k in low for k in ["doxorubicin", "etoposide"]):
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"TOP2A", "DNA_DAMAGE"})
        if any(k in low for k in ["sn-38", "topotecan", "camptothecin", "irinotecan"]):
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"TOP1", "DNA_DAMAGE"})
        if any(k in low for k in ["vinblastine", "vinorelbine", "paclitaxel", "docetaxel"]):
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"TUBB", "TUBA1A"})
        if "methotrexate" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"DHFR", "TYMS", "DNA_DAMAGE"})
        if "geldanamycin" in low or "luminespib" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"HSP90AA1", "HSP90AB1"})
        if "dexamethasone" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"NR3C1"})
        if "metformin" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"PRKAA1", "MTOR"})
        if "mrk-003" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"PSEN1", "NOTCH1"})
        if "l778123" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"FNTA", "FNTB", "KRAS"})
        if "mk-4541" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"AR"})
        if "mk-5108" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"AURKA"})
        if "mk-8776" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"CHEK1"})
        if "mk-8669" in low:
            rec["annotated_targets"] = sorted(set(rec["annotated_targets"]) | {"MTOR"})

        return name, rec

    catalog: Dict[str, Dict[str, Any]] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(enrich_one, n, m): n for n, m in drugs_meta.items()}
        done = 0
        for fut in as_completed(futs):
            n, rec = fut.result()
            catalog[n] = rec
            done += 1
            if done % 40 == 0 or done == len(futs):
                print(f"  enriched {done}/{len(futs)} ({time.time()-t0:.1f}s)")

    with open(CATALOG_JSON, "w") as f:
        json.dump(catalog, f, indent=2, sort_keys=True)

    # Audit summary
    for src in ("GDSC", "ONEIL", "AZ_DREAM", "CLINICAL_EXPANSION"):
        sub = [v for v in catalog.values() if src in v["sources"]]
        n_smi = sum(1 for v in sub if v.get("smiles"))
        n_bio = sum(1 for v in sub if len(v.get("bioassay_pic50", {})) > 0)
        n_tgt = sum(1 for v in sub if len(v.get("annotated_targets", [])) > 0 or len(v.get("bioassay_pic50", {})) > 0)
        print(f"  [{src:18s}] total={len(sub):3d}, SMILES={n_smi:3d}, BioAssay_pIC50={n_bio:3d}, AnyTarget={n_tgt:3d}")

    return catalog


if __name__ == "__main__":
    build_catalog(force=True)
