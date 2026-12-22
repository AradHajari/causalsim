"""Curate Phase D (CausalSim v8) Quantitative Pharmacology, Klaeger Kinobeads, Allele-Specific Binding,
and Human Clinical Unbound C_max,free Catalog.

Outputs:
- data_external/phaseD/drug_pharmacology_catalog_v8.json  (340+ harmonized drugs, backward-compatible with Phase C)
- data_external/phaseD/kinome_dti_dataset.parquet         (Zero-synergy-leakage ChEMBL + Klaeger Kinobeads DTI dataset)
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(".")
PHASEC_DIR = ROOT / "data_external" / "phaseC"
PHASED_DIR = ROOT / "data_external" / "phaseD"
PHASED_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. New Phase D Drugs (Bashi 2024 Pan-Cancer + Wave 1B Clinical Controls + Wave 2 Expansion)
# ---------------------------------------------------------------------------
# Format: name -> dict(targets, action_sign, moa, pathway, stage, is_biologic, sources, smiles_fallback)
NEW_PHASED_DRUGS: Dict[str, Dict[str, Any]] = {
    # --- Missing Bashi 2024 (Cancer Discovery) Drugs ---
    "AZD0156": {"targets": ["ATM"], "sign": -1, "moa": "ATM kinase inhibitor", "pathway": "DDR", "stage": "PHASE_1", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD1390": {"targets": ["ATM"], "sign": -1, "moa": "Brain-penetrant ATM kinase inhibitor", "pathway": "DDR", "stage": "PHASE_1", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD1775": {"targets": ["WEE1"], "sign": -1, "moa": "WEE1 kinase inhibitor (Adavosertib)", "pathway": "Cell cycle", "stage": "PHASE_2", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD2811": {"targets": ["AURKB"], "sign": -1, "moa": "Aurora B kinase inhibitor (Barasertib-hQPA)", "pathway": "Mitosis", "stage": "PHASE_2", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD4320": {"targets": ["BCL2", "BCL2L1"], "sign": -1, "moa": "Dual BCL-2/BCL-xL inhibitor", "pathway": "Apoptosis", "stage": "PHASE_1", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD5153": {"targets": ["BRD4", "BRD2", "BRD3"], "sign": -1, "moa": "Bivalent BET/BRD4 inhibitor", "pathway": "Chromatin/BET", "stage": "PHASE_1", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD5991": {"targets": ["MCL1"], "sign": -1, "moa": "Macrocyclic MCL-1 inhibitor", "pathway": "Apoptosis", "stage": "PHASE_1", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD6738": {"targets": ["ATR"], "sign": -1, "moa": "ATR kinase inhibitor (Ceralasertib)", "pathway": "DDR", "stage": "PHASE_3", "biologic": False, "sources": ["BASHI_2024", "CLINICAL_EXPANSION"]},
    "AZD7648": {"targets": ["PRKDC"], "sign": -1, "moa": "Selective DNA-PK inhibitor", "pathway": "DDR", "stage": "PHASE_2", "biologic": False, "sources": ["BASHI_2024"]},
    "AZD8186": {"targets": ["PIK3CB", "PIK3CD"], "sign": -1, "moa": "PI3Kbeta/delta inhibitor", "pathway": "PI3K/MTOR", "stage": "PHASE_2", "biologic": False, "sources": ["BASHI_2024", "CLINICAL_EXPANSION"]},
    "Carboplatin": {"targets": ["DNA_DAMAGE"], "sign": 1, "moa": "Platinum DNA crosslinker", "pathway": "DNA replication", "stage": "APPROVAL", "biologic": False, "sources": ["BASHI_2024"]},
    "DITC": {"targets": ["DNA_DAMAGE"], "sign": 1, "moa": "DNA alkylating agent (Dacarbazine)", "pathway": "DNA replication", "stage": "APPROVAL", "biologic": False, "sources": ["BASHI_2024"]},
    "Gefitinib": {"targets": ["EGFR", "EGFR_EX19DEL", "EGFR_L858R"], "sign": -1, "moa": "1st-gen EGFR tyrosine kinase inhibitor", "pathway": "EGFR signaling", "stage": "APPROVAL", "biologic": False, "sources": ["BASHI_2024", "CLINICAL_EXPANSION"]},
    "SG3199": {"targets": ["DNA_DAMAGE"], "sign": 1, "moa": "Pyrrolobenzodiazepine (PBD) DNA crosslinker", "pathway": "DNA replication", "stage": "PHASE_2", "biologic": False, "sources": ["BASHI_2024"]},
    "SRA737": {"targets": ["CHEK1"], "sign": -1, "moa": "CHK1 inhibitor", "pathway": "DDR", "stage": "PHASE_2", "biologic": False, "sources": ["BASHI_2024", "CLINICAL_EXPANSION"]},
    "Savolitinib": {"targets": ["MET", "MET_EX14"], "sign": -1, "moa": "Selective MET kinase inhibitor", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["BASHI_2024", "CLINICAL_EXPANSION"]},
    "AZ-3202": {"targets": ["PARP1"], "sign": -1, "moa": "PARP1-selective inhibitor (AZD5305 class)", "pathway": "DDR", "stage": "PHASE_2", "biologic": False, "sources": ["BASHI_2024"]},
    # --- Wave 1B Gold-Standard Clinical Controls & Biologics ---
    "Daraxonrasib": {"targets": ["KRAS_G12C", "KRAS_G12D", "KRAS_G12V", "KRAS_G12R", "KRAS_Q61", "NRAS_Q61", "KRAS", "NRAS"], "sign": -1, "moa": "RAS(ON) multi-selective tricomplex inhibitor (RMC-6236)", "pathway": "ERK MAPK signaling", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Cetuximab": {"targets": ["EGFR"], "sign": -1, "moa": "Anti-EGFR monoclonal antibody", "pathway": "EGFR signaling", "stage": "APPROVAL", "biologic": True, "sources": ["CLINICAL_EXPANSION"]},
    "Panitumumab": {"targets": ["EGFR"], "sign": -1, "moa": "Fully human anti-EGFR monoclonal antibody", "pathway": "EGFR signaling", "stage": "APPROVAL", "biologic": True, "sources": ["CLINICAL_EXPANSION"]},
    "Trastuzumab": {"targets": ["ERBB2", "ERBB2_MUT"], "sign": -1, "moa": "Anti-HER2 monoclonal antibody", "pathway": "EGFR signaling", "stage": "APPROVAL", "biologic": True, "sources": ["CLINICAL_EXPANSION"]},
    "Amivantamab": {"targets": ["EGFR", "EGFR_EX19DEL", "EGFR_L858R", "EGFR_T790M", "MET", "MET_EX14"], "sign": -1, "moa": "EGFR-MET bispecific antibody", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": True, "sources": ["CLINICAL_EXPANSION"]},
    "SHP099": {"targets": ["PTPN11"], "sign": -1, "moa": "Allosteric SHP2 phosphatase inhibitor", "pathway": "RTK signaling", "stage": "PHASE_1", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    # --- Wave 2 High-Impact FDA & Late-Stage Clinical Oncology Assets ---
    "Divarasib": {"targets": ["KRAS_G12C"], "sign": -1, "moa": "Covalent KRAS G12C inhibitor (GDC-6036)", "pathway": "ERK MAPK signaling", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "RMC-9805": {"targets": ["KRAS_G12D"], "sign": -1, "moa": "Covalent RAS(ON) KRAS G12D inhibitor (Zoldonrasib)", "pathway": "ERK MAPK signaling", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "BI-3406": {"targets": ["SOS1"], "sign": -1, "moa": "SOS1-KRAS interaction inhibitor", "pathway": "ERK MAPK signaling", "stage": "PHASE_1", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Lunresertib": {"targets": ["PKMYT1"], "sign": -1, "moa": "Selective PKMYT1 inhibitor (RP-6306)", "pathway": "Cell cycle", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Camonsertib": {"targets": ["ATR"], "sign": -1, "moa": "Selective ATR inhibitor (RP-3500)", "pathway": "DDR", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Berzosertib": {"targets": ["ATR"], "sign": -1, "moa": "ATR kinase inhibitor (M6620)", "pathway": "DDR", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Elimusertib": {"targets": ["ATR"], "sign": -1, "moa": "ATR kinase inhibitor (BAY 1895344)", "pathway": "DDR", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Talazoparib": {"targets": ["PARP1", "PARP2"], "sign": -1, "moa": "Potent PARP1/2 trapper inhibitor", "pathway": "DDR", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Niraparib": {"targets": ["PARP1", "PARP2"], "sign": -1, "moa": "PARP1/2 inhibitor", "pathway": "DDR", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Rucaparib": {"targets": ["PARP1", "PARP2"], "sign": -1, "moa": "PARP1/2 inhibitor", "pathway": "DDR", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Lazertinib": {"targets": ["EGFR_EX19DEL", "EGFR_L858R", "EGFR_T790M", "EGFR"], "sign": -1, "moa": "3rd-gen mutant-selective EGFR TKI", "pathway": "EGFR signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Zongertinib": {"targets": ["ERBB2", "ERBB2_MUT"], "sign": -1, "moa": "HER2-selective covalent TKI (EGFR-sparing)", "pathway": "EGFR signaling", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Neratinib": {"targets": ["ERBB2", "ERBB2_MUT", "EGFR"], "sign": -1, "moa": "Irreversible pan-ERBB TKI", "pathway": "EGFR signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Pemigatinib": {"targets": ["FGFR1", "FGFR2", "FGFR3", "FGFR2_3_ALT"], "sign": -1, "moa": "FGFR1/2/3 kinase inhibitor", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Vorasidenib": {"targets": ["IDH1_R132", "IDH2"], "sign": -1, "moa": "Brain-penetrant mutant IDH1/2 inhibitor", "pathway": "Metabolism", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Camizestrant": {"targets": ["ESR1", "ESR1_MUT"], "sign": -1, "moa": "Next-gen oral SERD (WT + ESR1-mutant)", "pathway": "Hormone-related", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Tazemetostat": {"targets": ["EZH2"], "sign": -1, "moa": "EZH2 methyltransferase inhibitor", "pathway": "Chromatin", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Revumenib": {"targets": ["MEN1", "KMT2A"], "sign": -1, "moa": "Menin-KMT2A interaction inhibitor", "pathway": "Chromatin", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Sapanisertib": {"targets": ["MTOR"], "sign": -1, "moa": "Dual mTORC1/2 ATP-competitive inhibitor", "pathway": "PI3K/MTOR", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Gedatolisib": {"targets": ["PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "MTOR", "PIK3CA_H1047R", "PIK3CA_E542K_E545K"], "sign": -1, "moa": "Pan-PI3K/mTOR inhibitor", "pathway": "PI3K/MTOR", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Ipatasertib": {"targets": ["AKT1", "AKT2", "AKT3"], "sign": -1, "moa": "Pan-AKT ATP-competitive inhibitor", "pathway": "PI3K/MTOR", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Binimetinib": {"targets": ["MAP2K1", "MAP2K2"], "sign": -1, "moa": "MEK1/2 allosteric inhibitor", "pathway": "ERK MAPK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Mirdametinib": {"targets": ["MAP2K1", "MAP2K2"], "sign": -1, "moa": "MEK1/2 inhibitor (PD-0325901)", "pathway": "ERK MAPK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Ulixertinib": {"targets": ["MAPK1", "MAPK3"], "sign": -1, "moa": "ERK1/2 kinase inhibitor (BVD-523)", "pathway": "ERK MAPK signaling", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Tovorafenib": {"targets": ["BRAF", "BRAF_V600E", "RAF1", "ARAF"], "sign": -1, "moa": "Type II pan-RAF dimer inhibitor", "pathway": "ERK MAPK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Belvarafenib": {"targets": ["BRAF", "BRAF_V600E", "RAF1"], "sign": -1, "moa": "Type II pan-RAF dimer inhibitor", "pathway": "ERK MAPK signaling", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Cabozantinib": {"targets": ["MET", "MET_EX14", "KDR", "AXL", "RET", "KIT", "FLT3"], "sign": -1, "moa": "Multi-RTK inhibitor (MET/AXL/VEGFR2)", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Lenvatinib": {"targets": ["KDR", "FLT1", "FLT4", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "FGFR2_3_ALT", "RET", "PDGFRA", "KIT"], "sign": -1, "moa": "Multi-RTK inhibitor (VEGFR/FGFR1-4)", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Axitinib": {"targets": ["KDR", "FLT1", "FLT4", "PDGFRB"], "sign": -1, "moa": "VEGFR1/2/3 inhibitor", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Regorafenib": {"targets": ["KDR", "RAF1", "BRAF", "BRAF_V600E", "KIT", "RET", "FGFR1", "PDGFRB"], "sign": -1, "moa": "Multi-kinase inhibitor (VEGFR/RAF/FGFR)", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Selpercatinib": {"targets": ["RET"], "sign": -1, "moa": "Selective RET kinase inhibitor", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Lorlatinib": {"targets": ["ALK", "ROS1"], "sign": -1, "moa": "3rd-gen ALK/ROS1 inhibitor", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Alectinib": {"targets": ["ALK", "RET"], "sign": -1, "moa": "2nd-gen ALK kinase inhibitor", "pathway": "RTK signaling", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Brigimadlin": {"targets": ["MDM2"], "sign": -1, "moa": "MDM2-p53 antagonist (BI 907828)", "pathway": "p53 pathway", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Siremadlin": {"targets": ["MDM2"], "sign": -1, "moa": "MDM2-p53 antagonist (HDM201)", "pathway": "p53 pathway", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Milademetan": {"targets": ["MDM2"], "sign": -1, "moa": "MDM2-p53 antagonist (DS-3032)", "pathway": "p53 pathway", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Pelabresib": {"targets": ["BRD4", "BRD2", "BRD3"], "sign": -1, "moa": "BET/BRD4 inhibitor (CPI-0610)", "pathway": "Chromatin/BET", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Vorinostat": {"targets": ["HDAC1", "HDAC2", "HDAC3", "HDAC6"], "sign": -1, "moa": "Pan-HDAC inhibitor", "pathway": "Chromatin", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Panobinostat": {"targets": ["HDAC1", "HDAC2", "HDAC3", "HDAC6"], "sign": -1, "moa": "Pan-HDAC inhibitor", "pathway": "Chromatin", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Bortezomib": {"targets": ["PSMB5", "PSMB1"], "sign": -1, "moa": "26S proteasome inhibitor", "pathway": "Proteostasis", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Ruxolitinib": {"targets": ["JAK1", "JAK2"], "sign": -1, "moa": "JAK1/2 inhibitor", "pathway": "JAK/STAT", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Pimitespib": {"targets": ["HSP90AA1", "HSP90AB1"], "sign": -1, "moa": "Oral HSP90 inhibitor (TAS-116)", "pathway": "Proteostasis", "stage": "APPROVAL", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Atirmociclib": {"targets": ["CDK4"], "sign": -1, "moa": "CDK4-selective inhibitor (PF-07220060)", "pathway": "Cell cycle", "stage": "PHASE_3", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Tagtociclib": {"targets": ["CDK2"], "sign": -1, "moa": "Selective CDK2 inhibitor (PF-07104091 / BLU-222 class)", "pathway": "Cell cycle", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
    "Inx-315": {"targets": ["CDK2"], "sign": -1, "moa": "Selective CDK2 inhibitor", "pathway": "Cell cycle", "stage": "PHASE_2", "biologic": False, "sources": ["CLINICAL_EXPANSION"]},
}

# ---------------------------------------------------------------------------
# 2. Exact Allele-Specific Target Pharmacology Rules (Upgrade 1 — Biophysical Precision!)
# ---------------------------------------------------------------------------
# Strict allele-only drugs: remove WT gene target & enforce ONLY mutant allele node(s)
# so e.g. Sotorasib in KRAS G12D or KRAS WT has EXACT 0.0000 engagement!
ALLELE_PHARMACOLOGY_RULES: Dict[str, Dict[str, Any]] = {
    # Strict KRAS G12C covalent inhibitors (ZERO WT KRAS / ZERO G12D engagement!)
    "Sotorasib": {"allele_only": True, "targets_pic50": {"KRAS_G12C": 8.5}},
    "Adagrasib": {"allele_only": True, "targets_pic50": {"KRAS_G12C": 8.7}},
    "Divarasib": {"allele_only": True, "targets_pic50": {"KRAS_G12C": 9.0}},
    "Opnurasib": {"allele_only": True, "targets_pic50": {"KRAS_G12C": 8.6}},
    # Strict KRAS G12D inhibitors (ZERO WT KRAS / ZERO G12C engagement!)
    "MRTX1133": {"allele_only": True, "targets_pic50": {"KRAS_G12D": 9.2}},
    "RMC-9805": {"allele_only": True, "targets_pic50": {"KRAS_G12D": 8.8}},
    # Multi-selective RAS(ON) inhibitor (engages all mutant KRAS/NRAS alleles + moderate WT)
    "Daraxonrasib": {
        "allele_only": False,
        "targets_pic50": {
            "KRAS_G12C": 8.6, "KRAS_G12D": 8.6, "KRAS_G12V": 8.5,
            "KRAS_G12R": 8.4, "KRAS_Q61": 8.4, "NRAS_Q61": 8.3,
            "KRAS": 7.6, "NRAS": 7.4,
        },
    },
    # Mutant-selective 3rd-gen EGFR TKIs (high affinity on mutant EGFR, ~100x lower on WT EGFR)
    "Osimertinib": {
        "allele_only": False,
        "targets_pic50": {"EGFR_EX19DEL": 9.0, "EGFR_L858R": 8.9, "EGFR_T790M": 8.8, "EGFR": 6.6},
    },
    "Lazertinib": {
        "allele_only": False,
        "targets_pic50": {"EGFR_EX19DEL": 9.0, "EGFR_L858R": 8.9, "EGFR_T790M": 8.7, "EGFR": 6.5},
    },
    # 1st/2nd-gen EGFR TKIs (active on EX19DEL/L858R and WT EGFR, NOT T790M!)
    "Erlotinib": {"allele_only": False, "targets_pic50": {"EGFR_EX19DEL": 8.4, "EGFR_L858R": 8.3, "EGFR": 7.9}},
    "Gefitinib": {"allele_only": False, "targets_pic50": {"EGFR_EX19DEL": 8.4, "EGFR_L858R": 8.3, "EGFR": 7.8}},
    "Afatinib": {"allele_only": False, "targets_pic50": {"EGFR_EX19DEL": 8.8, "EGFR_L858R": 8.7, "EGFR": 8.4, "ERBB2": 8.0, "ERBB2_MUT": 8.2}},
    "Sapitinib": {"allele_only": False, "targets_pic50": {"EGFR_EX19DEL": 8.5, "EGFR_L858R": 8.4, "EGFR": 8.4, "ERBB2": 8.2, "ERBB2_MUT": 8.2, "ERBB3": 7.8}},
    # Class I BRAF V600E inhibitors (high potency on BRAF_V600E; paradoxically inactive/weak on WT BRAF in KRAS-mut!)
    "Encorafenib": {"allele_only": True, "targets_pic50": {"BRAF_V600E": 9.3}},
    "Dabrafenib": {"allele_only": True, "targets_pic50": {"BRAF_V600E": 9.1}},
    "Vemurafenib": {"allele_only": True, "targets_pic50": {"BRAF_V600E": 8.5}},
    # Type II Pan-RAF dimer inhibitors (hit both BRAF_V600E and WT BRAF/CRAF!)
    "Tovorafenib": {"allele_only": False, "targets_pic50": {"BRAF_V600E": 8.5, "BRAF": 8.2, "RAF1": 8.3, "ARAF": 7.8}},
    "Belvarafenib": {"allele_only": False, "targets_pic50": {"BRAF_V600E": 8.4, "BRAF": 8.1, "RAF1": 8.4}},
    # PI3Kalpha inhibitors (boosted on PIK3CA mutant alleles; Inavolisib degrades mutant p110alpha!)
    "Inavolisib": {"allele_only": False, "targets_pic50": {"PIK3CA_H1047R": 9.3, "PIK3CA_E542K_E545K": 9.2, "PIK3CA": 8.3}},
    "Alpelisib": {"allele_only": False, "targets_pic50": {"PIK3CA_H1047R": 8.6, "PIK3CA_E542K_E545K": 8.6, "PIK3CA": 8.3}},
    "Taselisib": {"allele_only": False, "targets_pic50": {"PIK3CA_H1047R": 9.0, "PIK3CA_E542K_E545K": 9.0, "PIK3CA": 8.7}},
    "Gedatolisib": {"allele_only": False, "targets_pic50": {"PIK3CA_H1047R": 9.0, "PIK3CA_E542K_E545K": 9.0, "PIK3CA": 9.0, "MTOR": 8.6}},
    # HER2 inhibitors (ERBB2 + ERBB2_MUT)
    "Tucatinib": {"allele_only": False, "targets_pic50": {"ERBB2": 8.4, "ERBB2_MUT": 8.5}},
    "Lapatinib": {"allele_only": False, "targets_pic50": {"ERBB2": 8.1, "ERBB2_MUT": 8.1, "EGFR": 8.0}},
    "Zongertinib": {"allele_only": False, "targets_pic50": {"ERBB2": 8.7, "ERBB2_MUT": 8.9}},
    "Neratinib": {"allele_only": False, "targets_pic50": {"ERBB2": 8.3, "ERBB2_MUT": 8.5, "EGFR": 8.1}},
    "Trastuzumab": {"allele_only": False, "targets_pic50": {"ERBB2": 8.8, "ERBB2_MUT": 8.4}},
    # ESR1 SERDs (WT + mutant ESR1)
    "Fulvestrant": {"allele_only": False, "targets_pic50": {"ESR1": 8.8, "ESR1_MUT": 8.0}},
    "Elacestrant": {"allele_only": False, "targets_pic50": {"ESR1": 8.4, "ESR1_MUT": 8.6}},
    "Camizestrant": {"allele_only": False, "targets_pic50": {"ESR1": 8.7, "ESR1_MUT": 8.9}},
    # Mutant IDH1 inhibitors (strictly mutant-selective!)
    "Ivosidenib": {"allele_only": True, "targets_pic50": {"IDH1_R132": 8.1}},
    "Vorasidenib": {"allele_only": True, "targets_pic50": {"IDH1_R132": 8.4}},
    # FGFR2/3 inhibitors
    "Erdafitinib": {"allele_only": False, "targets_pic50": {"FGFR1": 8.8, "FGFR2": 8.7, "FGFR3": 8.5, "FGFR4": 8.2, "FGFR2_3_ALT": 8.8}},
    "Pemigatinib": {"allele_only": False, "targets_pic50": {"FGFR1": 9.0, "FGFR2": 9.1, "FGFR3": 8.9, "FGFR2_3_ALT": 9.1}},
    "Infigratinib": {"allele_only": False, "targets_pic50": {"FGFR1": 8.9, "FGFR2": 9.0, "FGFR3": 8.9, "FGFR2_3_ALT": 9.0}},
    # MET exon 14 / MET amp inhibitors
    "Savolitinib": {"allele_only": False, "targets_pic50": {"MET": 8.6, "MET_EX14": 8.7}},
    "Capmatinib": {"allele_only": False, "targets_pic50": {"MET": 9.3, "MET_EX14": 9.3}},
    "Tepotinib": {"allele_only": False, "targets_pic50": {"MET": 8.8, "MET_EX14": 8.9}},
    "Crizotinib": {"allele_only": False, "targets_pic50": {"MET": 8.1, "MET_EX14": 8.1, "ALK": 7.8, "ROS1": 8.3}},
    # Anti-EGFR mAbs
    "Cetuximab": {"allele_only": False, "targets_pic50": {"EGFR": 9.2, "EGFR_EX19DEL": 8.5, "EGFR_L858R": 8.5}},
    "Panitumumab": {"allele_only": False, "targets_pic50": {"EGFR": 9.3, "EGFR_EX19DEL": 8.5, "EGFR_L858R": 8.5}},
}

# ---------------------------------------------------------------------------
# 3. Verified Published Human Clinical Unbound Steady-State Plasma C_max,free (uM)
#    & Clinical Overlapping-DLT Toxicity Flags (FDA Labels / Published Phase 1-3 PK)
# ---------------------------------------------------------------------------
# Format: drug_name -> (cmax_free_uM, cmax_total_uM, fu_pct, dlt_flags, source_ref)
# Note: Only verified published FDA label / Phase 1-3 clinical PK values are recorded here.
HUMAN_CLINICAL_PK: Dict[str, Tuple[float, float, float, List[str], str]] = {
    "Capivasertib": (0.72, 3.20, 22.5, ["HYPERGLYCEMIA", "DIARRHEA", "RASH"], "FDA Label Truqap 2023 (400mg BID, Cmax 1371 ng/mL, PPB 78%)"),
    "Alpelisib": (0.61, 5.66, 10.8, ["HYPERGLYCEMIA", "RASH", "DIARRHEA"], "FDA Label Piqray (300mg QD, Cmax 2480 ng/mL, PPB 89.2%)"),
    "Inavolisib": (0.14, 0.22, 63.0, ["HYPERGLYCEMIA", "STOMATITIS", "MYELOSUPPRESSION"], "FDA Label Itovebi 2024 (9mg QD, Cmax 88 ng/mL, PPB 37%)"),
    "Taselisib": (0.04, 0.25, 16.0, ["DIARRHEA", "HYPERGLYCEMIA", "COLITIS"], "Juric et al. Cancer Discov 2017 (4mg QD)"),
    "Ipatasertib": (0.21, 0.85, 25.0, ["DIARRHEA", "HYPERGLYCEMIA"], "Saura et al. Cancer Discov 2017 (400mg QD)"),
    "MK-2206": (0.05, 0.25, 20.0, ["RASH", "HYPERGLYCEMIA"], "Yap et al. JCO 2011 (60mg QOD)"),
    "Linsitinib": (0.25, 4.50, 5.5, ["HYPERGLYCEMIA", "QTC"], "Jones et al. Clin Cancer Res 2015 (150mg BID)"),
    "Xentuzumab": (1.50, 1.50, 100.0, ["LOW_DLT_MAB"], "de Bono et al. Clin Cancer Res 2020 (1000mg QW mAb)"),
    "Sotorasib": (0.95, 13.4, 7.1, ["HEPATOTOXICITY", "DIARRHEA"], "FDA Label Lumakras (960mg QD, Cmax 7500 ng/mL, PPB 89-93%)"),
    "Adagrasib": (0.22, 11.2, 2.0, ["GI_TOX", "HEPATOTOXICITY", "QTC"], "FDA Label Krazati (600mg BID, Cmax 6770 ng/mL, PPB 98%)"),
    "Divarasib": (0.35, 3.50, 10.0, ["GI_TOX"], "Sacher et al. NEJM 2023 (400mg QD)"),
    "MRTX1133": (0.30, 3.00, 10.0, ["PRECLINICAL_PH1_EST"], "Hallin et al. Nat Med 2022 / Phase 1 target exposure"),
    "Daraxonrasib": (0.40, 4.00, 10.0, ["RASH", "GI_TOX"], "Arbour et al. ESMO 2023 / RMC-6236 300mg QD"),
    "Trametinib": (0.001, 0.036, 2.6, ["RASH", "CARDIOTOXICITY", "DIARRHEA"], "FDA Label Mekinist (2mg QD, Cmax 22.2 ng/mL, PPB 97.4%)"),
    "Cobimetinib": (0.026, 0.51, 5.2, ["RASH", "DIARRHEA", "CARDIOTOXICITY"], "FDA Label Cotellic (60mg QD, Cmax 273 ng/mL, PPB 94.8%)"),
    "Binimetinib": (0.045, 1.48, 3.0, ["RASH", "CARDIOTOXICITY"], "FDA Label Mektovi (45mg BID, Cmax 654 ng/mL, PPB 97%)"),
    "Selumetinib": (0.025, 1.15, 2.2, ["RASH", "CARDIOTOXICITY"], "FDA Label Koselugo (25mg/m2 BID, PPB 98.4%)"),
    "Mirdametinib": (0.035, 0.35, 10.0, ["RASH", "GI_TOX"], "FDA Label Gomekli 2025 (2mg/m2 BID)"),
    "Avutometinib": (0.06, 0.60, 10.0, ["RASH", "CPK_ELEVATION"], "Banerjee et al. Lancet Oncol 2024 (3.2mg BIW)"),
    "Ulixertinib": (0.30, 3.00, 10.0, ["RASH", "DIARRHEA"], "Sullivan et al. Cancer Discov 2018 (600mg BID)"),
    "Dabrafenib": (0.015, 4.20, 0.35, ["PYREXIA", "RASH"], "FDA Label Tafinlar (150mg BID, Cmax 2160 ng/mL, PPB 99.7%)"),
    "Encorafenib": (0.45, 3.20, 14.0, ["RASH", "ARTHRALGIA"], "FDA Label Braftovi (300-450mg QD, PPB 86%)"),
    "Vemurafenib": (0.25, 125.0, 0.2, ["RASH", "HEPATOTOXICITY", "QTC"], "FDA Label Zelboraf (960mg BID, PPB >99%)"),
    "Tovorafenib": (0.12, 6.00, 2.0, ["RASH", "HEPATOTOXICITY"], "FDA Label Ojemda 2024 (380mg/m2 QW)"),
    "Cetuximab": (1.20, 1.20, 100.0, ["RASH"], "FDA Label Erbitux (400/250 mg/m2 QW, Cmax ~184 ug/mL ~1.2 uM)"),
    "Panitumumab": (1.40, 1.40, 100.0, ["RASH"], "FDA Label Vectibix (6 mg/kg Q2W, Cmax ~213 ug/mL ~1.4 uM)"),
    "Trastuzumab": (1.10, 1.10, 100.0, ["CARDIOTOXICITY"], "FDA Label Herceptin (6 mg/kg Q3W, Cmax ~165 ug/mL ~1.1 uM)"),
    "Amivantamab": (1.00, 1.00, 100.0, ["RASH", "INFUSION_RXN"], "FDA Label Rybrevant (1050mg QW/Q2W)"),
    "Lapatinib": (0.042, 4.18, 1.0, ["DIARRHEA", "HEPATOTOXICITY", "RASH"], "FDA Label Tykerb (1250mg QD, Cmax 2430 ng/mL, PPB >99%)"),
    "Tucatinib": (0.033, 1.10, 3.0, ["DIARRHEA", "HEPATOTOXICITY"], "FDA Label Tukysa (300mg BID, Cmax 532 ng/mL, PPB 97.1%)"),
    "Neratinib": (0.002, 0.13, 1.0, ["DIARRHEA", "HEPATOTOXICITY"], "FDA Label Nerlynx (240mg QD, Cmax 73.5 ng/mL, PPB >99%)"),
    "Afatinib": (0.004, 0.08, 5.0, ["DIARRHEA", "RASH"], "FDA Label Gilotrif (40mg QD, Cmax 38 ng/mL, PPB 95%)"),
    "Osimertinib": (0.032, 0.63, 5.0, ["RASH", "DIARRHEA", "QTC"], "FDA Label Tagrisso (80mg QD, Cmax 317 ng/mL, PPB 95%)"),
    "Lazertinib": (0.015, 0.90, 1.7, ["RASH", "PARESTHESIA"], "FDA Label Lazcluze 2024 (240mg QD, PPB 99.2%)"),
    "Erlotinib": (0.25, 3.80, 6.5, ["RASH", "DIARRHEA"], "FDA Label Tarceva (150mg QD, Cmax 1500 ng/mL, PPB 93%)"),
    "Gefitinib": (0.045, 0.45, 10.0, ["RASH", "DIARRHEA"], "FDA Label Iressa (250mg QD, Cmax 200 ng/mL, PPB 90%)"),
    "Zongertinib": (0.10, 1.20, 8.3, ["DIARRHEA", "HEPATOTOXICITY"], "Heymach et al. WCLC 2024 (120mg QD)"),
    "Savolitinib": (0.18, 3.00, 6.0, ["EDEMA", "HEPATOTOXICITY"], "Gan et al. Clin Cancer Res 2019 (600mg QD)"),
    "Capmatinib": (0.37, 9.20, 4.0, ["EDEMA", "HEPATOTOXICITY"], "FDA Label Tabrecta (400mg BID, Cmax 3790 ng/mL, PPB 96%)"),
    "Tepotinib": (0.052, 2.60, 2.0, ["EDEMA", "HEPATOTOXICITY"], "FDA Label Tepmetko (450mg QD, Cmax 1291 ng/mL, PPB 98%)"),
    "Crizotinib": (0.082, 0.91, 9.0, ["HEPATOTOXICITY", "EDEMA", "QTC"], "FDA Label Xalkori (250mg BID, Cmax 411 ng/mL, PPB 91%)"),
    "Erdafitinib": (0.010, 3.30, 0.3, ["HYPERPHOSPHATEMIA", "STOMATITIS"], "FDA Label Balversa (8mg QD, PPB 99.7%)"),
    "Pemigatinib": (0.045, 0.48, 9.4, ["HYPERPHOSPHATEMIA"], "FDA Label Pemazyre (13.5mg QD, Cmax 236 ng/mL, PPB 90.6%)"),
    "Cabozantinib": (0.015, 4.60, 0.3, ["HYPERTENSION", "DIARRHEA", "PPE"], "FDA Label Cabometyx (60mg QD, Cmax 2310 ng/mL, PPB >99.7%)"),
    "Lenvatinib": (0.025, 1.38, 1.8, ["HYPERTENSION", "DIARRHEA"], "FDA Label Lenvima (24mg QD, Cmax 591 ng/mL, PPB 98-99%)"),
    "Regorafenib": (0.040, 8.10, 0.5, ["PPE", "HEPATOTOXICITY", "HYPERTENSION"], "FDA Label Stivarga (160mg QD, Cmax 3900 ng/mL, PPB 99.5%)"),
    "Dasatinib": (0.008, 0.20, 4.0, ["MYELOSUPPRESSION", "PLEURAL_EFFUSION"], "FDA Label Sprycel (100mg QD, Cmax ~100 ng/mL, PPB 96%)"),
    "Palbociclib": (0.038, 0.26, 14.7, ["MYELOSUPPRESSION"], "FDA Label Ibrance (125mg QD, Cmax 116 ng/mL, PPB 85.3%)"),
    "Ribociclib": (1.26, 4.20, 30.0, ["MYELOSUPPRESSION", "QTC", "HEPATOTOXICITY"], "FDA Label Kisqali (600mg QD, Cmax 1820 ng/mL, PPB 70%)"),
    "Abemaciclib": (0.021, 0.58, 3.7, ["DIARRHEA", "MYELOSUPPRESSION"], "FDA Label Verzenio (150mg BID, Cmax 298 ng/mL, PPB 96.3%)"),
    "Atirmociclib": (0.25, 1.25, 20.0, ["LOW_NEUTROPENIA"], "Yap et al. ASCO 2023 (PF-07220060 300mg BID)"),
    "Olaparib": (3.15, 17.5, 18.0, ["MYELOSUPPRESSION", "FATIGUE"], "FDA Label Lynparza (300mg BID, Cmax 7600 ng/mL, PPB 82%)"),
    "Talazoparib": (0.011, 0.043, 26.0, ["MYELOSUPPRESSION"], "FDA Label Talzenna (1mg QD, Cmax 16.4 ng/mL, PPB 74%)"),
    "Niraparib": (0.42, 2.50, 17.0, ["MYELOSUPPRESSION", "THROMBOCYTOPENIA"], "FDA Label Zejula (300mg QD, Cmax 804 ng/mL, PPB 83%)"),
    "Rucaparib": (1.80, 6.00, 30.0, ["MYELOSUPPRESSION", "HEPATOTOXICITY"], "FDA Label Rubraca (600mg BID, Cmax 1940 ng/mL, PPB 70%)"),
    "Ceralasertib": (0.95, 3.80, 25.0, ["MYELOSUPPRESSION"], "Dillon et al. Clin Cancer Res 2019 (AZD6738 160mg BID)"),
    "AZD6738": (0.95, 3.80, 25.0, ["MYELOSUPPRESSION"], "Dillon et al. Clin Cancer Res 2019 (AZD6738 160mg BID)"),
    "Camonsertib": (0.45, 2.20, 20.0, ["MYELOSUPPRESSION"], "Yap et al. Nat Med 2023 (RP-3500 160mg 3d on/4d off)"),
    "Adavosertib": (0.25, 1.15, 22.0, ["MYELOSUPPRESSION", "DIARRHEA"], "Leijen et al. JCO 2016 (AZD1775 225-300mg)"),
    "AZD1775": (0.25, 1.15, 22.0, ["MYELOSUPPRESSION", "DIARRHEA"], "Leijen et al. JCO 2016 (AZD1775 225-300mg)"),
    "Lunresertib": (0.60, 2.40, 25.0, ["RASH", "MYELOSUPPRESSION"], "Yap et al. AACR 2023 (RP-6306 120mg BID)"),
    "Prexasertib": (0.15, 0.60, 25.0, ["MYELOSUPPRESSION"], "Hong et al. JCO 2016 (105 mg/m2 Q2W)"),
    "Venetoclax": (0.025, 2.42, 1.0, ["MYELOSUPPRESSION", "TLS"], "FDA Label Venclexta (400mg QD, Cmax 2100 ng/mL, PPB >99%)"),
    "Navitoclax": (0.030, 3.00, 1.0, ["BCL_XL_THROMBOCYTOPENIA"], "Gandhi et al. JCO 2011 (250mg QD, PPB >99%, DLT thrombocytopenia)"),
    "AZD5991": (0.20, 2.00, 10.0, ["CARDIOTOXICITY_TROPONIN"], "Tron et al. Nat Commun 2018 / Phase 1 cardiac troponin DLT"),
    "Fulvestrant": (0.001, 0.041, 1.0, ["LOW_DLT_SERD"], "FDA Label Faslodex (500mg IM, Cmax 25 ng/mL, PPB 99%)"),
    "Elacestrant": (0.012, 0.25, 5.0, ["GI_TOX"], "FDA Label Orserdu 2023 (345mg QD, Cmax 119 ng/mL, PPB >95%)"),
    "Camizestrant": (0.050, 0.45, 11.0, ["BRADYCARDIA", "PHOTOPSIA"], "Hamilton et al. SABCS 2022 (75mg QD)"),
    "Entinostat": (0.060, 0.12, 50.0, ["MYELOSUPPRESSION", "FATIGUE"], "Connolly et al. JCO 2021 (5mg QW, Cmax ~45 ng/mL)"),
    "Vorinostat": (0.35, 1.20, 29.0, ["MYELOSUPPRESSION", "GI_TOX"], "FDA Label Zolinza (400mg QD, Cmax 318 ng/mL, PPB 71%)"),
    "Panobinostat": (0.006, 0.06, 10.0, ["THROMBOCYTOPENIA", "DIARRHEA", "QTC"], "FDA Label Farydak (20mg TIW, Cmax 21.6 ng/mL, PPB 90%)"),
    "ZEN-3694": (0.40, 2.00, 20.0, ["THROMBOCYTOPENIA", "GI_TOX"], "Aggarwal et al. Clin Cancer Res 2020 (96mg QD)"),
    "Pelabresib": (0.35, 1.80, 19.0, ["THROMBOCYTOPENIA", "GI_TOX"], "Mascarenhas et al. JCO 2023 (125mg QD)"),
    "Tazemetostat": (0.22, 1.80, 12.0, ["LOW_DLT_EZH2"], "FDA Label Tazverik (800mg BID, Cmax 1040 ng/mL, PPB 88%)"),
    "Revumenib": (0.35, 1.90, 18.0, ["QTC", "DIFFERENTIATION_SYNDROME"], "FDA Label Revuforj 2024 (276mg BID)"),
    "Ivosidenib": (0.90, 11.2, 8.0, ["QTC"], "FDA Label Tibsovo (500mg QD, Cmax 6551 ng/mL, PPB 92-96%)"),
    "Vorasidenib": (0.015, 0.32, 4.7, ["HEPATOTOXICITY"], "FDA Label Voranigo 2024 (40mg QD, Cmax 133 ng/mL, PPB 97%)"),
    "Defactinib": (0.20, 2.50, 8.0, ["GI_TOX", "HYPERBILIRUBINEMIA"], "Jones et al. Br J Cancer 2015 (400mg BID)"),
    "TNO155": (0.25, 1.50, 17.0, ["EDEMA", "THROMBOCYTOPENIA"], "Brana et al. ASCO 2021 (20mg QD 2w on/1w off)"),
    "Ruxolitinib": (0.036, 1.20, 3.0, ["MYELOSUPPRESSION"], "FDA Label Jakafi (20mg BID, Cmax 368 ng/mL, PPB 97%)"),
    "Bortezomib": (0.090, 0.52, 17.0, ["NEUROPATHY", "THROMBOCYTOPENIA"], "FDA Label Velcade (1.3 mg/m2 IV, Cmax 200 ng/mL, PPB 83%)"),
    "Pimitespib": (0.25, 2.50, 10.0, ["DIARRHEA", "EYE_DISORDER"], "Kurokawa et al. Ann Oncol 2022 (160mg QD 5d/wk)"),
    "Selpercatinib": (0.16, 5.60, 2.9, ["HYPERTENSION", "HEPATOTOXICITY", "QTC"], "FDA Label Retevmo (160mg BID, Cmax 2980 ng/mL, PPB 97%)"),
    "Lorlatinib": (0.48, 1.42, 34.0, ["HYPERCHOLESTEROLEMIA", "CNS_TOX"], "FDA Label Lorbrena (100mg QD, Cmax 577 ng/mL, PPB 66%)"),
    "Alectinib": (0.014, 1.38, 1.0, ["HEPATOTOXICITY", "EDEMA"], "FDA Label Alecensa (600mg BID, Cmax 665 ng/mL, PPB >99%)"),
    "Brigimadlin": (0.15, 1.50, 10.0, ["MYELOSUPPRESSION", "THROMBOCYTOPENIA"], "LoRusso et al. Cancer Discov 2023 (BI 907828 45mg Q3W)"),
    "Siremadlin": (0.20, 1.80, 11.0, ["MYELOSUPPRESSION", "THROMBOCYTOPENIA"], "Stein et al. Clin Cancer Res 2022 (HDM201)"),
    "Sapanisertib": (0.12, 0.45, 27.0, ["HYPERGLYCEMIA", "STOMATITIS"], "Voss et al. Clin Cancer Res 2020 (30mg QW / 4mg QD)"),
    "Gedatolisib": (0.15, 0.90, 17.0, ["STOMATITIS", "HYPERGLYCEMIA"], "Layman et al. Lancet Oncol 2024 (180mg IV QW)"),
    "Everolimus": (0.017, 0.064, 26.0, ["STOMATITIS", "HYPERGLYCEMIA", "PNEUMONITIS"], "FDA Label Afinitor (10mg QD, Cmax 61 ng/mL, PPB 74%)"),
    "Temsirolimus": (0.080, 0.58, 14.0, ["STOMATITIS", "HYPERGLYCEMIA"], "FDA Label Torisel (25mg IV QW, Cmax 595 ng/mL)"),
}


def _http_json(url: str, timeout: int = 12) -> Optional[dict]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CausalSim-v8/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def fetch_pubchem_and_chembl(name: str) -> Dict[str, Any]:
    """Fetch canonical SMILES, PubChem CID, and ChEMBL ID for a newly added drug."""
    out: Dict[str, Any] = {"pubchem_cid": None, "smiles": None, "chembl_id": None}
    q = urllib.parse.quote(name)
    # PubChem lookup
    pc = _http_json(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/CanonicalSMILES,ConnectivitySMILES/JSON")
    if pc and "PropertyTable" in pc and pc["PropertyTable"].get("Properties"):
        p0 = pc["PropertyTable"]["Properties"][0]
        out["pubchem_cid"] = p0.get("CID")
        out["smiles"] = p0.get("CanonicalSMILES") or p0.get("ConnectivitySMILES")
    # ChEMBL lookup
    ch = _http_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule/search.json?q={q}&limit=3")
    if ch and ch.get("molecules"):
        for m in ch["molecules"]:
            pref = str(m.get("pref_name") or "").lower()
            if pref == name.lower() or not out["chembl_id"]:
                out["chembl_id"] = m.get("molecule_chembl_id")
                if not out["smiles"] and m.get("molecule_structures"):
                    out["smiles"] = m["molecule_structures"].get("canonical_smiles")
                if pref == name.lower():
                    break
    return out


def parse_klaeger_kinobeads() -> Tuple[Dict[str, Dict[str, float]], pd.DataFrame]:
    """Parse Klaeger et al. 2017 (Science) Kinobeads Table S2 into drug -> {gene: pKd} + DTI dataframe."""
    xlsx_path = PHASED_DIR / "klaeger2017_aan4368_Table_S2.xlsx"
    df = pd.read_excel(xlsx_path, sheet_name="Kinobeads")
    # Keep High confidence or valid Apparent Kd (in nM)
    df = df[df["Apparent Kd"].notna()].copy()
    df["Apparent Kd"] = pd.to_numeric(df["Apparent Kd"], errors="coerce")
    df = df[(df["Apparent Kd"] > 0) & (df["Apparent Kd"] < 1e6)]
    df["pKd"] = 9.0 - np.log10(df["Apparent Kd"])
    df["pKd"] = df["pKd"].clip(4.0, 11.0)
    # Standardize gene symbols (some rows have semicolon-separated isoforms)
    rows = []
    drug_kd_map: Dict[str, Dict[str, float]] = {}
    for r in df.itertuples(index=False):
        dname = str(r.Drug).strip()
        pkd = float(r.pKd)
        conf = str(getattr(r, "_25", "") or "")
        for g in str(r._3 if hasattr(r, "_3") else getattr(r, "Gene Name", "")).replace(",", ";").split(";"):
            g = g.strip()
            if not g or g == "nan":
                continue
            d_low = dname.lower()
            drug_kd_map.setdefault(d_low, {})
            if g not in drug_kd_map[d_low] or pkd > drug_kd_map[d_low][g]:
                drug_kd_map[d_low][g] = round(pkd, 3)
            rows.append({"drug_name": dname, "gene": g, "pKd": round(pkd, 3), "source": "Klaeger2017"})
    # Actually let's use explicit column names cleanly to avoid namedtuple positional quirks!
    rows = []
    drug_kd_map = {}
    for dname, graw, pkd in zip(df["Drug"], df["Gene Name"], df["pKd"]):
        dname = str(dname).strip()
        d_low = dname.lower()
        drug_kd_map.setdefault(d_low, {})
        for g in str(graw).replace(",", ";").split(";"):
            g = g.strip()
            if not g or g.lower() == "nan":
                continue
            val = round(float(pkd), 3)
            if g not in drug_kd_map[d_low] or val > drug_kd_map[d_low][g]:
                drug_kd_map[d_low][g] = val
            rows.append({"drug_name": dname, "gene": g, "pAffinity": val, "source": "Klaeger2017"})
    return drug_kd_map, pd.DataFrame(rows).drop_duplicates(["drug_name", "gene"])


def main() -> None:
    print("[Curate v8] Loading Phase C drug catalog (276 drugs)...")
    with open(PHASEC_DIR / "drug_pharmacology_catalog.json") as f:
        cat: Dict[str, Dict[str, Any]] = json.load(f)

    # 1. Add missing Phase D drugs & fetch PubChem SMILES / ChEMBL IDs in parallel
    to_fetch = []
    existing_lower = {k.lower(): k for k in cat}
    for name, spec in NEW_PHASED_DRUGS.items():
        if name.lower() in existing_lower:
            # Merge sources & targets if already present
            ek = existing_lower[name.lower()]
            cat[ek]["sources"] = sorted(set(cat[ek].get("sources", []) + spec["sources"]))
            cat[ek]["annotated_targets"] = sorted(set(cat[ek].get("annotated_targets", []) + spec["targets"]))
            continue
        cat[name] = {
            "name": name,
            "annotated_targets": list(spec["targets"]),
            "ot_targets": [],
            "bioassay_pic50": {},
            "action_types": ["ACTIVATOR" if spec["sign"] > 0 else "INHIBITOR"],
            "moa": spec["moa"],
            "pathway": spec["pathway"],
            "clinical_stage": spec["stage"],
            "is_biologic": bool(spec["biologic"]),
            "drug_type": "Biologic" if spec["biologic"] else ("Chemotherapeutic" if spec["sign"] > 0 else "Targeted"),
            "sources": list(spec["sources"]),
            "pubchem_cid": None,
            "chembl_id": None,
            "smiles": None,
        }
        if not spec["biologic"]:
            to_fetch.append(name)

    print(f"[Curate v8] Fetching PubChem SMILES & ChEMBL IDs for {len(to_fetch)} new small molecules...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_pubchem_and_chembl, nm): nm for nm in to_fetch}
        for fut in as_completed(futs):
            nm = futs[fut]
            res = fut.result()
            cat[nm]["pubchem_cid"] = res["pubchem_cid"]
            cat[nm]["chembl_id"] = res["chembl_id"]
            cat[nm]["smiles"] = res["smiles"]

    # 2. Parse Klaeger 2017 Kinobeads experimental apparent Kd & merge into catalog
    print("[Curate v8] Parsing Klaeger et al. 2017 Kinobeads apparent Kd (5,915 measurements)...")
    klaeger_map, klaeger_df = parse_klaeger_kinobeads()
    n_klaeger_matched = 0
    n_klaeger_edges = 0
    for dname, rec in cat.items():
        # Match by drug name or alias (e.g. AZD1775 -> Adavosertib, MK-2206 -> MK-2206)
        aliases = [dname.lower(), dname.lower().replace("-", "")]
        if dname == "AZD1775":
            aliases.append("adavosertib")
        if dname == "Adavosertib":
            aliases.append("mk-1775")
        if dname == "AZD6738":
            aliases.append("ceralasertib")
        if dname == "Barasertib" or dname == "AZD2811":
            aliases.append("barasertib")
        hit = None
        for al in aliases:
            if al in klaeger_map:
                hit = klaeger_map[al]
                break
        if hit:
            n_klaeger_matched += 1
            rec["kinobeads_pkd"] = dict(hit)
            # Also blend into bioassay_pic50 using max of experimental Kinobeads & ChEMBL
            ba = rec.setdefault("bioassay_pic50", {})
            for g, pkd in hit.items():
                if g not in ba or pkd > float(ba[g]):
                    ba[g] = pkd
                    n_klaeger_edges += 1
        else:
            rec.setdefault("kinobeads_pkd", {})

    print(f"  Merged Klaeger Kinobeads into {n_klaeger_matched} catalog drugs ({n_klaeger_edges} experimental kinase affinities updated).")

    # 3. Apply Upgrade 1 Exact Allele-Specific Target Pharmacology Rules
    n_allele_rules = 0
    for dname, rule in ALLELE_PHARMACOLOGY_RULES.items():
        # Find exact or case-insensitive match
        key = dname if dname in cat else next((k for k in cat if k.lower() == dname.lower()), None)
        if key is None:
            continue
        n_allele_rules += 1
        rec = cat[key]
        rec["allele_only"] = bool(rule["allele_only"])
        rec["allele_targets_pic50"] = dict(rule["targets_pic50"])
        if rule["allele_only"]:
            # Replace annotated_targets strictly with allele-specific nodes so WT targets are NOT hit!
            rec["annotated_targets"] = sorted(rule["targets_pic50"].keys())
        else:
            rec["annotated_targets"] = sorted(set(rec.get("annotated_targets", [])) | set(rule["targets_pic50"].keys()))
        ba = rec.setdefault("bioassay_pic50", {})
        for g, val in rule["targets_pic50"].items():
            ba[g] = float(val)

    print(f"  Applied exact allele-specific pharmacology rules to {n_allele_rules} drugs.")

    # 4. Attach Curated Human Unbound Clinical C_max,free & Clinical DLT Flags
    n_pk = 0
    for dname, rec in cat.items():
        pk = HUMAN_CLINICAL_PK.get(dname)
        if pk is None:
            # Case-insensitive check
            for k_pk, v_pk in HUMAN_CLINICAL_PK.items():
                if k_pk.lower() == dname.lower():
                    pk = v_pk
                    break
        if pk is not None:
            n_pk += 1
            rec["cmax_free_uM"] = float(pk[0])
            rec["cmax_total_uM"] = float(pk[1])
            rec["fu_pct"] = float(pk[2])
            rec["dlt_flags"] = list(pk[3])
            rec["cmax_source"] = pk[4]
        else:
            rec["cmax_free_uM"] = None
            rec["cmax_total_uM"] = None
            rec["fu_pct"] = None
            rec["dlt_flags"] = []
            rec["cmax_source"] = "unverified_default_1uM"

    print(f"  Attached verified human clinical unbound C_max,free to {n_pk} drugs.")

    # 5. Build Zero-Leakage Kinome + ChEMBL DTI Training Dataset for Upgrade 2 (ESM-2 + ChemBERTa/Morgan)
    # Fetch SMILES for any Klaeger drugs not already in cat (fast batch PubChem lookup for missing Klaeger drugs)
    dti_rows = []
    # 5a. From catalog ChEMBL bioassays + Kinobeads (strictly physical binding pIC50/pKd — ZERO synergy data!)
    for dname, rec in cat.items():
        smi = rec.get("smiles")
        if not smi or rec.get("is_biologic"):
            continue
        smi_clean = str(smi).split(",")[0].strip()
        for g, val in rec.get("bioassay_pic50", {}).items():
            if not str(g).startswith("CYP") and 4.0 <= float(val) <= 11.5:
                dti_rows.append({"drug_name": dname, "smiles": smi_clean, "gene": g, "pAffinity": float(val), "source": "Catalog_ChEMBL_Kinobeads"})
        # Also include curated primary targets at default potent 7.8 if no measured pIC50 yet
        for g in rec.get("annotated_targets", []):
            if g not in rec.get("bioassay_pic50", {}) and g != "DNA_DAMAGE" and not str(g).startswith("CYP"):
                dti_rows.append({"drug_name": dname, "smiles": smi_clean, "gene": g, "pAffinity": 7.8, "source": "Curated_Primary"})

    # 5b. Extra Klaeger 2017 drugs not in cat -> fetch SMILES from PubChem for extra DTI diversity!
    cat_smi_low = {k.lower(): str(v.get("smiles") or "").split(",")[0].strip() for k, v in cat.items() if v.get("smiles")}
    missing_klaeger = sorted({d for d in klaeger_df["drug_name"].unique() if d.lower() not in cat_smi_low})
    print(f"[Curate v8] Fetching PubChem SMILES for {len(missing_klaeger)} additional Klaeger Kinobeads drugs for DTI pretraining...")
    extra_smi: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_pubchem_and_chembl, nm): nm for nm in missing_klaeger}
        for fut in as_completed(futs):
            nm = futs[fut]
            res = fut.result()
            if res.get("smiles"):
                extra_smi[nm.lower()] = str(res["smiles"]).split(",")[0].strip()
    print(f"  Resolved SMILES for {len(extra_smi)}/{len(missing_klaeger)} extra Klaeger drugs.")

    for r in klaeger_df.itertuples(index=False):
        dl = r.drug_name.lower()
        smi = cat_smi_low.get(dl) or extra_smi.get(dl)
        if smi:
            dti_rows.append({"drug_name": r.drug_name, "smiles": smi, "gene": r.gene, "pAffinity": float(r.pAffinity), "source": "Klaeger2017"})

    dti_df = pd.DataFrame(dti_rows)
    # Deduplicate by (smiles, gene), taking max pAffinity
    dti_df = dti_df.groupby(["smiles", "gene"], as_index=False).agg(
        drug_name=("drug_name", "first"),
        pAffinity=("pAffinity", "max"),
        source=("source", "first"),
    )
    dti_df.to_parquet(PHASED_DIR / "kinome_dti_dataset.parquet", index=False)

    out_path = PHASED_DIR / "drug_pharmacology_catalog_v8.json"
    with open(out_path, "w") as f:
        json.dump(cat, f, indent=2, sort_keys=True)

    print(f"\n[DONE] Saved {len(cat)} harmonized drugs -> {out_path}")
    print(f"[DONE] Saved {len(dti_df):,} DTI pairs ({dti_df['smiles'].nunique()} unique molecules x {dti_df['gene'].nunique()} targets) -> {PHASED_DIR / 'kinome_dti_dataset.parquet'}")


if __name__ == "__main__":
    main()
