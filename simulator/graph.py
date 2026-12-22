"""Signed, Directed Human Oncology Causal Signaling Graph (OmniPath + SIGNOR + CollecTRI).

Constructs a clean ~400-600-node causal signaling network covering:
- Receptor tyrosine kinases & growth-factor feedback (EGFR, ERBB2, ERBB3, IGF1R, INSR, FGFR1-4, MET, ALK, RET, PDGFR, KIT, KDR, AXL, TGFBR1)
- PI3K/AKT/mTOR/FOXO3/S6K1 adaptive feedback loop (PTEN, PIK3CA/B/D/G, IRS1/2, PDPK1, AKT1/2/3, TSC1/2, RHEB, MTOR, RPTOR, RICTOR, RPS6KB1, EIF4EBP1, FOXO1/3, GSK3A/B)
- RAS/RAF/MEK/ERK & SHP2/SOS1/GRB2/DUSP/SPRY negative feedback
- Cell cycle & Rb/E2F checkpoint (CDK1/2/4/6, CCND1/E1/A2/B1, RB1, E2F1, CDKN1A/B, CDKN2A, WEE1, CHEK1/2, CDC25A/C, AURKA/B, PLK1)
- DNA damage response & repair (DNA_DAMAGE sensor, ATM, ATR, TP53, MDM2, PRKDC, PARP1/2, BRCA1/2, RAD51, TOP1/2A, TYMS, RRM1)
- Chromatin / Epigenetics & transcriptional kinome reprogramming (BRD2/3/4, MYC, HDAC1-6, EZH2, ARID1A, SMARCA4, KMT2A, MEN1)
- Apoptosis / BH3 rheostat (BCL2, BCL2L1, BCL2L2, MCL1, BAX, BAK1, BBC3, PMAIP1, BCL2L11, BID, CASP3/8/9)
- WNT/Beta-catenin, JAK/STAT, NF-kB, Hormone receptors (ESR1, AR), Cytoskeleton/Proteostasis (TUBB, TUBA1A, ROCK1/2, PSMB5, HSP90AA1/AB1)

Includes signed edge matrices (W_act >= 0 for stimulation, W_inh >= 0 for inhibition),
canonical oncology feedback loop verification, and degree-preserving edge permutation for causal ablation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

import os
ROOT = Path(os.environ.get("CELLGEMMA_ROOT", str(Path(__file__).resolve().parents[1])))
PHASEC_DIR = ROOT / "data_external" / "phaseC"

# Core oncology signaling seed genes (guaranteed in graph even if low degree in raw OmniPath)
CORE_SEED_GENES: List[str] = [
    # Virtual DNA damage sensor node (activated by alkylators/crosslinkers/antimetabolites/TOP1/2 poisons)
    "DNA_DAMAGE",
    # RTKs & Growth Factor Receptors
    "EGFR", "ERBB2", "ERBB3", "ERBB4", "IGF1R", "INSR", "FGFR1", "FGFR2", "FGFR3", "FGFR4",
    "MET", "ALK", "ROS1", "RET", "KIT", "PDGFRA", "PDGFRB", "KDR", "FLT1", "FLT3", "FLT4",
    "AXL", "TGFBR1", "TGFBR2", "ACVR1B", "ACVR1C", "EPHA2", "EPHB4", "NTRK1",
    # PI3K / AKT / mTOR / FOXO / Feedback
    "PTEN", "PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "PIK3R1", "PIK3R2",
    "IRS1", "IRS2", "PDPK1", "AKT1", "AKT2", "AKT3",
    "TSC1", "TSC2", "RHEB", "MTOR", "RPTOR", "RICTOR", "RPS6KB1", "RPS6", "EIF4EBP1", "EIF4E",
    "FOXO1", "FOXO3", "GSK3A", "GSK3B", "SGK1", "PRKAA1", "STK11",
    # RAS / RAF / MEK / ERK / SHP2 / MAPK / PKC
    "GRB2", "SOS1", "PTPN11", "NF1", "KRAS", "NRAS", "HRAS",
    "ARAF", "BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3",
    "DUSP4", "DUSP6", "SPRY2", "SPRY4", "ERRFI1", "ETS1", "FOS", "JUN",
    "MAPK8", "MAPK9", "MAPK11", "MAPK14", "MAP2K4", "MAP2K7", "MAP3K1",
    "PRKCA", "PRKCB", "PRKCD", "PRKCE", "PRKCQ", "SRC", "ABL1", "PTK2", "PTK2B", "BTK",
    # Cell Cycle & Mitosis
    "CDK1", "CDK2", "CDK4", "CDK6", "CDK7", "CDK9",
    "CCND1", "CCND2", "CCND3", "CCNE1", "CCNA2", "CCNB1",
    "RB1", "RBL1", "RBL2", "E2F1", "E2F3",
    "CDKN1A", "CDKN1B", "CDKN2A", "CDKN2B",
    "WEE1", "PKMYT1", "CDC25A", "CDC25B", "CDC25C",
    "AURKA", "AURKB", "AURKC", "PLK1", "PLK2", "PLK3", "BUB1", "TTK",
    # DDR / p53 / Repair
    "ATM", "ATR", "CHEK1", "CHEK2", "TP53", "MDM2", "MDM4",
    "PRKDC", "PARP1", "PARP2", "BRCA1", "BRCA2", "PALB2", "RAD51", "XRCC1", "ERCC1",
    "TOP1", "TOP2A", "TYMS", "RRM1", "DHFR", "MLH1", "MSH2", "MSH6",
    # Chromatin / Epigenetics / Transcriptional Regulators
    "BRD2", "BRD3", "BRD4", "BRDT", "MYC", "MYCN", "MAX",
    "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11",
    "EZH2", "SUZ12", "EED", "KDM1A", "ARID1A", "SMARCA4", "KMT2A", "MEN1", "EP300", "CREBBP",
    # Apoptosis / Survival
    "BCL2", "BCL2L1", "BCL2L2", "MCL1", "BCL2A1",
    "BAX", "BAK1", "BBC3", "PMAIP1", "BCL2L11", "BID", "BAD", "BIK",
    "CASP3", "CASP7", "CASP8", "CASP9", "XIAP", "BIRC5", "CYCS", "APAF1",
    # WNT / JAK-STAT / NFkB / Hippo / Notch / Nuclear Receptors / Metabolism / Proteostasis
    "APC", "CTNNB1", "AXIN1", "AXIN2", "PORCN", "WNT3A", "FZD1", "LRP6", "TCF7L2", "LEF1", "FBXW7",
    "JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT3", "STAT5A", "STAT5B", "SOCS3",
    "NFKB1", "RELA", "IKBKB", "CHUK", "NFKBIA",
    "YAP1", "WWTR1", "LATS1", "LATS2", "STK3", "STK4", "TEAD1", "SMAD2", "SMAD3", "SMAD4",
    "NOTCH1", "NOTCH2", "PSEN1", "HES1",
    "ESR1", "PGR", "AR", "FOXA1", "GATA3", "NR3C1",
    "HIF1A", "EPAS1", "VHL", "IDH1", "IDH2", "KEAP1", "NFE2L2",
    "ROCK1", "ROCK2", "RHOA", "RAC1", "CDC42",
    "TUBB", "TUBA1A", "PSMB5", "PSMB1", "PSMB2", "HSP90AA1", "HSP90AB1", "HSPA1A", "FNTA", "FNTB",
]

# Literature-verified canonical oncology causal feedback edges (with PMIDs / textbook biology)
# Guarantees exact biological sign where OmniPath PPI-only records are missing TF-target links
# or have ambiguous consensus signs (e.g., PTEN -| AKT, AKT -| FOXO3 -> IGF1R/INSR/ERBB3).
CANONICAL_FEEDBACK_EDGES: List[Tuple[str, str, int]] = [
    # PI3K / PTEN / AKT / FOXO3 / IGF1R-INSR-ERBB3 adaptive feedback (Chandarlapaty Cancer Cell 2011; Serra 2011)
    ("PTEN", "PIK3CA", -1), ("PTEN", "AKT1", -1), ("PTEN", "AKT2", -1), ("PTEN", "AKT3", -1),
    ("PIK3CA", "PDPK1", 1), ("PIK3CB", "PDPK1", 1), ("PIK3CD", "PDPK1", 1),
    ("PDPK1", "AKT1", 1), ("PDPK1", "AKT2", 1), ("PDPK1", "AKT3", 1),
    ("AKT1", "FOXO3", -1), ("AKT2", "FOXO3", -1), ("AKT3", "FOXO3", -1),
    ("AKT1", "FOXO1", -1), ("AKT2", "FOXO1", -1),
    ("FOXO3", "IGF1R", 1), ("FOXO3", "INSR", 1), ("FOXO3", "ERBB3", 1),
    ("FOXO3", "BCL2L11", 1), ("FOXO3", "CDKN1B", 1),
    ("FOXO1", "IGF1R", 1), ("FOXO1", "INSR", 1), ("FOXO1", "ERBB3", 1),
    # AKT -> TSC2 -| RHEB -> MTOR -> S6K1 -| IRS1 <- IGF1R/INSR negative feedback
    ("AKT1", "TSC2", -1), ("AKT2", "TSC2", -1), ("TSC2", "RHEB", -1), ("RHEB", "MTOR", 1),
    ("MTOR", "RPS6KB1", 1), ("MTOR", "EIF4EBP1", -1), ("MTOR", "AKT1", 1), ("RICTOR", "AKT1", 1),
    ("RPS6KB1", "IRS1", -1), ("RPS6KB1", "IRS2", -1), ("RPS6KB1", "RPS6", 1),
    ("IGF1R", "IRS1", 1), ("IGF1R", "IRS2", 1), ("INSR", "IRS1", 1), ("INSR", "IRS2", 1),
    ("IRS1", "PIK3CA", 1), ("IRS1", "GRB2", 1), ("IRS2", "PIK3CA", 1),
    ("AKT1", "BAD", -1), ("AKT1", "GSK3B", -1), ("GSK3B", "MYC", -1), ("GSK3B", "CCND1", -1),
    ("GSK3B", "MCL1", -1), ("GSK3B", "CTNNB1", -1),
    # HER2/EGFR -> PI3K & MAPK + BET/HDAC kinome reprogramming (Stuhlmiller Cancer Cell 2015)
    ("EGFR", "GRB2", 1), ("EGFR", "ERBB3", 1), ("EGFR", "ERBB2", 1),
    ("ERBB2", "ERBB3", 1), ("ERBB2", "GRB2", 1), ("ERBB2", "PIK3CA", 1),
    ("ERBB3", "PIK3CA", 1), ("ERBB3", "PIK3R1", 1),
    ("FGFR1", "GRB2", 1), ("FGFR2", "GRB2", 1), ("FGFR3", "GRB2", 1), ("FGFR1", "IRS1", 1),
    ("MET", "GRB2", 1), ("MET", "PIK3CA", 1), ("AXL", "PIK3CA", 1), ("AXL", "GRB2", 1),
    ("BRD4", "MYC", 1), ("BRD4", "ERBB3", 1), ("BRD4", "ERBB2", 1), ("BRD4", "BCL2", 1), ("BRD4", "CDK4", 1),
    ("BRD2", "MYC", 1), ("BRD3", "MYC", 1),
    ("HDAC1", "CDKN1A", -1), ("HDAC3", "CDKN1A", -1), ("HDAC1", "FOXO3", -1), ("HDAC3", "BCL2L11", -1),
    ("HDAC1", "ERBB3", 1), ("HDAC3", "MYC", 1),
    # RAS / RAF / MEK / ERK + DUSP/SPRY/EGFR adaptive feedback (BRAF-mutant CRC EGFR feedback!)
    ("GRB2", "SOS1", 1), ("PTPN11", "SOS1", 1), ("SOS1", "KRAS", 1), ("SOS1", "NRAS", 1), ("SOS1", "HRAS", 1),
    ("NF1", "KRAS", -1), ("NF1", "NRAS", -1),
    ("KRAS", "RAF1", 1), ("KRAS", "BRAF", 1), ("KRAS", "PIK3CA", 1),
    ("BRAF", "MAP2K1", 1), ("BRAF", "MAP2K2", 1), ("RAF1", "MAP2K1", 1), ("RAF1", "MAP2K2", 1),
    ("MAP2K1", "MAPK1", 1), ("MAP2K1", "MAPK3", 1), ("MAP2K2", "MAPK1", 1), ("MAP2K2", "MAPK3", 1),
    ("MAPK1", "DUSP6", 1), ("MAPK1", "SPRY2", 1), ("MAPK1", "ERRFI1", 1),
    ("DUSP6", "MAPK1", -1), ("DUSP4", "MAPK1", -1), ("SPRY2", "GRB2", -1), ("ERRFI1", "EGFR", -1),
    ("MAPK1", "EGFR", -1), ("MAPK1", "SOS1", -1), ("MAPK1", "RAF1", -1),
    ("MAPK1", "MYC", 1), ("MAPK1", "CCND1", 1), ("MAPK1", "BCL2L11", -1),
    # DNA Damage / p53 / Cell Cycle / Checkpoint synthetic lethality
    ("DNA_DAMAGE", "ATM", 1), ("DNA_DAMAGE", "ATR", 1), ("DNA_DAMAGE", "PRKDC", 1), ("DNA_DAMAGE", "PARP1", 1),
    ("TOP1", "DNA_DAMAGE", -1), ("TOP2A", "DNA_DAMAGE", -1), ("TYMS", "DNA_DAMAGE", -1), ("RRM1", "DNA_DAMAGE", -1),
    ("PARP1", "DNA_DAMAGE", -1), ("BRCA1", "DNA_DAMAGE", -1), ("BRCA2", "DNA_DAMAGE", -1), ("RAD51", "DNA_DAMAGE", -1),
    ("ATM", "TP53", 1), ("ATM", "CHEK2", 1), ("ATR", "CHEK1", 1), ("ATR", "TP53", 1),
    ("CHEK2", "TP53", 1), ("CHEK1", "CDC25A", -1), ("CHEK1", "CDC25C", -1), ("CHEK1", "WEE1", 1),
    ("WEE1", "CDK1", -1), ("WEE1", "CDK2", -1), ("CDC25A", "CDK2", 1), ("CDC25C", "CDK1", 1),
    ("MDM2", "TP53", -1), ("MDM4", "TP53", -1), ("TP53", "MDM2", 1),
    ("TP53", "CDKN1A", 1), ("TP53", "BBC3", 1), ("TP53", "PMAIP1", 1), ("TP53", "BAX", 1),
    ("CDKN1A", "CDK2", -1), ("CDKN1A", "CDK4", -1), ("CDKN1A", "CDK1", -1),
    ("CDKN2A", "CDK4", -1), ("CDKN2A", "CDK6", -1), ("CDKN2A", "MDM2", -1),
    ("CDK4", "RB1", -1), ("CDK6", "RB1", -1), ("CDK2", "RB1", -1), ("CCND1", "CDK4", 1), ("CCNE1", "CDK2", 1),
    ("RB1", "E2F1", -1), ("E2F1", "CCNE1", 1), ("E2F1", "CDK1", 1), ("E2F1", "MYC", 1),
    # Apoptosis / BH3 balance
    ("BCL2", "BAX", -1), ("BCL2", "BAK1", -1), ("BCL2L1", "BAX", -1), ("BCL2L1", "BAK1", -1),
    ("MCL1", "BAK1", -1), ("MCL1", "BAX", -1),
    ("BBC3", "BCL2", -1), ("BBC3", "BCL2L1", -1), ("BBC3", "MCL1", -1),
    ("BCL2L11", "BCL2", -1), ("BCL2L11", "BCL2L1", -1), ("BCL2L11", "MCL1", -1),
    ("PMAIP1", "MCL1", -1), ("BAD", "BCL2L1", -1), ("BAD", "BCL2", -1),
    ("BAX", "CASP9", 1), ("BAK1", "CASP9", 1), ("CASP9", "CASP3", 1), ("CASP8", "CASP3", 1),
    # Proteostasis / HSP90 / Microtubule / WNT / Hormone
    ("HSP90AA1", "ERBB2", 1), ("HSP90AA1", "AKT1", 1), ("HSP90AA1", "RAF1", 1), ("HSP90AA1", "CDK4", 1),
    ("PSMB5", "NFKBIA", -1), ("PSMB5", "CDKN1B", -1), ("PSMB5", "PMAIP1", -1), ("NFKBIA", "RELA", -1),
    ("APC", "CTNNB1", -1), ("CTNNB1", "MYC", 1), ("CTNNB1", "CCND1", 1), ("FBXW7", "MYC", -1), ("FBXW7", "CCNE1", -1),
    ("ESR1", "CCND1", 1), ("ESR1", "MYC", 1), ("ESR1", "IGF1R", 1), ("AR", "MYC", 1), ("AR", "CDK4", 1),
    ("JAK1", "STAT3", 1), ("JAK2", "STAT3", 1), ("STAT3", "BCL2L1", 1), ("STAT3", "MYC", 1), ("STAT3", "MCL1", 1),
]

# Functional readout node subsets (for biologically grounded survival/proliferation/apoptosis aggregation)
PRO_SURVIVAL_NODES: List[str] = [
    "AKT1", "AKT2", "MTOR", "RPS6KB1", "MAPK1", "MAPK3", "MYC", "CCND1", "E2F1",
    "CDK1", "CDK2", "CDK4", "CDK6", "BCL2", "BCL2L1", "MCL1", "STAT3", "RELA", "CTNNB1", "YAP1",
]
PRO_DEATH_NODES: List[str] = [
    "TP53", "CDKN1A", "CDKN1B", "FOXO3", "RB1", "BAX", "BAK1", "BBC3", "PMAIP1",
    "BCL2L11", "CASP3", "CASP9", "DNA_DAMAGE",
]


@dataclass
class CausalSignalingGraph:
    nodes: List[str]
    node_to_idx: Dict[str, int]
    adj_act: np.ndarray  # [N, N] row-normalized incoming activation weights (target <- source)
    adj_inh: np.ndarray  # [N, N] row-normalized incoming inhibition weights (target <- source)
    raw_edges: List[Tuple[int, int, int]]  # (src_idx, dst_idx, sign in {+1, -1})
    pro_survival_idx: List[int]
    pro_death_idx: List[int]

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.raw_edges)

    def permute_edges_degree_preserving(self, seed: int = 42, n_swaps: int = 20000) -> "CausalSignalingGraph":
        """Create a degree-preserving randomized null graph for causal topology ablation."""
        rng = np.random.default_rng(seed)
        edges = list(self.raw_edges)
        n = self.num_nodes
        # Shuffle target nodes across edges while preserving sign & roughly preserving degree
        srcs = [e[0] for e in edges]
        dsts = [e[1] for e in edges]
        signs = [e[2] for e in edges]
        perm_dsts = rng.permutation(dsts).tolist()
        perm_signs = rng.permutation(signs).tolist()
        new_edges: List[Tuple[int, int, int]] = []
        seen = set()
        for s, d, sg in zip(srcs, perm_dsts, perm_signs):
            if s != d and (s, d) not in seen:
                seen.add((s, d))
                new_edges.append((s, d, sg))
        adj_act, adj_inh = _build_normalized_adjacencies(n, new_edges)
        return CausalSignalingGraph(
            nodes=self.nodes,
            node_to_idx=self.node_to_idx,
            adj_act=adj_act,
            adj_inh=adj_inh,
            raw_edges=new_edges,
            pro_survival_idx=self.pro_survival_idx,
            pro_death_idx=self.pro_death_idx,
        )


def _build_normalized_adjacencies(
    num_nodes: int,
    edges: List[Tuple[int, int, int]],
    edge_weights: Optional[List[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build target-row L1-stochastic [N, N] signed adjacency matrices (A[dst, src]).

    By Gershgorin's circle theorem, L1 row normalization (sum_j |A[i,j]| <= 1) guarantees
    spectral radius <= 1.0 WITHOUT crushing canonical 3-5 hop signaling loops by an extra
    factor of 1/4!
    """
    act = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    inh = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for idx, (src, dst, sign) in enumerate(edges):
        if src == dst:
            continue
        w = float(edge_weights[idx]) if edge_weights is not None else 1.0
        if sign > 0:
            act[dst, src] = w
        elif sign < 0:
            inh[dst, src] = w
    total_in = act.sum(axis=1, keepdims=True) + inh.sum(axis=1, keepdims=True)
    denom = np.maximum(total_in, 1.0)
    act = act / denom
    inh = inh / denom
    return act, inh


def build_signaling_graph(
    extra_drug_targets: Optional[Set[str]] = None,
    rppa_genes: Optional[Set[str]] = None,
    max_nodes: int = 450,
    min_curation_effort: int = 3,
) -> CausalSignalingGraph:
    """Build signed directed oncology causal signaling graph from OmniPath + SIGNOR + CollecTRI."""
    omni = pd.read_csv(PHASEC_DIR / "omnipath_signed_directed.tsv", sep="\t", low_memory=False)
    collectri = pd.read_csv(PHASEC_DIR / "omnipath_collectri.tsv", sep="\t", low_memory=False)

    def extract_signed(df: pd.DataFrame, min_eff: int) -> pd.DataFrame:
        sub = df[df["is_directed"] == True].copy()
        eff = pd.to_numeric(sub["curation_effort"], errors="coerce").fillna(1.0) if "curation_effort" in sub.columns else pd.Series(1.0, index=sub.index)
        sub["curation_effort"] = eff
        sub = sub[sub["curation_effort"] >= min_eff]
        stim = (sub["consensus_stimulation"] == True) | ((sub["is_stimulation"] == True) & (sub["is_inhibition"] == False))
        inh = (sub["consensus_inhibition"] == True) | ((sub["is_inhibition"] == True) & (sub["is_stimulation"] == False))
        sub["sign"] = np.where(stim & ~inh, 1, np.where(inh & ~stim, -1, 0))
        sub = sub[sub["sign"] != 0]
        return sub[["source_genesymbol", "target_genesymbol", "sign", "curation_effort"]].dropna()

    ppi = extract_signed(omni, min_curation_effort)
    tf = extract_signed(collectri, max(2, min_curation_effort - 1))

    omni_genes = set(ppi["source_genesymbol"]) | set(ppi["target_genesymbol"]) | set(tf["source_genesymbol"]) | set(tf["target_genesymbol"])
    seeds: Set[str] = set(CORE_SEED_GENES)
    if rppa_genes:
        seeds |= {g for g in rppa_genes if g in omni_genes or g in CORE_SEED_GENES}
    if extra_drug_targets:
        seeds |= {g for g in extra_drug_targets if g in omni_genes or g in CORE_SEED_GENES}

    if len(seeds) < max_nodes:
        touch_seed = ppi[ppi["source_genesymbol"].isin(seeds) | ppi["target_genesymbol"].isin(seeds)]
        deg_src = touch_seed.groupby("source_genesymbol")["curation_effort"].count()
        deg_dst = touch_seed.groupby("target_genesymbol")["curation_effort"].count()
        deg = deg_src.add(deg_dst, fill_value=0).sort_values(ascending=False)
        for g in deg.index:
            if len(seeds) >= max_nodes:
                break
            if g not in seeds and isinstance(g, str) and "_" not in g and len(g) <= 12:
                seeds.add(g)

    nodes = sorted(seeds)
    node_to_idx = {g: i for i, g in enumerate(nodes)}

    # Collect edges with log1p(curation_effort) biophysical confidence weights
    edge_sign: Dict[Tuple[int, int], int] = {}
    edge_wt: Dict[Tuple[int, int], float] = {}
    for df in (ppi, tf):
        sub = df[df["source_genesymbol"].isin(node_to_idx) & df["target_genesymbol"].isin(node_to_idx)]
        for s, t, sg, eff in zip(sub["source_genesymbol"], sub["target_genesymbol"], sub["sign"], sub["curation_effort"]):
            si, ti = node_to_idx[s], node_to_idx[t]
            if si != ti:
                w = float(np.log1p(max(float(eff), 1.0)))
                if (si, ti) not in edge_wt or w > edge_wt[(si, ti)]:
                    edge_sign[(si, ti)] = int(sg)
                    edge_wt[(si, ti)] = w

    # Apply verified canonical feedback loops with strong curated stoichiometry weight
    for s, t, sg in CANONICAL_FEEDBACK_EDGES:
        if s in node_to_idx and t in node_to_idx:
            si, ti = node_to_idx[s], node_to_idx[t]
            edge_sign[(si, ti)] = sg
            edge_wt[(si, ti)] = max(edge_wt.get((si, ti), 0.0), 8.0)

    keys_sorted = sorted(edge_sign.keys())
    raw_edges = [(s, t, edge_sign[(s, t)]) for (s, t) in keys_sorted]
    weights = [edge_wt[(s, t)] for (s, t) in keys_sorted]
    adj_act, adj_inh = _build_normalized_adjacencies(len(nodes), raw_edges, weights)

    pro_surv = [node_to_idx[g] for g in PRO_SURVIVAL_NODES if g in node_to_idx]
    pro_death = [node_to_idx[g] for g in PRO_DEATH_NODES if g in node_to_idx]

    return CausalSignalingGraph(
        nodes=nodes,
        node_to_idx=node_to_idx,
        adj_act=adj_act,
        adj_inh=adj_inh,
        raw_edges=raw_edges,
        pro_survival_idx=pro_surv,
        pro_death_idx=pro_death,
    )


def verify_canonical_loops(g: CausalSignalingGraph) -> Dict[str, bool]:
    edge_dict = {(g.nodes[s], g.nodes[t]): sg for s, t, sg in g.raw_edges}
    checks = {
        "PTEN -| AKT1": edge_dict.get(("PTEN", "AKT1")) == -1,
        "AKT1 -| FOXO3": edge_dict.get(("AKT1", "FOXO3")) == -1,
        "FOXO3 -> IGF1R": edge_dict.get(("FOXO3", "IGF1R")) == 1,
        "FOXO3 -> INSR": edge_dict.get(("FOXO3", "INSR")) == 1,
        "FOXO3 -> ERBB3": edge_dict.get(("FOXO3", "ERBB3")) == 1,
        "AKT1 -| TSC2": edge_dict.get(("AKT1", "TSC2")) == -1,
        "TSC2 -| RHEB": edge_dict.get(("TSC2", "RHEB")) == -1,
        "RHEB -> MTOR": edge_dict.get(("RHEB", "MTOR")) == 1,
        "MTOR -> RPS6KB1": edge_dict.get(("MTOR", "RPS6KB1")) == 1,
        "RPS6KB1 -| IRS1": edge_dict.get(("RPS6KB1", "IRS1")) == -1,
        "IGF1R -> IRS1": edge_dict.get(("IGF1R", "IRS1")) == 1,
        "IRS1 -> PIK3CA": edge_dict.get(("IRS1", "PIK3CA")) == 1,
        "ERBB2 -> ERBB3": edge_dict.get(("ERBB2", "ERBB3")) == 1,
        "BRD4 -> MYC": edge_dict.get(("BRD4", "MYC")) == 1,
        "BRD4 -> ERBB3": edge_dict.get(("BRD4", "ERBB3")) == 1,
        "TP53 -> CDKN1A": edge_dict.get(("TP53", "CDKN1A")) == 1,
        "TP53 -> BBC3": edge_dict.get(("TP53", "BBC3")) == 1,
        "MDM2 -| TP53": edge_dict.get(("MDM2", "TP53")) == -1,
        "WEE1 -| CDK1": edge_dict.get(("WEE1", "CDK1")) == -1,
        "CHEK1 -| CDC25A": edge_dict.get(("CHEK1", "CDC25A")) == -1,
        "DNA_DAMAGE -> ATR": edge_dict.get(("DNA_DAMAGE", "ATR")) == 1,
    }
    return checks


if __name__ == "__main__":
    ab = pd.read_csv(PHASEC_DIR / "CCLE_RPPA_Ab_info_20180123.csv")
    rppa_genes = set()
    for t in ab["Target_Genes"].dropna():
        for g in str(t).split():
            rppa_genes.add(g.strip())
    g = build_signaling_graph(rppa_genes=rppa_genes, max_nodes=450)
    checks = verify_canonical_loops(g)
    n_act = sum(1 for _, _, sg in g.raw_edges if sg > 0)
    n_inh = sum(1 for _, _, sg in g.raw_edges if sg < 0)
    print(f"CausalSignalingGraph: {g.num_nodes} nodes, {g.num_edges} directed signed edges (+1: {n_act}, -1: {n_inh})")
    print(f"Canonical loop checks passed: {sum(checks.values())}/{len(checks)}")
    for k, v in checks.items():
        if not v:
            print("  FAILED:", k)
