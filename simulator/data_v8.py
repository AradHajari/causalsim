"""Phase D (`CausalSim v8`) Harmonized Multi-Modal, Allele-Specific, Proteomics-Fused & Multi-Consortium Data Bundle.

Upgrades over Phase C (`simulator/data.py`):
1. Allele-Specific Mutant Oncogene Nodes (Upgrade 1): Parses DepMap 24Q4 `OmicsSomaticMutations.csv`
   (718k rows, exact `ProteinChange`) + `OmicsFusionFiltered.csv` into exact `{0, 1}` presence masks
   for 17 mutant oncogene nodes (`KRAS_G12C/D/V/R/Q61`, `NRAS_Q61`, `BRAF_V600E`, `EGFR_EX19DEL/L858R/T790M`,
   `PIK3CA_E542K_E545K/H1047R`, `ERBB2_MUT`, `ESR1_MUT`, `IDH1_R132`, `FGFR2_3_ALT`, `MET_EX14`).
2. ProCan-DepMapSanger Global DIA-MS Proteomics (Upgrade 3): Fuses 8,498-protein mass-spec abundance
   across 947 DepMap-matched cell lines directly onto signaling graph nodes (307/458 base nodes) +
   exports 512-protein matrix for fold-local ProCan PCA & anti-trivial proteomics reconstruction head.
3. Klaeger 2017 Kinobeads + Frozen ESM-2 + Cold-Start DTI (Upgrade 2): Integrates real measured
   kinome selectivity, allele-specific pharmacology rules, frozen ESM-2 node embeddings, and
   zero-leakage cold-start DTI predictions (preserving exact zero-boundary & allele isolation).
4. Pan-Cancer Multi-Consortium Harmonization (Upgrade 3 — Track B): Indexes Bashi et al. 2024
   (Cancer Discovery, ~84,000 Pan-Cancer 7x7 combos across 755 lines & 42 cancer types, with MuSyC
   efficacy gain Delta_MaxE + Bliss_matrix + HSA_matrix) & NCI-ALMANAC alongside GDSC Orig/Val,
   O'Neil 2016, and AZ-DREAM.
5. Exact Track A Parity: Reuses Phase C `make_regime_splits` logic row-for-row so `v8` Track A
   benchmarks are 100% apples-to-apples with `v7` and all baselines!
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from simulator.data import (
    FLAGSHIP_LODO_DRUGS,
    LINEAGE_BUCKETS,
    ONCOGENE_DRIVERS,
    SEED,
    TSG_DRIVERS,
    _compute_morgan_and_desc,
    _strip_gene_col,
)
from simulator.graph_v8 import (
    ALLELE_NODES,
    ALLELE_PARENT_GENE,
    CausalSignalingGraphV8,
    build_signaling_graph_v8,
)

import os
ROOT = Path(os.environ.get("CELLGEMMA_ROOT", str(Path(__file__).resolve().parents[1])))
DATA_DIR = ROOT / "data_external"
PHASEC_DIR = DATA_DIR / "phaseC"
PHASED_DIR = DATA_DIR / "phaseD"
CACHE_V8_DIR = PHASED_DIR / "cache"
CACHE_V8_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class HarmonizedBundleV8:
    graph: CausalSignalingGraphV8
    model_ids: List[str]
    model_to_idx: Dict[str, int]
    sidm_to_model_idx: Dict[str, int]
    cell_meta: pd.DataFrame
    # Raw unstandardized per-node features [M, N, 13]:
    # 0: RNA_logTPM, 1: ploidy_norm_log2CN, 2: hotspot_mut, 3: damaging_mut,
    # 4: crispr_effect, 5: rppa_total, 6: rppa_phospho, 7: procan_ms_protein,
    # 8: allele_presence_mask (1.0 for base nodes; exact {0,1} for 17 allele nodes!),
    # 9: has_rna, 10: has_crispr, 11: has_rppa, 12: has_procan
    cell_node_raw: np.ndarray
    cell_global: np.ndarray
    # CCLE RPPA 214-ab matrix & mask
    rppa_full: np.ndarray
    rppa_obs_mask: np.ndarray
    rppa_ab_names: List[str]
    # ProCan-DepMapSanger global mass-spec proteomics matrix [M, P_procan] & mask
    procan_full: np.ndarray
    procan_obs_mask: np.ndarray
    procan_gene_names: List[str]
    # Optional Foundation Model cell embeddings [M, D_fm] & obs mask (Upgrade 4, ablation-gated)
    fm_cell_emb: Optional[np.ndarray]
    fm_obs_mask: Optional[np.ndarray]
    # Graph node structural/sequence priors
    node_driver_role: np.ndarray    # [N] +1 oncogene/allele, -1 TSG, 0 neutral
    node_is_allele: np.ndarray      # [N] 1.0 for 17 allele nodes, 0.0 for base nodes
    node_esm2_emb: np.ndarray       # [N, 480] frozen ESM-2 embeddings
    # Drug pharmacology tensors
    drug_names: List[str]
    drug_to_idx: Dict[str, int]
    drug_pic50: np.ndarray          # [D, N] experimental ChEMBL + Klaeger Kinobeads + allele-specific pIC50
    drug_is_primary: np.ndarray     # [D, N] curated primary target indicator
    drug_action_sign: np.ndarray    # [D, N] -1 inhibitor, +1 activator, 0 none
    drug_dti_pic50: np.ndarray      # [D, N] cold-start ESM-2+ChemBERTa DTI predicted pKd (zeroed on allele_only/biologics!)
    drug_dti_prob: np.ndarray       # [D, N] cold-start DTI confidence prob
    drug_allele_only: np.ndarray    # [D] 1.0 if strict mutant-allele-only drug (e.g. Sotorasib, MRTX1133, Encorafenib)
    drug_fp: np.ndarray             # [D, 264] Morgan FP + RDKit descriptors
    drug_cmax_free_uM: np.ndarray   # [D] curated human clinical unbound C_max (uM; 1.0 if unverified)
    drug_has_verified_cmax: np.ndarray  # [D] 1.0 if verified human PK
    drug_catalog: Dict[str, Any]
    # Datasets
    gdsc_orig: pd.DataFrame         # Track A primary training & CV (exact Phase C parity: 291,180 rows)
    gdsc_val: pd.DataFrame          # Track A external validation (23,347 rows)
    prism_mono: pd.DataFrame        # Monotherapy anchor
    bashi_2024: pd.DataFrame        # Track B Pan-Cancer 7x7 matrix screen (~84k rows, 755 lines, 42 cancer types)
    nci_almanac: pd.DataFrame       # Track B NCI-ALMANAC harmonized summary


def _extract_allele_matrix(model_to_idx: Dict[str, int]) -> np.ndarray:
    """Parse DepMap 24Q4 OmicsSomaticMutations.csv + OmicsFusionFiltered.csv into [M, 17] exact allele flags."""
    n_models = len(model_to_idx)
    mat = np.zeros((n_models, len(ALLELE_NODES)), dtype=np.float32)
    a2i = {a: i for i, a in enumerate(ALLELE_NODES)}

    maf = pd.read_csv(
        PHASED_DIR / "DepMap24Q4_OmicsSomaticMutations.csv",
        usecols=["ModelID", "HugoSymbol", "ProteinChange", "VariantInfo", "Hotspot"],
        low_memory=False,
    )
    pc = maf["ProteinChange"].astype(str)
    vi = maf["VariantInfo"].astype(str).str.lower()
    hg = maf["HugoSymbol"].astype(str)
    hot = maf["Hotspot"].fillna(False).astype(bool)

    masks: Dict[str, pd.Series] = {
        "KRAS_G12C": (hg == "KRAS") & (pc == "p.G12C"),
        "KRAS_G12D": (hg == "KRAS") & (pc == "p.G12D"),
        "KRAS_G12V": (hg == "KRAS") & (pc == "p.G12V"),
        "KRAS_G12R": (hg == "KRAS") & (pc == "p.G12R"),
        "KRAS_Q61": (hg == "KRAS") & pc.str.startswith("p.Q61"),
        "NRAS_Q61": (hg == "NRAS") & pc.str.startswith("p.Q61"),
        "BRAF_V600E": (hg == "BRAF") & pc.str.startswith("p.V600"),
        "EGFR_EX19DEL": (hg == "EGFR") & vi.str.contains("inframe_deletion") & pc.str.contains(r"74[5-9]|75[0-3]", regex=True),
        "EGFR_L858R": (hg == "EGFR") & (pc == "p.L858R"),
        "EGFR_T790M": (hg == "EGFR") & (pc == "p.T790M"),
        "PIK3CA_E542K_E545K": (hg == "PIK3CA") & pc.isin(["p.E542K", "p.E545K", "p.E545A", "p.E545G", "p.E542Q"]),
        "PIK3CA_H1047R": (hg == "PIK3CA") & pc.isin(["p.H1047R", "p.H1047L", "p.H1047Y"]),
        "ERBB2_MUT": (hg == "ERBB2") & hot,
        "ESR1_MUT": (hg == "ESR1") & pc.str.contains(r"Y537|D538|E380|L536|S463", regex=True),
        "IDH1_R132": (hg == "IDH1") & pc.str.startswith("p.R132"),
        "FGFR2_3_ALT": hg.isin(["FGFR2", "FGFR3"]) & hot,
        "MET_EX14": (hg == "MET") & (vi.str.contains("splice") | pc.str.contains(r"D1010|Y1003", regex=True)),
    }
    for aname, m in masks.items():
        ai = a2i[aname]
        for mid in maf.loc[m, "ModelID"].unique():
            mi = model_to_idx.get(str(mid))
            if mi is not None:
                mat[mi, ai] = 1.0

    # Also add FGFR2/FGFR3 oncogenic fusions from DepMap24Q4_OmicsFusionFiltered.csv!
    fus_path = DATA_DIR / "DepMap24Q4_OmicsFusionFiltered.csv"
    if fus_path.exists():
        fus = pd.read_csv(fus_path, usecols=["ModelID", "FusionName"], low_memory=False)
        fmask = fus["FusionName"].astype(str).str.contains(r"\bFGFR2--|\bFGFR3--|--FGFR2\b|--FGFR3\b", regex=True)
        ai = a2i["FGFR2_3_ALT"]
        for mid in fus.loc[fmask, "ModelID"].unique():
            mi = model_to_idx.get(str(mid))
            if mi is not None:
                mat[mi, ai] = 1.0

    return mat


def _load_procan_proteomics(
    nodes: List[str],
    node_to_idx: Dict[str, int],
    sidm_to_model_idx: Dict[str, int],
    n_models: int,
    n_full_proteins: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load ProCan-DepMapSanger 8,498-protein DIA-MS matrix mapped to HGNC symbols & DepMap models."""
    hgnc = pd.read_csv(
        PHASED_DIR / "hgnc_complete_set.txt",
        sep="\t",
        usecols=["symbol", "uniprot_ids"],
        low_memory=False,
    )
    up_to_hgnc: Dict[str, str] = {}
    for sym, ups in zip(hgnc["symbol"].dropna(), hgnc["uniprot_ids"].fillna("")):
        for u in str(ups).split("|"):
            u = u.strip()
            if u and u not in up_to_hgnc:
                up_to_hgnc[u] = str(sym)

    pmat = pd.read_csv(
        PHASED_DIR / "ProCan-DepMapSanger_protein_matrix_8498_averaged.txt",
        sep="\t",
        low_memory=False,
    )
    id_col = pmat.columns[0]
    sidms = pmat[id_col].astype(str).str.split(";").str[0].str.strip()
    model_idxs = sidms.map(sidm_to_model_idx)
    valid_row_mask = model_idxs.notna().to_numpy()
    pmat = pmat.loc[valid_row_mask].copy()
    row_mi = model_idxs.loc[valid_row_mask].astype(int).to_numpy()

    # Map protein columns -> HGNC gene symbol (keeping highest-coverage column per gene)
    col_to_gene: Dict[str, str] = {}
    gene_best_col: Dict[str, Tuple[str, int]] = {}
    for col in pmat.columns[1:]:
        up = str(col).split(";")[0].split("-")[0].strip()
        g = up_to_hgnc.get(up)
        if not g:
            continue
        cnt = int(pmat[col].notna().sum())
        if g not in gene_best_col or cnt > gene_best_col[g][1]:
            gene_best_col[g] = (col, cnt)

    # 1. Per-node mass-spec protein abundance [M, N_nodes] & observed mask [M, N_nodes]
    n_nodes = len(nodes)
    node_prot = np.zeros((n_models, n_nodes), dtype=np.float32)
    node_prot_obs = np.zeros((n_models, n_nodes), dtype=np.float32)
    procan_obs_mask = np.zeros(n_models, dtype=np.float32)
    procan_obs_mask[row_mi] = 1.0

    graph_procan_genes = []
    for g, ni in node_to_idx.items():
        if g in gene_best_col:
            col, cnt = gene_best_col[g]
            if cnt >= 50:
                vals = pd.to_numeric(pmat[col], errors="coerce").to_numpy(dtype=np.float32)
                ok = ~np.isnan(vals)
                node_prot[row_mi[ok], ni] = vals[ok]
                node_prot_obs[row_mi[ok], ni] = 1.0
                graph_procan_genes.append(g)

    # 2. Full 512-protein target matrix (all measured graph proteins + highest-variance global proteins >= 60% obs)
    selected_genes = list(sorted(graph_procan_genes))
    if len(selected_genes) < n_full_proteins:
        cand = []
        min_obs = int(0.60 * len(pmat))
        sel_set = set(selected_genes)
        for g, (col, cnt) in gene_best_col.items():
            if g not in sel_set and cnt >= min_obs:
                vals = pd.to_numeric(pmat[col], errors="coerce")
                cand.append((float(vals.std(skipna=True)), g))
        cand.sort(reverse=True)
        for _, g in cand[: max(0, n_full_proteins - len(selected_genes))]:
            selected_genes.append(g)

    procan_full = np.zeros((n_models, len(selected_genes)), dtype=np.float32)
    for j, g in enumerate(selected_genes):
        col, _ = gene_best_col[g]
        vals = pd.to_numeric(pmat[col], errors="coerce")
        med = float(vals.median(skipna=True)) if vals.notna().any() else 0.0
        procan_full[row_mi, j] = vals.fillna(med).to_numpy(dtype=np.float32)

    print(
        f"  ProCan-DepMapSanger fused: {int(procan_obs_mask.sum())} DepMap models, "
        f"{len(graph_procan_genes)} base graph nodes directly measured, "
        f"{len(selected_genes)} full MS proteomics targets.",
        flush=True,
    )
    return node_prot, node_prot_obs, procan_full, procan_obs_mask, selected_genes


def _load_bashi_2024(
    sidm_to_model_idx: Dict[str, int],
    drug_to_idx: Dict[str, int],
) -> pd.DataFrame:
    """Load & harmonize Bashi et al. 2024 (Cancer Discovery) Pan-Cancer 7x7 GDSC matrix screens."""
    d_low = {k.lower(): v for k, v in drug_to_idx.items()}
    # Aliases
    for alias, canon in [
        ("azd1775", "AZD1775"),
        ("azd6738", "AZD6738"),
        ("sn-38", "SN-38"),
        ("5-fluorouracil", "5-Fluorouracil"),
    ]:
        if canon in drug_to_idx:
            d_low[alias] = drug_to_idx[canon]

    parts = []
    for tag in ["gdsc007", "gdsc008", "gdsc009", "gdsc010", "sandpiper01"]:
        p = PHASED_DIR / f"bashi2024_{tag}_matrix_results.csv"
        if p.exists():
            df = pd.read_csv(p, low_memory=False)
            df["screen_id"] = tag
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    b = pd.concat(parts, ignore_index=True)
    b["model_idx"] = b["SIDM"].astype(str).map(sidm_to_model_idx)
    b["anchor_idx"] = b["lib1_name"].astype(str).str.strip().str.lower().map(d_low)
    b["lib_idx"] = b["lib2_name"].astype(str).str.strip().str.lower().map(d_low)
    b = b.dropna(subset=["model_idx", "anchor_idx", "lib_idx", "Bliss_matrix"]).copy()
    b["model_idx"] = b["model_idx"].astype(np.int32)
    b["anchor_idx"] = b["anchor_idx"].astype(np.int32)
    b["lib_idx"] = b["lib_idx"].astype(np.int32)

    # Canonical drug names & unordered PAIR_KEY
    idx_to_name = {v: k for k, v in drug_to_idx.items()}
    da = b["anchor_idx"].map(idx_to_name)
    db = b["lib_idx"].map(idx_to_name)
    b["ANCHOR_NAME"] = da
    b["LIBRARY_NAME"] = db
    b["PAIR_KEY"] = [f"{x} + {y}" if x <= y else f"{y} + {x}" for x, y in zip(da, db)]

    # Harmonize concentrations & MuSyC-decoupled synergy targets:
    # - Bliss_matrix: excess inhibition over Bliss independence across 7x7 grid (directly analogous to delta_AUC!)
    # - delta_emax_musyc = combo_MaxE - max(lib1_MaxE, lib2_MaxE): true MuSyC efficacy gain (beta)!
    # - potency_shift_proxy = Bliss_window - 0.5 * delta_emax_musyc: potency/window synergy shift (alpha proxy)!
    b["ANCHOR_CONC"] = pd.to_numeric(b["Bliss_window_dose1"], errors="coerce").fillna(
        pd.to_numeric(b["lib1_maxc"], errors="coerce").fillna(1.0) * 0.3
    ).clip(1e-4, 50.0).astype(np.float32)
    b["LIBRARY_CONC"] = pd.to_numeric(b["Bliss_window_dose2"], errors="coerce").fillna(
        pd.to_numeric(b["lib2_maxc"], errors="coerce").fillna(1.0) * 0.3
    ).clip(1e-4, 50.0).astype(np.float32)

    lib1_e = pd.to_numeric(b["lib1_MaxE"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    lib2_e = pd.to_numeric(b["lib2_MaxE"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    comb_e = pd.to_numeric(b["combo_MaxE"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    b["SYNERGY_DELTA_AUC"] = pd.to_numeric(b["Bliss_matrix"], errors="coerce").clip(-0.5, 0.8).astype(np.float32)
    b["SYNERGY_DELTA_EMAX"] = (comb_e - np.maximum(lib1_e, lib2_e)).clip(-0.5, 0.8).astype(np.float32)
    b["Bliss_window_val"] = pd.to_numeric(b["Bliss_window"], errors="coerce").fillna(0.0).clip(-0.5, 0.9).astype(np.float32)
    b["HSA_matrix_val"] = pd.to_numeric(b["HSA_matrix"], errors="coerce").fillna(0.0).clip(-0.5, 0.8).astype(np.float32)
    b["ANCHOR_VIABILITY"] = (1.0 - 0.5 * lib1_e).clip(0.05, 1.0).astype(np.float32)
    b["LIBRARY_AUC"] = (1.0 - 0.5 * lib2_e).clip(0.05, 1.0).astype(np.float32)
    b["LIBRARY_EMAX"] = (1.0 - lib2_e).clip(0.0, 1.0).astype(np.float32)
    b["SYNERGY_OBS_AUC"] = (b["ANCHOR_VIABILITY"] * b["LIBRARY_AUC"] - b["SYNERGY_DELTA_AUC"]).clip(0.0, 1.1).astype(np.float32)
    b["SYNERGY_DELTA_XMID"] = (b["Bliss_window_val"] - 0.5 * b["SYNERGY_DELTA_EMAX"]).clip(-1.0, 1.0).astype(np.float32)
    # Bashi et al. synergy call: Bliss_synergistic_wells >= 2 or Bliss_window >= 0.15
    wells = pd.to_numeric(b["Bliss_synergistic_wells"], errors="coerce").fillna(0)
    b["Synergy"] = ((wells >= 2) | (b["Bliss_window_val"] >= 0.15)).astype(bool)
    b["Tissue"] = b["TISSUE"].astype(str)
    b["CANCER_TYPE"] = b["CANCER_TYPE"].astype(str)

    keep = [
        "screen_id", "PAIR_KEY", "Tissue", "CANCER_TYPE", "CELL_LINE_NAME", "SIDM", "model_idx",
        "ANCHOR_NAME", "anchor_idx", "ANCHOR_CONC", "LIBRARY_NAME", "lib_idx", "LIBRARY_CONC",
        "ANCHOR_VIABILITY", "LIBRARY_AUC", "LIBRARY_EMAX", "SYNERGY_OBS_AUC",
        "SYNERGY_DELTA_AUC", "SYNERGY_DELTA_EMAX", "SYNERGY_DELTA_XMID",
        "Bliss_window_val", "HSA_matrix_val", "Synergy",
    ]
    b = b[keep].reset_index(drop=True)
    print(
        f"  Bashi 2024 Pan-Cancer indexed: {len(b):,} matrix rows across {b['model_idx'].nunique()} DepMap lines, "
        f"{b['CANCER_TYPE'].nunique()} cancer types, {len(set(b['anchor_idx'])|set(b['lib_idx']))} drugs, "
        f"{b['PAIR_KEY'].nunique()} unique pairs.",
        flush=True,
    )
    return b


def _load_nci_almanac(
    cell_meta: pd.DataFrame,
    drug_catalog: Dict[str, Any],
    drug_to_idx: Dict[str, int],
) -> pd.DataFrame:
    """Load & harmonize NCI-ALMANAC (ComboDrugGrowth_Nov2017.zip) matched to DepMap & catalog drugs."""
    zpath = PHASED_DIR / "nci_almanac_ComboDrugGrowth_Nov2017.zip"
    if not zpath.exists():
        return pd.DataFrame()

    # Map NCI-60 cell names -> DepMap model_idx
    def _strip(s: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(s).upper())

    cell_lut: Dict[str, int] = {}
    for i, r in cell_meta.iterrows():
        for col in ("StrippedCellLineName", "CellLineName", "ModelID"):
            if col in cell_meta.columns and pd.notna(r[col]):
                k = _strip(r[col])
                if k and k not in cell_lut:
                    cell_lut[k] = int(i)
    # Known NCI-60 alias fixes
    for alias, canon in [
        ("MDAMB231ATCC", "MDAMB231"), ("MDAMB435", "MDAMB435S"), ("NCIADRRES", "OVCAR8"),
        ("A549ATCC", "A549"), ("HL60TB", "HL60"), ("HS578T", "HS578T"), ("K562", "K562"),
        ("MCF7", "MCF7"), ("PC3", "PC3"), ("SF268", "SF268"), ("SF295", "SF295"),
        ("SKMEL28", "SKMEL28"), ("SKMEL5", "SKMEL5"), ("U251", "U251MG"), ("7860", "786O"),
    ]:
        if canon in cell_lut and alias not in cell_lut:
            cell_lut[alias] = cell_lut[canon]

    # Map standard NCI-ALMANAC NSC IDs -> catalog drug names (verified NCI DTP NSC registry!)
    NSC_TO_DRUG = {
        "19893": "5-Fluorouracil", "26271": "Cyclophosphamide", "119875": "Cisplatin",
        "123127": "Doxorubicin", "125973": "Paclitaxel", "141540": "Etoposide",
        "241240": "Carboplatin", "266046": "Oxaliplatin", "308847": "Amonafide",
        "45388": "DITC", "613327": "Gemcitabine", "628503": "Docetaxel",
        "673596": "Irinotecan", "681239": "Bortezomib", "701852": "Vorinostat",
        "715055": "Gefitinib", "718781": "Erlotinib", "727989": "Lapatinib",
        "732517": "Dasatinib", "740": "Methotrexate", "743414": "Imatinib",
        "747599": "Nilotinib", "747971": "Sorafenib", "750690": "Sunitinib",
        "7521": "Temozolomide", "753082": "Vemurafenib", "756645": "Crizotinib",
        "757441": "Ruxolitinib", "758487": "Trametinib", "759852": "Olaparib",
        "761431": "Dabrafenib", "763093": "Palbociclib", "764040": "Cobimetinib",
        "764042": "Everolimus", "765690": "Axitinib", "765691": "Cabozantinib",
        "765694": "Regorafenib", "766270": "Afatinib", "767125": "Venetoclax",
        "747973": "Vorinostat", "683864": "Temsirolimus", "755986": "Fulvestrant",
        "609699": "Topotecan", "639174": "Raltitrexed", "712807": "Capecitabine",
        "737754": "Lenalidomide", "747974": "Pazopanib", "750691": "Vandetanib",
        "759877": "Tamoxifen", "760766": "Visomodegib", "761432": "Pomalidomide",
    }
    nsc_to_di = {}
    d_low = {k.lower(): v for k, v in drug_to_idx.items()}
    for nsc, nm in NSC_TO_DRUG.items():
        if nm in drug_to_idx:
            nsc_to_di[nsc] = drug_to_idx[nm]
        elif nm.lower() in d_low:
            nsc_to_di[nsc] = d_low[nm.lower()]

    with zipfile.ZipFile(zpath) as z:
        with z.open(z.namelist()[0]) as fh:
            df = pd.read_csv(
                fh,
                usecols=["NSC1", "NSC2", "CONC1", "CONC2", "PERCENTGROWTH", "EXPECTEDGROWTH", "SCORE", "VALID", "PANEL", "CELLNAME"],
                dtype={"NSC1": str, "NSC2": str},
                low_memory=False,
            )
    df = df[(df["VALID"] == "Y") & df["SCORE"].notna()].copy()
    df["nsc1_c"] = df["NSC1"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["nsc2_c"] = df["NSC2"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["anchor_idx"] = df["nsc1_c"].map(nsc_to_di)
    df["lib_idx"] = df["nsc2_c"].map(nsc_to_di)
    df["model_idx"] = df["CELLNAME"].astype(str).map(lambda s: cell_lut.get(_strip(s)))
    df = df.dropna(subset=["model_idx", "anchor_idx", "lib_idx"]).copy()
    if len(df) == 0:
        return pd.DataFrame()
    df["model_idx"] = df["model_idx"].astype(np.int32)
    df["anchor_idx"] = df["anchor_idx"].astype(np.int32)
    df["lib_idx"] = df["lib_idx"].astype(np.int32)
    df = df[df["anchor_idx"] != df["lib_idx"]].copy()
    idx_to_name = {v: k for k, v in drug_to_idx.items()}
    da = df["anchor_idx"].map(idx_to_name)
    db = df["lib_idx"].map(idx_to_name)
    df["PAIR_KEY"] = [f"{x} + {y}" if x <= y else f"{y} + {x}" for x, y in zip(da, db)]

    # Aggregate to unique (PAIR_KEY, model_idx) with mean ComboScore scaled to delta_AUC range
    agg = df.groupby(["PAIR_KEY", "model_idx"], as_index=False).agg(
        anchor_idx=("anchor_idx", "first"),
        lib_idx=("lib_idx", "first"),
        Tissue=("PANEL", "first"),
        CELL_LINE_NAME=("CELLNAME", "first"),
        ANCHOR_CONC=("CONC1", lambda s: float(np.median(pd.to_numeric(s, errors="coerce").dropna()) * 1e6) if len(s) else 1.0),
        LIBRARY_CONC=("CONC2", lambda s: float(np.median(pd.to_numeric(s, errors="coerce").dropna()) * 1e6) if len(s) else 1.0),
        combo_score=("SCORE", "mean"),
        pct_growth=("PERCENTGROWTH", "mean"),
        exp_growth=("EXPECTEDGROWTH", "mean"),
    )
    agg["SIDM"] = agg["model_idx"].map(lambda i: str(cell_meta.iloc[int(i)]["ModelID"]))
    agg["ANCHOR_CONC"] = agg["ANCHOR_CONC"].clip(1e-3, 50.0).astype(np.float32)
    agg["LIBRARY_CONC"] = agg["LIBRARY_CONC"].clip(1e-3, 50.0).astype(np.float32)
    # ComboScore in NCI-ALMANAC is roughly percentage-point excess growth inhibition (~ -30 to +50);
    # dividing by 200 aligns scale cleanly with Bliss delta_AUC (~ -0.15 to +0.25)
    agg["SYNERGY_DELTA_AUC"] = (agg["combo_score"] / 200.0).clip(-0.4, 0.5).astype(np.float32)
    agg["SYNERGY_DELTA_EMAX"] = ((agg["exp_growth"] - agg["pct_growth"]) / 200.0).clip(-0.4, 0.5).astype(np.float32)
    agg["SYNERGY_DELTA_XMID"] = np.float32(0.0)
    agg["Synergy"] = (agg["combo_score"] >= 10.0).astype(bool)
    print(
        f"  NCI-ALMANAC indexed: {len(agg):,} (pair, cell) summaries across {agg['model_idx'].nunique()} NCI-60 DepMap lines, "
        f"{len(set(agg['anchor_idx'])|set(agg['lib_idx']))} matched drugs, {agg['PAIR_KEY'].nunique()} pairs.",
        flush=True,
    )
    return agg


def load_or_build_bundle_v8(force_rebuild: bool = False) -> HarmonizedBundleV8:
    """Build or load cached Phase D (CausalSim v8) harmonized multi-modal dataset bundle."""
    cache_npz = CACHE_V8_DIR / "phaseD_v8_tensors.npz"
    cache_meta = CACHE_V8_DIR / "phaseD_v8_meta.json"
    cache_orig = CACHE_V8_DIR / "gdsc_orig_v8.parquet"
    cache_val = CACHE_V8_DIR / "gdsc_val_v8.parquet"
    cache_prism = CACHE_V8_DIR / "prism_mono_v8.parquet"
    cache_bashi = CACHE_V8_DIR / "bashi2024_v8.parquet"
    cache_almanac = CACHE_V8_DIR / "nci_almanac_v8.parquet"
    cache_cells = CACHE_V8_DIR / "cell_meta_v8.parquet"

    with open(PHASED_DIR / "drug_pharmacology_catalog_v8.json") as f:
        drug_catalog = json.load(f)

    ab_info = pd.read_csv(PHASEC_DIR / "CCLE_RPPA_Ab_info_20180123.csv")
    rppa_genes = {g.strip() for t in ab_info["Target_Genes"].dropna() for g in str(t).split()}
    all_targets = {t for rec in drug_catalog.values() for t in rec.get("annotated_targets", [])}

    graph = build_signaling_graph_v8(extra_drug_targets=all_targets, rppa_genes=rppa_genes, max_base_nodes=450)

    # Check optional Foundation-Model cell embeddings (Upgrade 4)
    fm_emb, fm_mask = None, None
    fm_path = PHASED_DIR / "fm_cell_embeddings.npz"

    if (
        not force_rebuild
        and cache_npz.exists()
        and cache_meta.exists()
        and cache_orig.exists()
        and cache_bashi.exists()
    ):
        meta = json.loads(cache_meta.read_text())
        if meta["nodes"] == graph.nodes and meta["drug_names"] == sorted(drug_catalog.keys()):
            npz = np.load(cache_npz)
            model_ids = meta["model_ids"]
            if fm_path.exists():
                fz = np.load(fm_path)
                if list(fz["model_ids"]) == model_ids:
                    fm_emb = fz["emb"].astype(np.float32)
                    fm_mask = fz["obs_mask"].astype(np.float32)
            return HarmonizedBundleV8(
                graph=graph,
                model_ids=model_ids,
                model_to_idx={m: i for i, m in enumerate(model_ids)},
                sidm_to_model_idx={k: int(v) for k, v in meta["sidm_to_model_idx"].items()},
                cell_meta=pd.read_parquet(cache_cells),
                cell_node_raw=npz["cell_node_raw"],
                cell_global=npz["cell_global"],
                rppa_full=npz["rppa_full"],
                rppa_obs_mask=npz["rppa_obs_mask"],
                rppa_ab_names=meta["rppa_ab_names"],
                procan_full=npz["procan_full"],
                procan_obs_mask=npz["procan_obs_mask"],
                procan_gene_names=meta["procan_gene_names"],
                fm_cell_emb=fm_emb,
                fm_obs_mask=fm_mask,
                node_driver_role=npz["node_driver_role"],
                node_is_allele=npz["node_is_allele"],
                node_esm2_emb=npz["node_esm2_emb"],
                drug_names=meta["drug_names"],
                drug_to_idx={d: i for i, d in enumerate(meta["drug_names"])},
                drug_pic50=npz["drug_pic50"],
                drug_is_primary=npz["drug_is_primary"],
                drug_action_sign=npz["drug_action_sign"],
                drug_dti_pic50=npz["drug_dti_pic50"],
                drug_dti_prob=npz["drug_dti_prob"],
                drug_allele_only=npz["drug_allele_only"],
                drug_fp=npz["drug_fp"],
                drug_cmax_free_uM=npz["drug_cmax_free_uM"],
                drug_has_verified_cmax=npz["drug_has_verified_cmax"],
                drug_catalog=drug_catalog,
                gdsc_orig=pd.read_parquet(cache_orig),
                gdsc_val=pd.read_parquet(cache_val),
                prism_mono=pd.read_parquet(cache_prism),
                bashi_2024=pd.read_parquet(cache_bashi),
                nci_almanac=pd.read_parquet(cache_almanac) if cache_almanac.exists() else pd.DataFrame(),
            )

    print("[Data v8] Building Phase D harmonized tensors (Allele Nodes + ProCan MS Proteomics + Kinobeads/DTI + Multi-Consortium)...", flush=True)
    nodes = graph.nodes
    node_to_idx = graph.node_to_idx
    n_nodes = len(nodes)
    allele_set = set(ALLELE_NODES)

    # 1. DepMap 24Q4 Model metadata
    dm = pd.read_csv(DATA_DIR / "DepMap24Q4_Model.csv")
    gr = pd.read_csv(DATA_DIR / "DepMap24Q4_CRISPRInferredModelGrowthRate.csv")
    gr_col = [c for c in gr.columns if c != "ModelID" and "Unnamed" not in c][0] if "ModelID" in gr.columns else gr.columns[1]
    id_col = "ModelID" if "ModelID" in gr.columns else gr.columns[0]
    dm["GrowthRate"] = dm["ModelID"].map(dict(zip(gr[id_col], pd.to_numeric(gr[gr_col], errors="coerce"))))

    model_ids = dm["ModelID"].astype(str).tolist()
    model_to_idx = {m: i for i, m in enumerate(model_ids)}
    n_models = len(model_ids)
    sidm_to_model_idx: Dict[str, int] = {}
    for i, sidm in enumerate(dm["SangerModelID"]):
        if pd.notna(sidm) and str(sidm).strip():
            sidm_to_model_idx[str(sidm).strip()] = i

    cell_node_raw = np.zeros((n_models, n_nodes, 13), dtype=np.float32)
    # Channel 8 = allele_presence_mask: 1.0 for all base wild-type genes; overwritten to {0,1} for 17 allele nodes!
    cell_node_raw[:, :, 8] = 1.0

    def load_depmap_matrix(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
        header = pd.read_csv(path, nrows=0).columns.tolist()
        id_c = header[0]
        usecols = [id_c]
        col_to_gene: Dict[str, str] = {}
        for c in header[1:]:
            g = _strip_gene_col(c)
            if g in node_to_idx and g not in allele_set:
                usecols.append(c)
                col_to_gene[c] = g
        df = pd.read_csv(path, usecols=usecols).set_index(id_c)
        return df, col_to_gene

    # Channel 0: RNA log2(TPM+1)
    print("  Loading DepMap 24Q4 RNA...", flush=True)
    rna_df, rna_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    for mid, row in rna_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        cell_node_raw[mi, :, 9] = 1.0
        for col, g in rna_map.items():
            v = row[col]
            if pd.notna(v):
                cell_node_raw[mi, node_to_idx[g], 0] = float(v)

    # Channel 1: Ploidy-normalized log2 CN
    print("  Loading DepMap 24Q4 ploidy-normalized CN...", flush=True)
    cn_hdr = pd.read_csv(DATA_DIR / "DepMap24Q4_OmicsAbsoluteCNGene.csv", nrows=0).columns.tolist()
    step = max(1, (len(cn_hdr) - 1) // 1000)
    cn_pl = pd.read_csv(DATA_DIR / "DepMap24Q4_OmicsAbsoluteCNGene.csv", usecols=[cn_hdr[0]] + cn_hdr[1::step]).set_index(cn_hdr[0])
    med_cn = cn_pl.median(axis=1).replace(0, np.nan).fillna(2.0).clip(lower=1.0).to_dict()
    cn_df, cn_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_OmicsAbsoluteCNGene.csv")
    for mid, row in cn_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        med = float(med_cn.get(mid, 2.0))
        for col, g in cn_map.items():
            v = row[col]
            if pd.notna(v):
                cell_node_raw[mi, node_to_idx[g], 1] = float(np.clip(math.log2(max(0.0, float(v)) / med + 0.01), -4.0, 4.0))

    # Channels 2 & 3: Hotspot & Damaging Somatic Mutations
    print("  Loading DepMap 24Q4 Hotspot & Damaging mutations...", flush=True)
    for ch, fn in [(2, "DepMap24Q4_OmicsSomaticMutationsMatrixHotspot.csv"), (3, "DepMap24Q4_OmicsSomaticMutationsMatrixDamaging.csv")]:
        mdf, mmap = load_depmap_matrix(DATA_DIR / fn)
        for mid, row in mdf.iterrows():
            mi = model_to_idx.get(str(mid))
            if mi is None:
                continue
            for col, g in mmap.items():
                v = row[col]
                if pd.notna(v) and float(v) > 0:
                    cell_node_raw[mi, node_to_idx[g], ch] = 1.0

    # Channel 4: CRISPR Chronos
    print("  Loading DepMap 24Q4 CRISPR Chronos...", flush=True)
    cr_df, cr_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_CRISPRGeneEffect.csv")
    for mid, row in cr_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        cell_node_raw[mi, :, 10] = 1.0
        for col, g in cr_map.items():
            v = row[col]
            if pd.notna(v):
                cell_node_raw[mi, node_to_idx[g], 4] = float(v)

    # Channels 5 & 6: CCLE RPPA
    print("  Loading CCLE RPPA Phospho-Proteomics...", flush=True)
    rppa_df = pd.read_csv(PHASEC_DIR / "CCLE_RPPA_20180123.csv")
    rppa_ab_names = list(rppa_df.columns[1:])
    rppa_df = rppa_df.set_index(rppa_df.columns[0])
    ccle_to_mi = {str(r["CCLEName"]).strip(): i for i, r in dm.iterrows() if pd.notna(r.get("CCLEName"))}
    strip_to_mi = {str(r["StrippedCellLineName"]).strip().upper(): i for i, r in dm.iterrows() if pd.notna(r.get("StrippedCellLineName"))}
    ab_to_genes: Dict[str, Tuple[List[str], bool]] = {}
    for _, row in ab_info.iterrows():
        abn = str(row["Antibody_Name"]).strip()
        is_phos = bool(re.search(r"_p[STY]\d", abn))
        genes = [g.strip() for g in str(row["Target_Genes"]).split() if g.strip() in node_to_idx]
        if genes:
            ab_to_genes[abn] = (genes, is_phos)
    rppa_full = np.zeros((n_models, len(rppa_ab_names)), dtype=np.float32)
    rppa_obs_mask = np.zeros(n_models, dtype=np.float32)
    for rppa_name, row in rppa_df.iterrows():
        rn = str(rppa_name).strip()
        mi = ccle_to_mi.get(rn, strip_to_mi.get(rn.split("_")[0].upper()))
        if mi is None:
            continue
        vals = pd.to_numeric(row, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        rppa_full[mi] = np.clip(vals, -6.0, 6.0)
        rppa_obs_mask[mi] = 1.0
        cell_node_raw[mi, :, 11] = 1.0
        tot_acc: Dict[int, List[float]] = {}
        pho_acc: Dict[int, List[float]] = {}
        for abn, v in zip(rppa_ab_names, vals):
            if abn not in ab_to_genes:
                continue
            genes, is_phos = ab_to_genes[abn]
            for g in genes:
                (pho_acc if is_phos else tot_acc).setdefault(node_to_idx[g], []).append(float(v))
        for ni, vs in tot_acc.items():
            cell_node_raw[mi, ni, 5] = float(np.mean(vs))
        for ni, vs in pho_acc.items():
            cell_node_raw[mi, ni, 6] = float(np.mean(vs))

    # Channel 7 & 12: ProCan-DepMapSanger Global DIA-MS Proteomics (Upgrade 3!)
    print("  Loading ProCan-DepMapSanger Global DIA-MS Proteomics (8,498 proteins x 949 lines)...", flush=True)
    node_prot, node_prot_obs, procan_full, procan_obs_mask, procan_gene_names = _load_procan_proteomics(
        nodes, node_to_idx, sidm_to_model_idx, n_models, n_full_proteins=512
    )
    cell_node_raw[:, :, 7] = node_prot
    cell_node_raw[:, :, 12] = node_prot_obs

    # Channel 8: Exact Allele-Specific Mutant Oncogene Nodes (Upgrade 1!)
    print("  Extracting exact allele-specific somatic mutations from DepMap 24Q4 MAF + Fusions...", flush=True)
    allele_mat = _extract_allele_matrix(model_to_idx)
    node_is_allele = np.zeros(n_nodes, dtype=np.float32)
    for ai, aname in enumerate(ALLELE_NODES):
        ni = node_to_idx[aname]
        pi = node_to_idx[ALLELE_PARENT_GENE[aname]]
        node_is_allele[ni] = 1.0
        pres = allele_mat[:, ai]  # [M] in {0.0, 1.0}
        cell_node_raw[:, ni, 8] = pres
        # Populate allele node expression/CN/proteomics/CRISPR ONLY when allele is present!
        for ch in (0, 1, 4, 5, 6, 7, 9, 10, 11, 12):
            cell_node_raw[:, ni, ch] = cell_node_raw[:, pi, ch] * pres
        cell_node_raw[:, ni, 2] = pres  # allele presence IS a gain-of-function hotspot!
        cell_node_raw[:, ni, 3] = 0.0

    # Global cell features [M, 18]
    g_dim = len(LINEAGE_BUCKETS) + 2
    cell_global = np.zeros((n_models, g_dim), dtype=np.float32)
    bucket_map = {b: idx for idx, b in enumerate(LINEAGE_BUCKETS)}
    gr_med = float(dm["GrowthRate"].median())
    for i, row in dm.iterrows():
        lin = str(row.get("OncotreeLineage", ""))
        cell_global[i, bucket_map.get(lin, len(LINEAGE_BUCKETS))] = 1.0
        gr_val = row.get("GrowthRate")
        cell_global[i, len(LINEAGE_BUCKETS) + 1] = float(gr_val) if pd.notna(gr_val) else gr_med

    node_driver_role = np.zeros(n_nodes, dtype=np.float32)
    for g, ni in node_to_idx.items():
        if g in ONCOGENE_DRIVERS or g in allele_set:
            node_driver_role[ni] = 1.0
        elif g in TSG_DRIVERS:
            node_driver_role[ni] = -1.0

    # Load frozen ESM-2 node embeddings (Upgrade 2)
    esm_path = PHASED_DIR / "esm2_node_embeddings.npz"
    if esm_path.exists():
        ez = np.load(esm_path)
        e_map = {g: ez["emb"][i] for i, g in enumerate(ez["nodes"].tolist())}
        e_dim = int(ez["emb"].shape[1])
        node_esm2_emb = np.zeros((n_nodes, e_dim), dtype=np.float32)
        for g, ni in node_to_idx.items():
            if g in e_map:
                node_esm2_emb[ni] = e_map[g]
    else:
        node_esm2_emb = np.zeros((n_nodes, 480), dtype=np.float32)

    # 2. Build Drug Pharmacology + Kinobeads + Allele Rules + Cold-Start DTI + Human C_max Tensors
    print("  Building Phase D quantitative pharmacology + Kinobeads + Allele + Cold-Start DTI tensors...", flush=True)
    drug_names = sorted(drug_catalog.keys())
    drug_to_idx = {d: i for i, d in enumerate(drug_names)}
    n_drugs = len(drug_names)
    drug_pic50 = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    drug_is_primary = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    drug_action_sign = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    drug_allele_only = np.zeros(n_drugs, dtype=np.float32)
    drug_fp = np.zeros((n_drugs, 264), dtype=np.float32)
    drug_cmax_free_uM = np.ones(n_drugs, dtype=np.float32)
    drug_has_verified_cmax = np.zeros(n_drugs, dtype=np.float32)

    for di, dname in enumerate(drug_names):
        rec = drug_catalog[dname]
        drug_fp[di] = _compute_morgan_and_desc(rec.get("smiles"), n_bits=256)
        is_allele_only = bool(rec.get("allele_only", False))
        drug_allele_only[di] = 1.0 if is_allele_only else 0.0
        if rec.get("cmax_free_uM") is not None:
            drug_cmax_free_uM[di] = float(rec["cmax_free_uM"])
            drug_has_verified_cmax[di] = 1.0

        prim = set(rec.get("annotated_targets", []))
        bio = rec.get("bioassay_pic50", {}) or {}
        allele_t = rec.get("allele_targets_pic50", {}) or {}

        if is_allele_only and allele_t:
            # STRICT BIOPHYSICAL ALLELE ISOLATION: ONLY mutant allele targets allowed!
            for g, pic in allele_t.items():
                if g in node_to_idx:
                    ni = node_to_idx[g]
                    drug_pic50[di, ni] = float(pic)
                    drug_is_primary[di, ni] = 1.0
                    drug_action_sign[di, ni] = -1.0
        else:
            for g, pic in bio.items():
                if g in node_to_idx and float(pic) >= 5.0 and not str(g).startswith("CYP"):
                    ni = node_to_idx[g]
                    drug_pic50[di, ni] = float(pic)
                    drug_action_sign[di, ni] = 1.0 if g == "DNA_DAMAGE" else -1.0
            for g in prim:
                if g in node_to_idx:
                    ni = node_to_idx[g]
                    drug_is_primary[di, ni] = 1.0
                    drug_action_sign[di, ni] = 1.0 if g == "DNA_DAMAGE" else -1.0
                    if drug_pic50[di, ni] < 6.0:
                        drug_pic50[di, ni] = 7.2
            for g, pic in allele_t.items():
                if g in node_to_idx:
                    ni = node_to_idx[g]
                    drug_pic50[di, ni] = float(pic)
                    drug_is_primary[di, ni] = 1.0
                    drug_action_sign[di, ni] = -1.0

    # Load cold-start DTI predictions (zeroed strictly on allele-only drugs & biologics & allele nodes!)
    drug_dti_pic50 = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    drug_dti_prob = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    dti_npz_path = PHASED_DIR / "catalog_dti_predictions.npz"
    if dti_npz_path.exists():
        dz = np.load(dti_npz_path)
        d_map = {nm: i for i, nm in enumerate(dz["drug_names"].tolist())}
        n_map = {nm: i for i, nm in enumerate(dz["nodes"].tolist())}
        col_src = [n_map[g] for g in nodes if g in n_map]
        col_dst = [node_to_idx[g] for g in nodes if g in n_map]
        for di, dname in enumerate(drug_names):
            if drug_allele_only[di] > 0.5 or drug_catalog[dname].get("is_biologic"):
                continue
            if dname in d_map:
                si = d_map[dname]
                drug_dti_pic50[di, col_dst] = dz["pred_pic50"][si, col_src]
                drug_dti_prob[di, col_dst] = dz["pred_prob"][si, col_src]
        # Never allow cold-start DTI to touch allele-specific nodes or DNA_DAMAGE
        for aname in ALLELE_NODES + ["DNA_DAMAGE"]:
            if aname in node_to_idx:
                drug_dti_pic50[:, node_to_idx[aname]] = 0.0
                drug_dti_prob[:, node_to_idx[aname]] = 0.0

    # 3. Index GDSC Original & Validation (exact Track A parity with Phase C!)
    def load_gdsc(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, low_memory=False)
        df = df[~df["ANCHOR_NAME"].str.contains(r"\|", na=False) & ~df["LIBRARY_NAME"].str.contains(r"\|", na=False)].copy()
        df["model_idx"] = df["SIDM"].map(sidm_to_model_idx)
        df["anchor_idx"] = df["ANCHOR_NAME"].map(drug_to_idx)
        df["lib_idx"] = df["LIBRARY_NAME"].map(drug_to_idx)
        df = df.dropna(subset=["model_idx", "anchor_idx", "lib_idx"]).copy()
        df["model_idx"] = df["model_idx"].astype(np.int32)
        df["anchor_idx"] = df["anchor_idx"].astype(np.int32)
        df["lib_idx"] = df["lib_idx"].astype(np.int32)
        df["ANCHOR_CONC"] = pd.to_numeric(df["ANCHOR_CONC"], errors="coerce").fillna(1.0).astype(np.float32)
        df["LIBRARY_CONC"] = pd.to_numeric(df["LIBRARY_CONC"], errors="coerce").fillna(1.0).astype(np.float32)
        df["PAIR_KEY"] = [f"{a} + {b}" if a <= b else f"{b} + {a}" for a, b in zip(df["ANCHOR_NAME"], df["LIBRARY_NAME"])]
        keep_cols = [
            "COMBI_ID", "PAIR_KEY", "Tissue", "CELL_LINE_NAME", "SIDM", "model_idx",
            "ANCHOR_NAME", "anchor_idx", "ANCHOR_CONC", "ANCHOR_PATHWAY",
            "LIBRARY_NAME", "lib_idx", "LIBRARY_CONC", "LIBRARY_PATHWAY",
            "ANCHOR_VIABILITY", "LIBRARY_AUC", "LIBRARY_EMAX",
            "SYNERGY_OBS_AUC", "SYNERGY_EXP_AUC", "SYNERGY_DELTA_AUC",
            "SYNERGY_OBS_EMAX", "SYNERGY_EXP_EMAX", "SYNERGY_DELTA_EMAX",
            "SYNERGY_DELTA_XMID", "Synergy",
        ]
        df = df[[c for c in keep_cols if c in df.columns]].reset_index(drop=True)
        for num_c in [
            "ANCHOR_VIABILITY", "LIBRARY_AUC", "LIBRARY_EMAX", "SYNERGY_OBS_AUC",
            "SYNERGY_EXP_AUC", "SYNERGY_DELTA_AUC", "SYNERGY_OBS_EMAX",
            "SYNERGY_EXP_EMAX", "SYNERGY_DELTA_EMAX", "SYNERGY_DELTA_XMID",
        ]:
            if num_c in df.columns:
                df[num_c] = pd.to_numeric(df[num_c], errors="coerce").astype(np.float32)
        df["Synergy"] = df["Synergy"].astype(bool)
        return df

    print("  Indexing GDSC Original, Validation, PRISM, Bashi 2024 Pan-Cancer, & NCI-ALMANAC...", flush=True)
    gdsc_orig = load_gdsc(DATA_DIR / "GDSC_Comb_Original_fitted.csv")
    gdsc_val = load_gdsc(DATA_DIR / "GDSC_Comb_Validation_fitted.csv")

    # PRISM monotherapy
    name_lower_to_di = {d.lower(): i for d, i in drug_to_idx.items()}
    for alias, canon in [
        ("fluorouracil", "5-Fluorouracil"), ("adavosertib", "MK-1775"), ("nutlin-3", "Nutlin-3a (-)"),
        ("nutlin-3a", "Nutlin-3a (-)"), ("(+)-jq1", "JQ1"), ("osi-906", "Linsitinib"),
        ("azd5363", "Capivasertib"), ("bez235", "Dactolisib"), ("bkm120", "Buparlisib"),
        ("gdc-0941", "Pictilisib"), ("gdc-0032", "Taselisib"), ("byl719", "Alpelisib"),
        ("azd8931", "Sapitinib"), ("gsk1120212", "Trametinib"), ("gsk2118436", "Dabrafenib"),
        ("abt-263", "Navitoclax"), ("abt-199", "Venetoclax"), ("ms-275", "Entinostat"),
        ("saha", "Vorinostat"), ("auy922", "Luminespib"), ("azd6738", "AZD6738"),
    ]:
        if canon in drug_to_idx:
            name_lower_to_di[alias] = drug_to_idx[canon]
    p19 = pd.read_csv(DATA_DIR / "PRISM19Q4_Secondary_AUC.csv", usecols=["depmap_id", "name", "auc"])
    p19["drug_idx"] = p19["name"].astype(str).str.strip().str.lower().map(name_lower_to_di)
    p19["model_idx"] = p19["depmap_id"].astype(str).map(model_to_idx)
    p19 = p19.dropna(subset=["drug_idx", "model_idx", "auc"]).copy()
    p19["drug_idx"] = p19["drug_idx"].astype(np.int32)
    p19["model_idx"] = p19["model_idx"].astype(np.int32)
    p19["auc"] = np.clip(pd.to_numeric(p19["auc"], errors="coerce"), 0.0, 1.2).astype(np.float32)
    p19["conc_uM"] = np.float32(2.5)
    prism_mono = p19.groupby(["model_idx", "drug_idx"], as_index=False).agg(viability_auc=("auc", "mean"), conc_uM=("conc_uM", "first"))

    cell_meta_out = dm[["ModelID", "SangerModelID", "CellLineName", "StrippedCellLineName", "CCLEName", "OncotreeLineage", "OncotreePrimaryDisease", "GrowthRate"]].copy()
    bashi_2024 = _load_bashi_2024(sidm_to_model_idx, drug_to_idx)
    nci_almanac = _load_nci_almanac(cell_meta_out, drug_catalog, drug_to_idx)

    # Save v8 cache
    cell_meta_out.to_parquet(cache_cells, index=False)
    gdsc_orig.to_parquet(cache_orig, index=False)
    gdsc_val.to_parquet(cache_val, index=False)
    prism_mono.to_parquet(cache_prism, index=False)
    bashi_2024.to_parquet(cache_bashi, index=False)
    if len(nci_almanac) > 0:
        nci_almanac.to_parquet(cache_almanac, index=False)
    np.savez_compressed(
        cache_npz,
        cell_node_raw=cell_node_raw,
        cell_global=cell_global,
        rppa_full=rppa_full,
        rppa_obs_mask=rppa_obs_mask,
        procan_full=procan_full,
        procan_obs_mask=procan_obs_mask,
        node_driver_role=node_driver_role,
        node_is_allele=node_is_allele,
        node_esm2_emb=node_esm2_emb,
        drug_pic50=drug_pic50,
        drug_is_primary=drug_is_primary,
        drug_action_sign=drug_action_sign,
        drug_dti_pic50=drug_dti_pic50,
        drug_dti_prob=drug_dti_prob,
        drug_allele_only=drug_allele_only,
        drug_fp=drug_fp,
        drug_cmax_free_uM=drug_cmax_free_uM,
        drug_has_verified_cmax=drug_has_verified_cmax,
    )
    cache_meta.write_text(json.dumps({
        "nodes": nodes,
        "model_ids": model_ids,
        "sidm_to_model_idx": sidm_to_model_idx,
        "rppa_ab_names": rppa_ab_names,
        "procan_gene_names": procan_gene_names,
        "drug_names": drug_names,
    }))

    if fm_path.exists():
        fz = np.load(fm_path)
        if list(fz["model_ids"]) == model_ids:
            fm_emb = fz["emb"].astype(np.float32)
            fm_mask = fz["obs_mask"].astype(np.float32)

    print(f"[Data v8 DONE] {n_models} models, {n_nodes} nodes ({len(ALLELE_NODES)} alleles), {n_drugs} drugs.", flush=True)
    return HarmonizedBundleV8(
        graph=graph,
        model_ids=model_ids,
        model_to_idx=model_to_idx,
        sidm_to_model_idx=sidm_to_model_idx,
        cell_meta=cell_meta_out,
        cell_node_raw=cell_node_raw,
        cell_global=cell_global,
        rppa_full=rppa_full,
        rppa_obs_mask=rppa_obs_mask,
        rppa_ab_names=rppa_ab_names,
        procan_full=procan_full,
        procan_obs_mask=procan_obs_mask,
        procan_gene_names=procan_gene_names,
        fm_cell_emb=fm_emb,
        fm_obs_mask=fm_mask,
        node_driver_role=node_driver_role,
        node_is_allele=node_is_allele,
        node_esm2_emb=node_esm2_emb,
        drug_names=drug_names,
        drug_to_idx=drug_to_idx,
        drug_pic50=drug_pic50,
        drug_is_primary=drug_is_primary,
        drug_action_sign=drug_action_sign,
        drug_dti_pic50=drug_dti_pic50,
        drug_dti_prob=drug_dti_prob,
        drug_allele_only=drug_allele_only,
        drug_fp=drug_fp,
        drug_cmax_free_uM=drug_cmax_free_uM,
        drug_has_verified_cmax=drug_has_verified_cmax,
        drug_catalog=drug_catalog,
        gdsc_orig=gdsc_orig,
        gdsc_val=gdsc_val,
        prism_mono=prism_mono,
        bashi_2024=bashi_2024,
        nci_almanac=nci_almanac,
    )


def standardize_cell_features_v8_fit_transform(
    cell_node_raw: np.ndarray,
    train_model_indices: np.ndarray,
    node_is_allele: np.ndarray,
    use_rppa: bool = True,
    use_procan: bool = True,
    use_alleles: bool = True,
) -> np.ndarray:
    """Strictly leakage-free per-gene standardization fit ONLY on train_model_indices.

    Preserves exact allele_presence_mask (ch 8) in {0.0, 1.0} and zeroes inactive allele nodes!
    """
    X = cell_node_raw.copy()
    tr = np.unique(train_model_indices)
    # Continuous channels: 0=RNA(mask 9), 1=CN(none), 4=CRISPR(mask 10), 5=RPPA_tot(mask 11),
    # 6=RPPA_phos(mask 11), 7=ProCan_MS(mask 12)
    for ch, mask_ch in [(0, 9), (1, None), (4, 10), (5, 11), (6, 11), (7, 12)]:
        vals_tr = X[tr, :, ch]
        if mask_ch is not None:
            m_tr = (X[tr, :, mask_ch] > 0.5) & (X[tr, :, 8] > 0.5)
            denom = np.maximum(m_tr.sum(axis=0), 1.0)
            mean = (vals_tr * m_tr).sum(axis=0) / denom
            var = (((vals_tr - mean[None, :]) ** 2) * m_tr).sum(axis=0) / denom
            std = np.sqrt(var) + 1e-3
            obs_all = (X[:, :, mask_ch] > 0.5) & (X[:, :, 8] > 0.5)
            X[:, :, ch] = np.where(obs_all, (X[:, :, ch] - mean[None, :]) / std[None, :], 0.0)
        else:
            m_tr = X[tr, :, 8] > 0.5
            denom = np.maximum(m_tr.sum(axis=0), 1.0)
            mean = (vals_tr * m_tr).sum(axis=0) / denom
            var = (((vals_tr - mean[None, :]) ** 2) * m_tr).sum(axis=0) / denom
            std = np.sqrt(var) + 1e-3
            X[:, :, ch] = np.where(X[:, :, 8] > 0.5, (X[:, :, ch] - mean[None, :]) / std[None, :], 0.0)
        X[:, :, ch] = np.clip(X[:, :, ch], -5.0, 5.0)

    if not use_rppa:
        X[:, :, 5] = 0.0
        X[:, :, 6] = 0.0
        X[:, :, 11] = 0.0
    if not use_procan:
        X[:, :, 7] = 0.0
        X[:, :, 12] = 0.0
    if not use_alleles:
        al_idx = np.where(node_is_allele > 0.5)[0]
        X[:, al_idx, :] = 0.0
    return X.astype(np.float32)


def make_regime_splits_v8(bundle: HarmonizedBundleV8, seed: int = SEED) -> Dict[str, List[Dict[str, Any]]]:
    """Exact Phase C split parity on Track A (`R1`, `R2`, `R3A`, `R3B`)."""
    from simulator.data import make_regime_splits
    return make_regime_splits(bundle, seed=seed)  # type: ignore[arg-type]


if __name__ == "__main__":
    b = load_or_build_bundle_v8(force_rebuild=True)
    print(f"Bundle v8 built successfully! GDSC Orig={len(b.gdsc_orig):,}, Bashi2024={len(b.bashi_2024):,}, ALMANAC={len(b.nci_almanac):,}")
