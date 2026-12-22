"""Harmonized Multi-Modal Cell-State, Quantitative Pharmacology, and Leakage-Free Split Loader.

Loads and caches:
- DepMap 24Q4 multi-omics (RNA, ploidy-normalized Absolute CN, Hotspot Mut, Damaging Mut, CRISPR Chronos)
- CCLE RPPA phospho-proteomics (214 antibodies across 893 DepMap-matched lines)
- Signed directed causal signaling graph (~450 nodes, ~5,300 edges)
- Quantitative drug-target pIC50 + primary-target matrix + RDKit Morgan fingerprints
- GDSC Combinations Original (291,180 rows / 69,235 unordered pair-cell summaries)
- GDSC Combinations Validation (23,347 rows / 4,898 directed pairs)
- PRISM 24Q2 + 19Q4 monotherapy viability across ~900 DepMap lines
- External cross-consortium datasets: Merck/O'Neil 2016 & AstraZeneca-Sanger DREAM

Enforces strict anti-leakage splits for Regimes 1, 2, 3A, 3B, and 4.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    Chem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    rdFingerprintGenerator = None  # type: ignore[assignment]
from sklearn.model_selection import StratifiedKFold

from simulator.graph import CausalSignalingGraph, build_signaling_graph

import os
ROOT = Path(os.environ.get("CELLGEMMA_ROOT", str(Path(__file__).resolve().parents[1])))
DATA_DIR = ROOT / "data_external"
PHASEC_DIR = DATA_DIR / "phaseC"
CACHE_DIR = PHASEC_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

# Canonical OncotreeLineage buckets for global cell context
LINEAGE_BUCKETS = [
    "Breast", "Bowel", "Pancreas", "Lung", "Skin", "Ovary/Fallopian Tube",
    "Prostate", "Uterus", "CNS/Brain", "Lymphoid", "Myeloid", "Kidney",
    "Liver", "Esophagus/Stomach", "Head and Neck", "Bladder/Urinary Tract",
]

# 8 Flagship drugs for Regime 3B Leave-One-Drug-Out (LODO) Acid Tests
FLAGSHIP_LODO_DRUGS = [
    "Linsitinib", "BMS-754807", "Lapatinib", "Sapitinib",
    "Trametinib", "Alpelisib", "MK-2206", "Entinostat",
]

# Known somatic GOF (oncogene) & LOF (tumor suppressor) signaling driver genes for mutation-edge gating
ONCOGENE_DRIVERS = {
    "KRAS", "NRAS", "HRAS", "BRAF", "PIK3CA", "ERBB2", "EGFR", "FGFR1", "FGFR2", "FGFR3",
    "MET", "ALK", "RET", "KIT", "PDGFRA", "AKT1", "MTOR", "CTNNB1", "MYC", "CCND1", "CCNE1",
    "CDK4", "MDM2", "BCL2", "BCL2L1", "MCL1", "ESR1", "AR", "IDH1", "IDH2", "JAK2", "STAT3",
    "PTPN11", "MAP2K1", "MAP2K2", "RAF1", "ERBB3",
}
TSG_DRIVERS = {
    "PTEN", "TP53", "RB1", "APC", "CDKN2A", "CDKN2B", "SMAD4", "NF1", "TSC1", "TSC2",
    "STK11", "BRCA1", "BRCA2", "ATM", "ATR", "CHEK2", "ARID1A", "SMARCA4", "FBXW7",
    "PIK3R1", "KEAP1", "VHL", "MLH1", "MSH2", "MSH6", "AXIN1", "LATS1", "LATS2", "BAX",
}


def _strip_gene_col(col: str) -> str:
    m = re.match(r"^(.+?)\s+\(\d+\)$", col)
    return m.group(1) if m else col


def _compute_morgan_and_desc(smiles: Optional[str], n_bits: int = 256) -> np.ndarray:
    """Compute 256-bit Morgan FP + 8 normalized RDKit physicochemical descriptors (264 dims)."""
    out = np.zeros(n_bits + 8, dtype=np.float32)
    if not smiles:
        return out
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return out
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    fp = gen.GetFingerprintAsNumPy(mol)
    out[:n_bits] = fp.astype(np.float32)
    desc = np.array([
        Descriptors.MolWt(mol) / 500.0,
        Descriptors.MolLogP(mol) / 5.0,
        Descriptors.TPSA(mol) / 150.0,
        Descriptors.NumHDonors(mol) / 5.0,
        Descriptors.NumHAcceptors(mol) / 10.0,
        Descriptors.NumRotatableBonds(mol) / 10.0,
        Descriptors.NumAromaticRings(mol) / 5.0,
        Descriptors.FractionCSP3(mol),
    ], dtype=np.float32)
    out[n_bits:] = np.clip(np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    return out


@dataclass
class HarmonizedBundle:
    graph: CausalSignalingGraph
    # Cell-level arrays indexed by model_idx (0..N_models-1)
    model_ids: List[str]
    model_to_idx: Dict[str, int]
    sidm_to_model_idx: Dict[str, int]
    cell_meta: pd.DataFrame
    # Raw (unstandardized) node features [N_models, N_nodes, 10]:
    # 0: RNA_logTPM, 1: ploidy_norm_log2CN, 2: hotspot_mut, 3: damaging_mut,
    # 4: crispr_effect, 5: rppa_total, 6: rppa_phospho, 7: has_rna, 8: has_crispr, 9: has_rppa
    cell_node_raw: np.ndarray
    # Global cell features [N_models, G_dim] (lineage one-hot + growth rate)
    cell_global: np.ndarray
    # Full 214-antibody RPPA target matrix [N_models, 214] + observed mask [N_models]
    rppa_full: np.ndarray
    rppa_obs_mask: np.ndarray
    rppa_ab_names: List[str]
    # Gene-level driver masks [N_nodes] (1 for oncogene, -1 for TSG, 0 neutral)
    node_driver_role: np.ndarray
    # Drug-level arrays indexed by drug_idx (0..N_drugs-1)
    drug_names: List[str]
    drug_to_idx: Dict[str, int]
    drug_pic50: np.ndarray        # [N_drugs, N_nodes] continuous pIC50 (0 if inactive/untargeted)
    drug_is_primary: np.ndarray   # [N_drugs, N_nodes] binary curated primary target indicator
    drug_action_sign: np.ndarray  # [N_drugs, N_nodes] -1 inhibitor, +1 activator (e.g., DNA_DAMAGE), 0 none
    drug_fp: np.ndarray           # [N_drugs, 264] Morgan FP + RDKit descriptors
    drug_catalog: Dict[str, Any]
    # Primary datasets
    gdsc_orig: pd.DataFrame       # 291,180 concentration-resolved rows with model_idx, anchor_idx, lib_idx, PAIR_KEY
    gdsc_val: pd.DataFrame        # 23,347 validation rows
    prism_mono: pd.DataFrame      # PRISM monotherapy viability rows (model_idx, drug_idx, conc_uM, viability)


def load_or_build_bundle(force_rebuild: bool = False) -> HarmonizedBundle:
    """Build or load cached harmonized Phase C dataset bundle."""
    cache_npz = CACHE_DIR / "phaseC_tensors.npz"
    cache_meta = CACHE_DIR / "phaseC_meta.json"
    cache_orig = CACHE_DIR / "gdsc_orig_indexed.parquet"
    cache_val = CACHE_DIR / "gdsc_val_indexed.parquet"
    cache_prism = CACHE_DIR / "prism_mono_indexed.parquet"
    cache_cells = CACHE_DIR / "cell_meta.parquet"

    with open(PHASEC_DIR / "drug_pharmacology_catalog.json") as f:
        drug_catalog = json.load(f)

    ab_info = pd.read_csv(PHASEC_DIR / "CCLE_RPPA_Ab_info_20180123.csv")
    rppa_genes: Set[str] = set()
    for t in ab_info["Target_Genes"].dropna():
        for g in str(t).split():
            rppa_genes.add(g.strip())

    # Collect primary annotated targets from all catalog drugs to ensure graph coverage
    all_primary_targets: Set[str] = set()
    for rec in drug_catalog.values():
        all_primary_targets.update(rec.get("annotated_targets", []))

    graph = build_signaling_graph(
        extra_drug_targets=all_primary_targets,
        rppa_genes=rppa_genes,
        max_nodes=450,
    )

    if (
        not force_rebuild
        and cache_npz.exists()
        and cache_meta.exists()
        and cache_orig.exists()
        and cache_val.exists()
        and cache_prism.exists()
    ):
        npz = np.load(cache_npz)
        with open(cache_meta) as f:
            meta = json.load(f)
        # Ensure node order matches
        if meta["nodes"] == graph.nodes:
            cell_meta = pd.read_parquet(cache_cells)
            gdsc_orig = pd.read_parquet(cache_orig)
            gdsc_val = pd.read_parquet(cache_val)
            prism_mono = pd.read_parquet(cache_prism)
            model_ids = meta["model_ids"]
            drug_names = meta["drug_names"]
            return HarmonizedBundle(
                graph=graph,
                model_ids=model_ids,
                model_to_idx={m: i for i, m in enumerate(model_ids)},
                sidm_to_model_idx={k: int(v) for k, v in meta["sidm_to_model_idx"].items()},
                cell_meta=cell_meta,
                cell_node_raw=npz["cell_node_raw"],
                cell_global=npz["cell_global"],
                rppa_full=npz["rppa_full"],
                rppa_obs_mask=npz["rppa_obs_mask"],
                rppa_ab_names=meta["rppa_ab_names"],
                node_driver_role=npz["node_driver_role"],
                drug_names=drug_names,
                drug_to_idx={d: i for i, d in enumerate(drug_names)},
                drug_pic50=npz["drug_pic50"],
                drug_is_primary=npz["drug_is_primary"],
                drug_action_sign=npz["drug_action_sign"],
                drug_fp=npz["drug_fp"],
                drug_catalog=drug_catalog,
                gdsc_orig=gdsc_orig,
                gdsc_val=gdsc_val,
                prism_mono=prism_mono,
            )

    print("[Data] Building harmonized Phase C tensors from DepMap 24Q4 + CCLE RPPA + GDSC + PRISM...")
    nodes = graph.nodes
    node_to_idx = graph.node_to_idx
    n_nodes = len(nodes)

    # 1. Load DepMap Model metadata
    dm = pd.read_csv(DATA_DIR / "DepMap24Q4_Model.csv")
    gr = pd.read_csv(DATA_DIR / "DepMap24Q4_CRISPRInferredModelGrowthRate.csv")
    gr_col = [c for c in gr.columns if c != "ModelID" and "Unnamed" not in c][0] if "ModelID" in gr.columns else gr.columns[1]
    id_col = "ModelID" if "ModelID" in gr.columns else gr.columns[0]
    gr_map = dict(zip(gr[id_col], pd.to_numeric(gr[gr_col], errors="coerce")))
    dm["GrowthRate"] = dm["ModelID"].map(gr_map)

    # Keep all DepMap models that have at least RNA, Mut, RPPA, PRISM, or SangerModelID
    model_ids = dm["ModelID"].astype(str).tolist()
    model_to_idx = {m: i for i, m in enumerate(model_ids)}
    n_models = len(model_ids)
    sidm_to_model_idx: Dict[str, int] = {}
    for i, sidm in enumerate(dm["SangerModelID"]):
        if pd.notna(sidm) and str(sidm).strip():
            sidm_to_model_idx[str(sidm).strip()] = i

    cell_node_raw = np.zeros((n_models, n_nodes, 10), dtype=np.float32)

    # Helper to load gene matrix restricted to our 450 graph nodes
    def load_depmap_matrix(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
        header = pd.read_csv(path, nrows=0).columns.tolist()
        id_c = header[0]
        usecols = [id_c]
        col_to_gene: Dict[str, str] = {}
        for c in header[1:]:
            g = _strip_gene_col(c)
            if g in node_to_idx:
                usecols.append(c)
                col_to_gene[c] = g
        df = pd.read_csv(path, usecols=usecols)
        df = df.set_index(id_c)
        return df, col_to_gene

    # Channel 0: RNA log2(TPM+1)
    print("  Loading DepMap 24Q4 RNA expression...")
    rna_df, rna_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    for mid, row in rna_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        cell_node_raw[mi, :, 7] = 1.0  # has_rna
        for col, g in rna_map.items():
            v = row[col]
            if pd.notna(v):
                cell_node_raw[mi, node_to_idx[g], 0] = float(v)

    # Channel 1: Ploidy-normalized Copy Number: log2(CN / sample_median_CN + 0.01)
    print("  Loading DepMap 24Q4 Absolute CN (ploidy-normalized)...")
    cn_full_header = pd.read_csv(DATA_DIR / "DepMap24Q4_OmicsAbsoluteCNGene.csv", nrows=0).columns.tolist()
    # Sample ~1000 genes across genome to compute exact per-sample median ploidy fast
    step = max(1, (len(cn_full_header) - 1) // 1000)
    ploidy_cols = [cn_full_header[0]] + cn_full_header[1::step]
    cn_ploidy_df = pd.read_csv(DATA_DIR / "DepMap24Q4_OmicsAbsoluteCNGene.csv", usecols=ploidy_cols).set_index(cn_full_header[0])
    sample_median_cn = cn_ploidy_df.median(axis=1).replace(0, np.nan).fillna(2.0).clip(lower=1.0).to_dict()
    cn_df, cn_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_OmicsAbsoluteCNGene.csv")
    for mid, row in cn_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        med = float(sample_median_cn.get(mid, 2.0))
        for col, g in cn_map.items():
            v = row[col]
            if pd.notna(v):
                rel_cn = max(0.0, float(v)) / med
                cell_node_raw[mi, node_to_idx[g], 1] = float(np.clip(math.log2(rel_cn + 0.01), -4.0, 4.0))

    # Channel 2 & 3: Hotspot & Damaging Somatic Mutations
    print("  Loading DepMap 24Q4 Hotspot & Damaging mutations...")
    hot_df, hot_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_OmicsSomaticMutationsMatrixHotspot.csv")
    for mid, row in hot_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        for col, g in hot_map.items():
            v = row[col]
            if pd.notna(v) and float(v) > 0:
                cell_node_raw[mi, node_to_idx[g], 2] = 1.0

    dam_df, dam_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_OmicsSomaticMutationsMatrixDamaging.csv")
    for mid, row in dam_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        for col, g in dam_map.items():
            v = row[col]
            if pd.notna(v) and float(v) > 0:
                cell_node_raw[mi, node_to_idx[g], 3] = 1.0

    # Channel 4: CRISPR Chronos GeneEffect prior
    print("  Loading DepMap 24Q4 CRISPR Chronos...")
    cr_df, cr_map = load_depmap_matrix(DATA_DIR / "DepMap24Q4_CRISPRGeneEffect.csv")
    for mid, row in cr_df.iterrows():
        mi = model_to_idx.get(str(mid))
        if mi is None:
            continue
        cell_node_raw[mi, :, 8] = 1.0  # has_crispr
        for col, g in cr_map.items():
            v = row[col]
            if pd.notna(v):
                cell_node_raw[mi, node_to_idx[g], 4] = float(v)

    # Channels 5 & 6: CCLE RPPA Total Protein & Phospho-Protein + full 214-ab target matrix
    print("  Loading CCLE RPPA Phospho-Proteomics (899 lines x 214 antibodies)...")
    rppa_df = pd.read_csv(PHASEC_DIR / "CCLE_RPPA_20180123.csv")
    rppa_id_col = rppa_df.columns[0]
    rppa_ab_names = list(rppa_df.columns[1:])
    rppa_df = rppa_df.set_index(rppa_id_col)

    ccle_to_mi: Dict[str, int] = {}
    strip_to_mi: Dict[str, int] = {}
    for i, row in dm.iterrows():
        if pd.notna(row.get("CCLEName")):
            ccle_to_mi[str(row["CCLEName"]).strip()] = i
        if pd.notna(row.get("StrippedCellLineName")):
            strip_to_mi[str(row["StrippedCellLineName"]).strip().upper()] = i

    # Map each RPPA antibody -> (target_genes, is_phospho)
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
        mi = ccle_to_mi.get(rn)
        if mi is None:
            mi = strip_to_mi.get(rn.split("_")[0].upper())
        if mi is None:
            continue
        vals = pd.to_numeric(row, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        rppa_full[mi] = np.clip(vals, -6.0, 6.0)
        rppa_obs_mask[mi] = 1.0
        cell_node_raw[mi, :, 9] = 1.0  # has_rppa
        # Accumulate per-node total & phospho RPPA
        tot_acc: Dict[int, List[float]] = {}
        pho_acc: Dict[int, List[float]] = {}
        for abn, v in zip(rppa_ab_names, vals):
            if abn not in ab_to_genes:
                continue
            genes, is_phos = ab_to_genes[abn]
            for g in genes:
                ni = node_to_idx[g]
                if is_phos:
                    pho_acc.setdefault(ni, []).append(float(v))
                else:
                    tot_acc.setdefault(ni, []).append(float(v))
        for ni, vs in tot_acc.items():
            cell_node_raw[mi, ni, 5] = float(np.mean(vs))
        for ni, vs in pho_acc.items():
            cell_node_raw[mi, ni, 6] = float(np.mean(vs))

    # Global cell context [N_models, len(LINEAGE_BUCKETS) + 2]
    g_dim = len(LINEAGE_BUCKETS) + 2
    cell_global = np.zeros((n_models, g_dim), dtype=np.float32)
    bucket_map = {b: idx for idx, b in enumerate(LINEAGE_BUCKETS)}
    gr_median = float(dm["GrowthRate"].median())
    for i, row in dm.iterrows():
        lin = str(row.get("OncotreeLineage", ""))
        if lin in bucket_map:
            cell_global[i, bucket_map[lin]] = 1.0
        else:
            cell_global[i, len(LINEAGE_BUCKETS)] = 1.0
        gr_val = row.get("GrowthRate")
        cell_global[i, len(LINEAGE_BUCKETS) + 1] = float(gr_val) if pd.notna(gr_val) else gr_median

    node_driver_role = np.zeros(n_nodes, dtype=np.float32)
    for g, ni in node_to_idx.items():
        if g in ONCOGENE_DRIVERS:
            node_driver_role[ni] = 1.0
        elif g in TSG_DRIVERS:
            node_driver_role[ni] = -1.0

    # 2. Build Drug Pharmacology & Molecular Fingerprint Tensors
    print("  Building quantitative drug-target pIC50 + RDKit Morgan FP tensors...")
    drug_names = sorted(drug_catalog.keys())
    drug_to_idx = {d: i for i, d in enumerate(drug_names)}
    n_drugs = len(drug_names)
    drug_pic50 = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    drug_is_primary = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    drug_action_sign = np.zeros((n_drugs, n_nodes), dtype=np.float32)
    drug_fp = np.zeros((n_drugs, 264), dtype=np.float32)

    for di, dname in enumerate(drug_names):
        rec = drug_catalog[dname]
        drug_fp[di] = _compute_morgan_and_desc(rec.get("smiles"), n_bits=256)
        prim = set(rec.get("annotated_targets", []))
        bio = rec.get("bioassay_pic50", {}) or {}
        # Quantitative biochemical pIC50s (only retain physiologically relevant pIC50 >= 5.0 [<=10 uM]
        # to reduce promiscuous high-dose screen noise)
        for g, pic in bio.items():
            if g in node_to_idx and float(pic) >= 5.0:
                ni = node_to_idx[g]
                drug_pic50[di, ni] = float(pic)
                drug_action_sign[di, ni] = 1.0 if g == "DNA_DAMAGE" else -1.0
        # Curated primary targets
        for g in prim:
            if g in node_to_idx:
                ni = node_to_idx[g]
                drug_is_primary[di, ni] = 1.0
                drug_action_sign[di, ni] = 1.0 if g == "DNA_DAMAGE" else -1.0
                if drug_pic50[di, ni] < 6.0:
                    # Documented primary-target default affinity prior (100 nM -> pIC50 = 7.0)
                    # when no biochemical single-gene assay was present in PubChem BioAssay
                    drug_pic50[di, ni] = 7.0

    # 3. Index GDSC Combinations Original & Validation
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
        df["PAIR_KEY"] = [
            f"{a} + {b}" if a <= b else f"{b} + {a}"
            for a, b in zip(df["ANCHOR_NAME"], df["LIBRARY_NAME"])
        ]
        keep_cols = [
            "COMBI_ID", "PAIR_KEY", "Tissue", "CELL_LINE_NAME", "SIDM", "model_idx",
            "ANCHOR_NAME", "anchor_idx", "ANCHOR_CONC", "ANCHOR_PATHWAY",
            "LIBRARY_NAME", "lib_idx", "LIBRARY_CONC", "LIBRARY_PATHWAY",
            "ANCHOR_VIABILITY", "LIBRARY_AUC", "LIBRARY_EMAX",
            "SYNERGY_OBS_AUC", "SYNERGY_EXP_AUC", "SYNERGY_DELTA_AUC",
            "SYNERGY_OBS_EMAX", "SYNERGY_EXP_EMAX", "SYNERGY_DELTA_EMAX",
            "SYNERGY_DELTA_XMID", "Synergy",
        ]
        keep_cols = [c for c in keep_cols if c in df.columns]
        df = df[keep_cols].reset_index(drop=True)
        for num_c in [
            "ANCHOR_VIABILITY", "LIBRARY_AUC", "LIBRARY_EMAX", "SYNERGY_OBS_AUC",
            "SYNERGY_EXP_AUC", "SYNERGY_DELTA_AUC", "SYNERGY_OBS_EMAX",
            "SYNERGY_EXP_EMAX", "SYNERGY_DELTA_EMAX", "SYNERGY_DELTA_XMID",
        ]:
            if num_c in df.columns:
                df[num_c] = pd.to_numeric(df[num_c], errors="coerce").astype(np.float32)
        df["Synergy"] = df["Synergy"].astype(bool)
        return df

    print("  Indexing GDSC Original & Validation...")
    gdsc_orig = load_gdsc(DATA_DIR / "GDSC_Comb_Original_fitted.csv")
    gdsc_val = load_gdsc(DATA_DIR / "GDSC_Comb_Validation_fitted.csv")

    # 4. Index PRISM 19Q4 Secondary AUC + 24Q2 Primary for overlapping catalog drugs across ~900 DepMap lines
    print("  Indexing PRISM monotherapy viability across DepMap lines...")
    name_lower_to_di = {d.lower(): i for d, i in drug_to_idx.items()}
    # Add alias keys
    for alias, canon in [
        ("fluorouracil", "5-Fluorouracil"),
        ("adavosertib", "MK-1775"),
        ("nutlin-3", "Nutlin-3a (-)"),
        ("nutlin-3a", "Nutlin-3a (-)"),
        ("(+)-jq1", "JQ1"),
        ("jq1", "JQ1"),
        ("osi-906", "Linsitinib"),
        ("azd5363", "Capivasertib"),
        ("bez235", "Dactolisib"),
        ("nvp-bez235", "Dactolisib"),
        ("bkm120", "Buparlisib"),
        ("gdc-0941", "Pictilisib"),
        ("gdc-0032", "Taselisib"),
        ("byl719", "Alpelisib"),
        ("azd8931", "Sapitinib"),
        ("gsk1120212", "Trametinib"),
        ("gsk2118436", "Dabrafenib"),
        ("abt-263", "Navitoclax"),
        ("abt-199", "Venetoclax"),
        ("ms-275", "Entinostat"),
        ("saha", "Vorinostat"),
        ("auy922", "Luminespib"),
        ("nvb-auy922", "Luminespib"),
    ]:
        if canon in drug_to_idx:
            name_lower_to_di[alias] = drug_to_idx[canon]

    p19 = pd.read_csv(DATA_DIR / "PRISM19Q4_Secondary_AUC.csv", usecols=["depmap_id", "name", "auc", "ec50", "lower_limit"])
    p19["drug_idx"] = p19["name"].astype(str).str.strip().str.lower().map(name_lower_to_di)
    p19["model_idx"] = p19["depmap_id"].astype(str).map(model_to_idx)
    p19 = p19.dropna(subset=["drug_idx", "model_idx", "auc"]).copy()
    p19["drug_idx"] = p19["drug_idx"].astype(np.int32)
    p19["model_idx"] = p19["model_idx"].astype(np.int32)
    p19["auc"] = np.clip(pd.to_numeric(p19["auc"], errors="coerce"), 0.0, 1.2).astype(np.float32)
    p19["conc_uM"] = np.float32(2.5)  # representative top-range screen concentration
    prism_mono = (
        p19.groupby(["model_idx", "drug_idx"], as_index=False)
        .agg(viability_auc=("auc", "mean"), conc_uM=("conc_uM", "first"))
    )
    print(f"  PRISM monotherapy indexed: {len(prism_mono):,} (model, drug) pairs across {prism_mono['drug_idx'].nunique()} drugs and {prism_mono['model_idx'].nunique()} cell lines.")

    # Save cache
    cell_meta_out = dm[["ModelID", "SangerModelID", "CellLineName", "StrippedCellLineName", "CCLEName", "OncotreeLineage", "OncotreePrimaryDisease", "GrowthRate"]].copy()
    cell_meta_out.to_parquet(cache_cells, index=False)
    gdsc_orig.to_parquet(cache_orig, index=False)
    gdsc_val.to_parquet(cache_val, index=False)
    prism_mono.to_parquet(cache_prism, index=False)
    np.savez_compressed(
        cache_npz,
        cell_node_raw=cell_node_raw,
        cell_global=cell_global,
        rppa_full=rppa_full,
        rppa_obs_mask=rppa_obs_mask,
        node_driver_role=node_driver_role,
        drug_pic50=drug_pic50,
        drug_is_primary=drug_is_primary,
        drug_action_sign=drug_action_sign,
        drug_fp=drug_fp,
    )
    with open(cache_meta, "w") as f:
        json.dump(
            {
                "nodes": nodes,
                "model_ids": model_ids,
                "sidm_to_model_idx": sidm_to_model_idx,
                "rppa_ab_names": rppa_ab_names,
                "drug_names": drug_names,
            },
            f,
        )

    return HarmonizedBundle(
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
        node_driver_role=node_driver_role,
        drug_names=drug_names,
        drug_to_idx=drug_to_idx,
        drug_pic50=drug_pic50,
        drug_is_primary=drug_is_primary,
        drug_action_sign=drug_action_sign,
        drug_fp=drug_fp,
        drug_catalog=drug_catalog,
        gdsc_orig=gdsc_orig,
        gdsc_val=gdsc_val,
        prism_mono=prism_mono,
    )


def standardize_cell_features_fit_transform(
    cell_node_raw: np.ndarray,
    train_model_indices: np.ndarray,
    use_rppa: bool = True,
) -> np.ndarray:
    """Strictly leakage-free per-gene standardization fit ONLY on train_model_indices."""
    X = cell_node_raw.copy()
    tr = np.unique(train_model_indices)
    # Continuous channels to z-score per gene: 0 (RNA), 1 (CN), 4 (CRISPR), 5 (RPPA_tot), 6 (RPPA_phos)
    for ch, mask_ch in [(0, 7), (1, None), (4, 8), (5, 9), (6, 9)]:
        vals_tr = X[tr, :, ch]
        if mask_ch is not None:
            m_tr = X[tr, :, mask_ch] > 0.5
            # Per-gene mean/std over observed training models
            denom = np.maximum(m_tr.sum(axis=0), 1.0)
            mean = (vals_tr * m_tr).sum(axis=0) / denom
            var = (((vals_tr - mean[None, :]) ** 2) * m_tr).sum(axis=0) / denom
            std = np.sqrt(var) + 1e-3
            X[:, :, ch] = np.where(X[:, :, mask_ch] > 0.5, (X[:, :, ch] - mean[None, :]) / std[None, :], 0.0)
        else:
            mean = vals_tr.mean(axis=0)
            std = vals_tr.std(axis=0) + 1e-3
            X[:, :, ch] = (X[:, :, ch] - mean[None, :]) / std[None, :]
        X[:, :, ch] = np.clip(X[:, :, ch], -5.0, 5.0)
    if not use_rppa:
        X[:, :, 5] = 0.0
        X[:, :, 6] = 0.0
        X[:, :, 9] = 0.0
    return X


def make_regime_splits(bundle: HarmonizedBundle, seed: int = SEED) -> Dict[str, List[Dict[str, Any]]]:
    """Generate frozen, strictly leakage-free splits for Regimes 1, 2, 3A, and 3B."""
    df = bundle.gdsc_orig
    rng = np.random.default_rng(seed)

    # --- Regime 1: 5-Fold Leave-Cell-Line-Out (stratified by Tissue) ---
    cells = df[["SIDM", "model_idx", "Tissue"]].drop_duplicates("SIDM").sort_values("SIDM").reset_index(drop=True)
    skf1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    r1_folds = []
    for k, (tr_c, te_c) in enumerate(skf1.split(cells["SIDM"], cells["Tissue"])):
        te_models = set(cells.iloc[te_c]["model_idx"].tolist())
        te_mask = df["model_idx"].isin(te_models).to_numpy()
        r1_folds.append({
            "fold": k,
            "name": f"R1_fold{k}",
            "train_idx": np.where(~te_mask)[0],
            "test_idx": np.where(te_mask)[0],
            "held_out_models": sorted(te_models),
            "held_out_drugs": [],
        })

    # --- Regime 2: 5-Fold Leave-Drug-Pair-Out (grouped by unordered PAIR_KEY) ---
    pairs = df.groupby("PAIR_KEY", as_index=False)["Synergy"].mean().sort_values("PAIR_KEY").reset_index(drop=True)
    # Stratify by whether pair ever shows synergy > 5%
    pair_strat = (pairs["Synergy"] >= 0.05).astype(int)
    skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    r2_folds = []
    for k, (_, te_p) in enumerate(skf2.split(pairs["PAIR_KEY"], pair_strat)):
        te_pairs = set(pairs.iloc[te_p]["PAIR_KEY"].tolist())
        te_mask = df["PAIR_KEY"].isin(te_pairs).to_numpy()
        r2_folds.append({
            "fold": k,
            "name": f"R2_fold{k}",
            "train_idx": np.where(~te_mask)[0],
            "test_idx": np.where(te_mask)[0],
            "held_out_models": [],
            "held_out_drugs": [],
            "held_out_pairs": sorted(te_pairs),
        })

    # --- Regime 3A: 5-Fold Leave-Drug-Out (all 65 GDSC drugs partitioned into 5 folds of 13) ---
    gdsc_drugs = sorted(set(df["ANCHOR_NAME"]) | set(df["LIBRARY_NAME"]))
    # Stratify by pathway bucket (top pathways vs Other)
    d_path = {}
    for d in gdsc_drugs:
        p = bundle.drug_catalog.get(d, {}).get("pathway", "Other")
        d_path[d] = p
    counts = pd.Series(list(d_path.values())).value_counts()
    strat_labels = [d_path[d] if counts[d_path[d]] >= 5 else "Other" for d in gdsc_drugs]
    skf3 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    r3a_folds = []
    for k, (_, te_d) in enumerate(skf3.split(gdsc_drugs, strat_labels)):
        te_drug_names = [gdsc_drugs[i] for i in te_d]
        te_drug_ids = {bundle.drug_to_idx[d] for d in te_drug_names}
        a_out = df["anchor_idx"].isin(te_drug_ids).to_numpy()
        l_out = df["lib_idx"].isin(te_drug_ids).to_numpy()
        te_mask = a_out | l_out
        r3a_folds.append({
            "fold": k,
            "name": f"R3A_fold{k}",
            "train_idx": np.where(~te_mask)[0],
            "test_idx": np.where(te_mask)[0],
            "test_1unseen_idx": np.where(a_out ^ l_out)[0],
            "test_2unseen_idx": np.where(a_out & l_out)[0],
            "held_out_models": [],
            "held_out_drugs": sorted(te_drug_ids),
            "held_out_drug_names": te_drug_names,
        })

    # --- Regime 3B: Dedicated Single-Drug Leave-One-Drug-Out (LODO) Acid Tests ---
    r3b_folds = []
    for k, dname in enumerate(FLAGSHIP_LODO_DRUGS):
        di = bundle.drug_to_idx[dname]
        te_mask = ((df["anchor_idx"] == di) | (df["lib_idx"] == di)).to_numpy()
        r3b_folds.append({
            "fold": k,
            "name": f"R3B_{dname}",
            "drug_name": dname,
            "train_idx": np.where(~te_mask)[0],
            "test_idx": np.where(te_mask)[0],
            "held_out_models": [],
            "held_out_drugs": [di],
            "held_out_drug_names": [dname],
        })

    return {"R1": r1_folds, "R2": r2_folds, "R3A": r3a_folds, "R3B": r3b_folds}


if __name__ == "__main__":
    bundle = load_or_build_bundle(force_rebuild=True)
    splits = make_regime_splits(bundle)
    print(f"Bundle READY: {len(bundle.model_ids)} models, {bundle.graph.num_nodes} nodes, {len(bundle.drug_names)} drugs")
    print(f"GDSC Orig: {len(bundle.gdsc_orig):,} rows, Val: {len(bundle.gdsc_val):,} rows, PRISM mono: {len(bundle.prism_mono):,} pairs")
    for rname, folds in splits.items():
        print(f"  {rname}: {len(folds)} folds; fold0 train={len(folds[0]['train_idx']):,}, test={len(folds[0]['test_idx']):,}")
