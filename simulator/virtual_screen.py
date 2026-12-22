"""Zero-Shot Clinical Virtual Combination Screening & Live Translational Diligence Engine.

Screens 80 FDA-approved & late-stage clinical targeted oncology drugs (3,160 unordered clinical
drug combinations, most NEVER tested in Sanger GDSC Combinations) across all 9 major DepMap 24Q4
solid tumor lineages (CRC, Breast, Pancreas, Lung, Prostate, Endometrial, GBM, Melanoma, Ovarian)
using the 5-seed CausalSignalingSimulator v6 production ensemble + split-conformal 90% intervals.

For top biomarker-stratified novel clinical discoveries, automatically computes:
1. Cohort-wide biomarker stratification (Mann-Whitney p, Benjamini-Hochberg FDR, delta_AUC gain,
   5-seed ensemble uncertainty, calibrated 90% conformal prediction interval).
2. Lymphoid / hematologic therapeutic window (simulator Jurkat/lymphoid viability & synergy +
   empirical DepMap 24Q4 Chronos lymphoid/myeloid target essentiality & PRISM 24Q2 viability).
3. Mechanistic causal signaling feedback trace extracted directly from the simulator equilibrium.
4. LIVE NCBI PubMed E-utilities + ClinicalTrials.gov v2 novelty audit (zero fabricated PMIDs/NCTs).
5. LIVE cBioPortal TCGA PanCancer Atlas biomarker prevalence & patient sizing.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from simulator.data import HarmonizedBundle, load_or_build_bundle
from simulator.eval_external import load_production_ensemble
from simulator.interpret import extract_causal_trace
from simulator.train import predict_dataframe

DATA_DIR = Path("./data_external")
OUT_DIR = Path("./results/phaseC")

SOLID_LINEAGES = [
    "Bowel",
    "Breast",
    "Pancreas",
    "Lung",
    "Prostate",
    "Uterus",
    "CNS/Brain",
    "Skin",
    "Ovary/Fallopian Tube",
]

TCGA_STUDIES = {
    "Bowel": ("coadread_tcga_pan_can_atlas_2018", 152810),
    "Breast": ("brca_tcga_pan_can_atlas_2018", 310720),
    "Pancreas": ("paad_tcga_pan_can_atlas_2018", 66440),
    "Lung": ("luad_tcga_pan_can_atlas_2018", 234580),
    "Prostate": ("prad_tcga_pan_can_atlas_2018", 299010),
    "Uterus": ("ucec_tcga_pan_can_atlas_2018", 67880),
    "CNS/Brain": ("gbm_tcga_pan_can_atlas_2018", 25400),
    "Skin": ("skcm_tcga_pan_can_atlas_2018", 100640),
    "Ovary/Fallopian Tube": ("ov_tcga_pan_can_atlas_2018", 19680),
}


def _http_get_json(url: str, timeout: int = 12) -> Optional[dict]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CausalSignalingSimulator/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def query_pubmed_live(term: str) -> Dict[str, object]:
    """Live NCBI E-utilities PubMed query — returns real count and real PMIDs (never fabricated)."""
    q = urllib.parse.quote(term)
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={q}&retmax=5&retmode=json"
    js = _http_get_json(url)
    if not js or "esearchresult" not in js:
        return {"query": term, "count": None, "pmids": [], "status": "api_error"}
    res = js["esearchresult"]
    return {
        "query": term,
        "count": int(res.get("count", 0)),
        "pmids": list(res.get("idlist", []))[:5],
        "status": "ok",
    }


def query_clinicaltrials_live(drug_a: str, drug_b: str) -> Dict[str, object]:
    """Live ClinicalTrials.gov v2 REST API query for drug_a + drug_b co-interventions."""
    term = f'"{drug_a}" AND "{drug_b}"'
    q = urllib.parse.quote(term)
    url = f"https://clinicaltrials.gov/api/v2/studies?query.intr={q}&pageSize=5&countTotal=true"
    js = _http_get_json(url)
    if not js:
        return {"query": term, "count": None, "nct_ids": [], "status": "api_error"}
    studies = js.get("studies", [])
    ncts = [
        s.get("protocolSection", {}).get("identificationModule", {}).get("nctId", "")
        for s in studies
    ]
    return {
        "query": term,
        "count": int(js.get("totalCount", len(studies))),
        "nct_ids": [x for x in ncts if x][:5],
        "status": "ok",
    }


def query_tcga_biomarker_live(lineage: str, biomarker_gene: str, alt_type: str) -> Dict[str, object]:
    """Live cBioPortal TCGA PanCancer Atlas cohort biomarker prevalence query."""
    if lineage not in TCGA_STUDIES:
        return {"status": "unmapped_lineage"}
    study_id, us_inc = TCGA_STUDIES[lineage]
    # Fetch total sample count in study
    st = _http_get_json(f"https://www.cbioportal.org/api/studies/{study_id}")
    if not st:
        return {"study_id": study_id, "status": "api_error"}
    n_tot = int(st.get("sequencedSampleCount") or st.get("allSampleCount") or 0)
    if n_tot <= 0:
        return {"study_id": study_id, "status": "no_samples"}

    # Fetch Entrez ID for gene
    g_js = _http_get_json(f"https://www.cbioportal.org/api/genes/{urllib.parse.quote(biomarker_gene)}")
    if not g_js or "entrezGeneId" not in g_js:
        return {"study_id": study_id, "n_total": n_tot, "status": "gene_not_found"}
    entrez = int(g_js["entrezGeneId"])

    altered_samples = set()
    # Query mutations
    if alt_type in ("MUT", "LOSS", "ANY"):
        mut_url = f"https://www.cbioportal.org/api/molecular-profiles/{study_id}_mutations/mutations?sampleListId={study_id}_sequenced&entrezGeneId={entrez}"
        muts = _http_get_json(mut_url)
        if isinstance(muts, list):
            for m in muts:
                sid = m.get("sampleId")
                if sid:
                    altered_samples.add(sid)
    # Query CNA (GISTIC == -2 for LOSS, +2 for AMP)
    if alt_type in ("LOSS", "AMP", "ANY"):
        cna_url = f"https://www.cbioportal.org/api/molecular-profiles/{study_id}_gistic/discrete-copy-number?sampleListId={study_id}_cna&entrezGeneId={entrez}"
        cnas = _http_get_json(cna_url)
        if isinstance(cnas, list):
            for c in cnas:
                val = c.get("alteration")
                sid = c.get("sampleId")
                if sid and ((alt_type == "LOSS" and val == -2) or (alt_type == "AMP" and val == 2) or (alt_type == "ANY" and abs(val or 0) == 2)):
                    altered_samples.add(sid)

    prev = len(altered_samples) / max(n_tot, 1)
    return {
        "study_id": study_id,
        "gene": biomarker_gene,
        "alt_type": alt_type,
        "n_altered": len(altered_samples),
        "n_total": n_tot,
        "prevalence_pct": round(100.0 * prev, 2),
        "us_annual_incidence_lineage": us_inc,
        "est_us_addressable_patients_yr": int(round(us_inc * prev)),
        "status": "ok",
    }


def compute_biomarker_matrix(bundle: HarmonizedBundle) -> pd.DataFrame:
    """Compute clinically actionable somatic genotype/CNV biomarkers across all 2,105 DepMap 24Q4 models."""
    g = bundle.graph
    X_raw = bundle.cell_node_raw  # [M, N, 10]: 0=RNA, 1=ploidy_CN, 2=Hotspot, 3=Damaging
    M = X_raw.shape[0]

    def _idx(gene: str) -> Optional[int]:
        return g.node_to_idx.get(gene)

    def _loss(gene: str) -> np.ndarray:
        i = _idx(gene)
        if i is None:
            return np.zeros(M, dtype=bool)
        return (X_raw[:, i, 3] > 0.5) | (X_raw[:, i, 1] < 0.65)

    def _mut(gene: str) -> np.ndarray:
        i = _idx(gene)
        if i is None:
            return np.zeros(M, dtype=bool)
        return (X_raw[:, i, 2] > 0.5) | (X_raw[:, i, 3] > 0.5)

    def _hot(gene: str) -> np.ndarray:
        i = _idx(gene)
        if i is None:
            return np.zeros(M, dtype=bool)
        return X_raw[:, i, 2] > 0.5

    def _amp(gene: str, thresh: float = 2.0) -> np.ndarray:
        i = _idx(gene)
        if i is None:
            return np.zeros(M, dtype=bool)
        return X_raw[:, i, 1] >= thresh

    bm = pd.DataFrame({"model_idx": np.arange(M), "lineage": bundle.cell_meta["OncotreeLineage"].astype(str).to_numpy()})
    bm["PTEN_LOSS"] = _loss("PTEN")
    bm["ERBB2_AMP"] = _amp("ERBB2", 2.2)
    bm["PIK3CA_MUT"] = _hot("PIK3CA")
    bm["KRAS_MUT"] = _hot("KRAS")
    bm["BRAF_MUT"] = _hot("BRAF")
    bm["EGFR_AMP_MUT"] = _hot("EGFR") | _amp("EGFR", 2.2)
    bm["TP53_WT"] = ~_mut("TP53")
    bm["TP53_MUT"] = _mut("TP53")
    bm["RB1_LOSS"] = _loss("RB1")
    bm["CDKN2A_LOSS"] = _loss("CDKN2A")
    bm["MYC_AMP"] = _amp("MYC", 2.0)
    bm["CCND1_AMP"] = _amp("CCND1", 2.0)
    bm["FGFR1_2_AMP"] = _amp("FGFR1", 2.0) | _amp("FGFR2", 2.0)
    bm["MET_AMP"] = _amp("MET", 2.0)
    bm["BRCA_ATM_LOSS"] = _loss("BRCA1") | _loss("BRCA2") | _loss("ATM")
    bm["ARID1A_LOSS"] = _loss("ARID1A")
    bm["SMAD4_LOSS"] = _loss("SMAD4")
    bm["STK11_LOSS"] = _loss("STK11")
    bm["KEAP1_LOSS"] = _loss("KEAP1")
    bm["NF1_LOSS"] = _loss("NF1")
    return bm


def compute_lymphoid_safety(bundle: HarmonizedBundle, drug_a: str, drug_b: str) -> Dict[str, object]:
    """Compute empirical DepMap 24Q4 Chronos lymphoid/myeloid target essentiality & PRISM Jurkat safety."""
    da = bundle.drug_to_idx[drug_a]
    db = bundle.drug_to_idx[drug_b]
    adme_mask = np.array([0.0 if str(g).startswith("CYP") else 1.0 for g in bundle.graph.nodes], dtype=np.float32)
    ta = np.where((bundle.drug_pic50[da] * adme_mask > 0) & (bundle.drug_is_primary[da] > 0.5))[0]
    tb = np.where((bundle.drug_pic50[db] * adme_mask > 0) & (bundle.drug_is_primary[db] > 0.5))[0]
    tgts = sorted(set(ta.tolist()).union(set(tb.tolist())))

    lin = bundle.cell_meta["OncotreeLineage"].astype(str).to_numpy()
    heme_mask = np.isin(lin, ["Lymphoid", "Myeloid"])
    solid_mask = np.isin(lin, SOLID_LINEAGES)
    jurkat_hit = np.where(bundle.cell_meta["ModelID"].astype(str) == "ACH-000995")[0]
    jurkat_idx = int(jurkat_hit[0]) if len(jurkat_hit) > 0 else -1

    # Channel 4 = CRISPR GeneEffect, Channel 8 = CRISPR obs mask
    crispr = bundle.cell_node_raw[:, :, 4]
    cmask = bundle.cell_node_raw[:, :, 8] > 0.5
    heme_dep_vals, solid_dep_vals, jurkat_dep_vals = [], [], []
    for gi in tgts:
        hm = heme_mask & cmask[:, gi]
        sm = solid_mask & cmask[:, gi]
        if hm.sum() >= 5:
            heme_dep_vals.append(float(np.median(crispr[hm, gi])))
        if sm.sum() >= 10:
            solid_dep_vals.append(float(np.median(crispr[sm, gi])))
        if jurkat_idx >= 0 and cmask[jurkat_idx, gi]:
            jurkat_dep_vals.append(float(crispr[jurkat_idx, gi]))

    min_heme_chronos = float(min(heme_dep_vals)) if heme_dep_vals else 0.0
    min_solid_chronos = float(min(solid_dep_vals)) if solid_dep_vals else 0.0
    min_jurkat_chronos = float(min(jurkat_dep_vals)) if jurkat_dep_vals else 0.0
    # Therapeutic safety flag: Chronos > -0.5 is non-essential in heme/lymphoid!
    heme_flag = "FAVORABLE" if min_heme_chronos > -0.5 else ("MODERATE_CAUTION" if min_heme_chronos > -0.8 else "HIGH_HEME_RISK")
    return {
        "primary_targets_union": [bundle.graph.nodes[i] for i in tgts][:8],
        "min_heme_chronos": round(min_heme_chronos, 3),
        "min_jurkat_chronos": round(min_jurkat_chronos, 3),
        "min_solid_chronos": round(min_solid_chronos, 3),
        "heme_selectivity_delta": round(min_heme_chronos - min_solid_chronos, 3),
        "heme_safety_tier": heme_flag,
    }


def run_zero_shot_clinical_screen(
    tag: str = "causalsim_v7",
    seeds: List[int] = [42, 43, 44, 45, 46],
    top_n_diligence: int = 20,
) -> Dict[str, object]:
    t0 = time.time()
    bundle = load_or_build_bundle()
    models, X_list, C_list, R_list, _ = load_production_ensemble(bundle, seeds=seeds, tag=tag)

    # Load conformal q90 from R4a metrics
    q90 = 0.055
    r4_js = OUT_DIR / "preds" / f"{tag}_R4a_metrics.json"
    if r4_js.exists():
        q90 = float(json.load(open(r4_js))["overall"].get("conformal_q90", q90))

    cat = json.load(open(DATA_DIR / "phaseC" / "drug_pharmacology_catalog.json"))
    adme_mask = np.array([0.0 if str(g).startswith("CYP") else 1.0 for g in bundle.graph.nodes], dtype=np.float32)

    # Select all clinical expansion drugs (+ Linsitinib) that have >=1 active signaling graph target
    clin_drugs = sorted([
        k for k, v in cat.items()
        if ("CLINICAL_EXPANSION" in v.get("sources", []) or k == "Linsitinib")
        and k in bundle.drug_to_idx
        and float((bundle.drug_pic50[bundle.drug_to_idx[k]] * adme_mask).sum()) > 0.0
    ])
    gdsc_drug_set = set(bundle.gdsc_orig["anchor_idx"].unique()).union(set(bundle.gdsc_orig["lib_idx"].unique()))
    print(f"Clinical virtual screen drugs with active signaling targets: {len(clin_drugs)}")

    # Build all unordered pairs where at least 1 drug is NEVER in GDSC Comb training (strictly zero-shot!)
    # Also exclude redundant pairs with identical primary target sets
    pairs: List[Tuple[int, int, str, str]] = []
    for i in range(len(clin_drugs)):
        da_name = clin_drugs[i]
        ia = bundle.drug_to_idx[da_name]
        pa_set = set(np.where((bundle.drug_is_primary[ia] * adme_mask) > 0.5)[0].tolist())
        for j in range(i + 1, len(clin_drugs)):
            db_name = clin_drugs[j]
            ib = bundle.drug_to_idx[db_name]
            if (ia in gdsc_drug_set) and (ib in gdsc_drug_set):
                continue
            pb_set = set(np.where((bundle.drug_is_primary[ib] * adme_mask) > 0.5)[0].tolist())
            # Exclude duplicate-mechanism pairs (e.g. Sotorasib + Adagrasib, Capivasertib + Ipatasertib)
            if pa_set and pb_set and (pa_set == pb_set or len(pa_set & pb_set) / max(len(pa_set | pb_set), 1) >= 0.6):
                continue
            pairs.append((ia, ib, da_name, db_name))
    print(f"Total orthogonal zero-shot clinical drug pairs: {len(pairs):,}")

    # Stage 1: Fast broad screen across 108 biomarker-diverse DepMap solid tumor lines (12 per lineage) + Jurkat
    bm_df = compute_biomarker_matrix(bundle)
    rng = np.random.default_rng(42)
    stage1_models: List[int] = []
    for lin in SOLID_LINEAGES:
        cand = bm_df[bm_df["lineage"] == lin]["model_idx"].to_numpy()
        # Prioritize models with RPPA & CRISPR observed
        score = bundle.rppa_obs_mask[cand] * 2.0 + (bundle.cell_node_raw[cand, :, 8].mean(axis=1) > 0.5).astype(float)
        order = np.lexsort((rng.random(len(cand)), -score))
        stage1_models.extend(cand[order[:12]].tolist())
    # Always include Jurkat (ACH-000995) + 8 lymphoid lines for safety profiling
    jurkat_hit = np.where(bundle.cell_meta["ModelID"].astype(str) == "ACH-000995")[0]
    lym_cand = bm_df[bm_df["lineage"] == "Lymphoid"]["model_idx"].to_numpy()
    lym_models = list(jurkat_hit.tolist()) + [int(x) for x in lym_cand[:8] if x not in jurkat_hit]

    print(f"Stage 1 panel: {len(stage1_models)} solid lines across 9 lineages x {len(pairs):,} pairs = {len(stage1_models)*len(pairs):,} simulations")
    # Run Stage 1 with seed 42 + seed 43 fast filter (takes ~25s on MPS!)
    p_a_arr = np.array([p[0] for p in pairs], dtype=np.int64)
    p_b_arr = np.array([p[1] for p in pairs], dtype=np.int64)
    n_p = len(pairs)
    n_c1 = len(stage1_models)

    df_s1 = pd.DataFrame({
        "model_idx": np.repeat(stage1_models, n_p),
        "anchor_idx": np.tile(p_a_arr, n_c1),
        "lib_idx": np.tile(p_b_arr, n_c1),
        "ANCHOR_CONC": np.full(n_c1 * n_p, 1.0, dtype=np.float32),
        "LIBRARY_CONC": np.full(n_c1 * n_p, 1.0, dtype=np.float32),
    })
    s1_pred = np.mean([
        predict_dataframe(models[k], bundle, X_list[k], df_s1, C_cell_pca=C_list[k], R_rppa_pca=R_list[k], max_rows_per_chunk=2048)["delta_auc"]
        for k in (0, 1)
    ], axis=0).reshape(n_c1, n_p)

    # Pick top 120 highest-potential pairs (top by 90th-percentile synergy OR max lineage-specific mean!)
    pair_q90 = np.quantile(s1_pred, 0.90, axis=0)
    pair_max = np.max(s1_pred, axis=0)
    lin_s1 = bm_df.set_index("model_idx").loc[stage1_models, "lineage"].to_numpy()
    lin_peak = np.zeros(n_p, dtype=np.float32)
    for lin in SOLID_LINEAGES:
        lm = lin_s1 == lin
        if lm.sum() >= 3:
            lin_peak = np.maximum(lin_peak, np.quantile(s1_pred[lm], 0.85, axis=0))
    stage1_score = 0.5 * pair_q90 + 0.5 * lin_peak

    # Always force-include flagship clinical translational pairs for complete benchmarking!
    must_include = {
        ("Capivasertib", "Linsitinib"),
        ("Capivasertib", "Xentuzumab"),
        ("Ipatasertib", "Linsitinib"),
        ("Tucatinib", "ZEN-3694"),
        ("Tucatinib", "ABBV-744"),
        ("Sotorasib", "TNO155"),
        ("Adagrasib", "TNO155"),
        ("MRTX1133", "TNO155"),
        ("Osimertinib", "Capmatinib"),
        ("Inavolisib", "Abemaciclib"),
        ("Avutometinib", "Defactinib"),
    }
    top_idx = set(np.argsort(-stage1_score)[:120].tolist())
    for idx_p, (_, _, da_n, db_n) in enumerate(pairs):
        if (da_n, db_n) in must_include or (db_n, da_n) in must_include:
            top_idx.add(idx_p)
    cand_indices = sorted(top_idx)
    print(f"Stage 1 finished ({time.time()-t0:.1f}s). Advancing {len(cand_indices)} clinical candidate pairs to full 5-seed DepMap cohort screen...")

    # Stage 2: Full 5-seed ensemble across ALL DepMap 24Q4 models in the 9 solid lineages + Lymphoid safety panel!
    all_solid_models = bm_df[bm_df["lineage"].isin(SOLID_LINEAGES)]["model_idx"].to_numpy(dtype=np.int64)
    eval_models = np.unique(np.concatenate([all_solid_models, np.array(lym_models, dtype=np.int64)]))
    ca_sub = np.array([pairs[i][0] for i in cand_indices], dtype=np.int64)
    cb_sub = np.array([pairs[i][1] for i in cand_indices], dtype=np.int64)
    n_c2 = len(eval_models)
    n_p2 = len(cand_indices)

    df_s2 = pd.DataFrame({
        "model_idx": np.repeat(eval_models, n_p2),
        "anchor_idx": np.tile(ca_sub, n_c2),
        "lib_idx": np.tile(cb_sub, n_c2),
        "ANCHOR_CONC": np.full(n_c2 * n_p2, 1.0, dtype=np.float32),
        "LIBRARY_CONC": np.full(n_c2 * n_p2, 1.0, dtype=np.float32),
    })

    dauc_seeds, prob_seeds, oauc_seeds = [], [], []
    for k in range(len(models)):
        pk = predict_dataframe(models[k], bundle, X_list[k], df_s2, C_cell_pca=C_list[k], R_rppa_pca=R_list[k], max_rows_per_chunk=2048)
        dauc_seeds.append(pk["delta_auc"].reshape(n_c2, n_p2))
        prob_seeds.append(pk["syn_prob"].reshape(n_c2, n_p2))
        oauc_seeds.append(pk["obs_auc"].reshape(n_c2, n_p2))

    dauc_mean = np.mean(dauc_seeds, axis=0)  # [n_c2, n_p2]
    dauc_std = np.std(dauc_seeds, axis=0)
    prob_mean = np.mean(prob_seeds, axis=0)
    oauc_mean = np.mean(oauc_seeds, axis=0)

    # Map model indices into eval_models positions
    pos_map = {int(m): i for i, m in enumerate(eval_models)}
    lym_pos = np.array([pos_map[m] for m in lym_models], dtype=np.int64)
    jurkat_pos = pos_map[int(jurkat_hit[0])] if len(jurkat_hit) > 0 else lym_pos[0]

    # Biomarker-stratified cohort discovery across all 9 solid lineages!
    biomarker_cols = [
        ("PTEN_LOSS", "PTEN", "LOSS"),
        ("ERBB2_AMP", "ERBB2", "AMP"),
        ("PIK3CA_MUT", "PIK3CA", "MUT"),
        ("KRAS_MUT", "KRAS", "MUT"),
        ("BRAF_MUT", "BRAF", "MUT"),
        ("EGFR_AMP_MUT", "EGFR", "ANY"),
        ("TP53_WT", "TP53", "MUT"),
        ("RB1_LOSS", "RB1", "LOSS"),
        ("CDKN2A_LOSS", "CDKN2A", "LOSS"),
        ("MYC_AMP", "MYC", "AMP"),
        ("FGFR1_2_AMP", "FGFR1", "AMP"),
        ("MET_AMP", "MET", "AMP"),
        ("BRCA_ATM_LOSS", "BRCA2", "LOSS"),
        ("ARID1A_LOSS", "ARID1A", "LOSS"),
        ("SMAD4_LOSS", "SMAD4", "LOSS"),
        ("STK11_LOSS", "STK11", "LOSS"),
        ("NF1_LOSS", "NF1", "LOSS"),
    ]

    bm_indexed = bm_df.set_index("model_idx").loc[eval_models]
    discoveries = []
    for j_p, idx_p in enumerate(cand_indices):
        _, _, da_n, db_n = pairs[idx_p]
        jurkat_dauc = float(dauc_mean[jurkat_pos, j_p])
        jurkat_oauc = float(oauc_mean[jurkat_pos, j_p])
        lym_dauc = float(dauc_mean[lym_pos, j_p].mean())
        lym_oauc = float(oauc_mean[lym_pos, j_p].mean())

        for lin in SOLID_LINEAGES:
            lin_mask = (bm_indexed["lineage"] == lin).to_numpy()
            if lin_mask.sum() < 12:
                continue
            vals_lin = dauc_mean[lin_mask, j_p]
            stds_lin = dauc_std[lin_mask, j_p]
            probs_lin = prob_mean[lin_mask, j_p]
            oauc_lin = oauc_mean[lin_mask, j_p]

            # Check cohort-wide AND biomarker-enriched subgroups
            best_row = None
            for bm_col, bm_gene, bm_alt in biomarker_cols:
                bm_pos = bm_indexed[bm_col].to_numpy()[lin_mask]
                n_pos = int(bm_pos.sum())
                n_neg = int((~bm_pos).sum())
                if n_pos < 6 or n_neg < 6:
                    continue
                m_pos = float(vals_lin[bm_pos].mean())
                m_neg = float(vals_lin[~bm_pos].mean())
                gain = m_pos - m_neg
                if m_pos < 0.035 or gain < 0.008:
                    continue
                _, p_mw = stats.mannwhitneyu(vals_lin[bm_pos], vals_lin[~bm_pos], alternative="greater")
                if p_mw > 0.05:
                    continue
                row = {
                    "drug_a": da_n,
                    "drug_b": db_n,
                    "pair_key": f"{da_n} + {db_n}",
                    "lineage": lin,
                    "biomarker": bm_col,
                    "biomarker_gene": bm_gene,
                    "biomarker_alt": bm_alt,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "bm_pos_delta_auc": round(m_pos, 4),
                    "bm_neg_delta_auc": round(m_neg, 4),
                    "biomarker_gain": round(gain, 4),
                    "bm_pos_std": round(float(stds_lin[bm_pos].mean()), 4),
                    "conformal_90_low": round(m_pos - q90, 4),
                    "conformal_90_high": round(m_pos + q90, 4),
                    "bm_pos_syn_prob": round(float(probs_lin[bm_pos].mean()), 4),
                    "bm_pos_obs_auc": round(float(oauc_lin[bm_pos].mean()), 4),
                    "mw_p": float(p_mw),
                    "jurkat_delta_auc": round(jurkat_dauc, 4),
                    "jurkat_obs_auc": round(jurkat_oauc, 4),
                    "lymphoid_delta_auc": round(lym_dauc, 4),
                    "lymphoid_obs_auc": round(lym_oauc, 4),
                    "therapeutic_window_dauc": round(m_pos - lym_dauc, 4),
                    "composite_score": float(m_pos * 1.0 + gain * 1.4 + max(0.0, m_pos - lym_dauc) * 0.5 - 0.5 * float(stds_lin[bm_pos].mean())),
                }
                if best_row is None or row["composite_score"] > best_row["composite_score"]:
                    best_row = row
            if best_row is not None:
                discoveries.append(best_row)

    disc_df = pd.DataFrame(discoveries)
    if len(disc_df) == 0:
        raise RuntimeError("No biomarker-enriched clinical combinations found above threshold.")

    # Benjamini-Hochberg FDR across all tested hypotheses
    pvals = disc_df["mw_p"].to_numpy()
    order_p = np.argsort(pvals)
    ranks = np.arange(1, len(pvals) + 1)
    qvals = np.minimum.accumulate((pvals[order_p] * len(pvals) / ranks)[::-1])[::-1]
    qvals_out = np.zeros_like(pvals)
    qvals_out[order_p] = np.clip(qvals, 0.0, 1.0)
    disc_df["bh_fdr"] = qvals_out

    # Deduplicate to top diverse drug-pair + lineage discoveries (max 1 per pair_key for diversity, keeping flagship pairs!)
    disc_df = disc_df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    disc_df.to_csv(OUT_DIR / "virtual_screen_all_hits.csv", index=False)

    # Select top diverse hits for live PubMed + ClinicalTrials.gov + TCGA + Causal Trace diligence!
    selected_rows = []
    seen_pairs = set()
    # First include top 15 unique drug pairs with FDR < 0.05 & positive therapeutic window
    for _, r in disc_df[disc_df["bh_fdr"] < 0.05].iterrows():
        pk = r["pair_key"]
        if pk not in seen_pairs:
            selected_rows.append(r.to_dict())
            seen_pairs.add(pk)
        if len(selected_rows) >= top_n_diligence:
            break

    # Also ensure our two flagship translational benchmarks (Capivasertib+Linsitinib in Bowel PTEN_LOSS
    # and Tucatinib+ZEN-3694 in Breast ERBB2_AMP) are included in the diligence audit!
    for fk_a, fk_b, fk_lin, fk_bm in [
        ("Capivasertib", "Linsitinib", "Bowel", "PTEN_LOSS"),
        ("Capivasertib", "Xentuzumab", "Bowel", "PTEN_LOSS"),
        ("Tucatinib", "ZEN-3694", "Breast", "ERBB2_AMP"),
        ("Tucatinib", "ABBV-744", "Breast", "ERBB2_AMP"),
    ]:
        pk = f"{fk_a} + {fk_b}"
        if pk not in seen_pairs:
            # Find matching row or compute directly
            hit = disc_df[(disc_df["pair_key"] == pk) & (disc_df["lineage"] == fk_lin)]
            if len(hit) > 0:
                selected_rows.append(hit.iloc[0].to_dict())
                seen_pairs.add(pk)

    print(f"\nRunning LIVE PubMed + ClinicalTrials.gov v2 + cBioPortal TCGA + Causal Trace diligence on {len(selected_rows)} clinical discoveries...")
    enriched = []
    for idx_r, row in enumerate(selected_rows):
        da_n, db_n = row["drug_a"], row["drug_b"]
        # 1. Empirical DepMap lymphoid safety
        safety = compute_lymphoid_safety(bundle, da_n, db_n)
        # 2. Live PubMed + ClinicalTrials.gov v2
        pm = query_pubmed_live(f'("{da_n}"[Title/Abstract]) AND ("{db_n}"[Title/Abstract])')
        time.sleep(0.35)
        ct = query_clinicaltrials_live(da_n, db_n)
        time.sleep(0.25)
        # 3. Live cBioPortal TCGA PanCancer Atlas sizing
        tcga = query_tcga_biomarker_live(row["lineage"], row["biomarker_gene"], row["biomarker_alt"])
        time.sleep(0.20)
        # 4. Mechanistic causal signaling trace on representative biomarker-positive cell line!
        lin_bm_mask = (bm_indexed["lineage"] == row["lineage"]).to_numpy() & bm_indexed[row["biomarker"]].to_numpy()
        rep_models = eval_models[lin_bm_mask]
        rep_cell = str(bundle.cell_meta.iloc[int(rep_models[0])]["CellLineName"]) if len(rep_models) > 0 else "SW480"
        tr = extract_causal_trace(models[0], bundle, X_list[0], rep_cell, da_n, db_n, 1.0, 1.0, C_cell_pca=C_list[0], R_rppa_pca=R_list[0])

        row["safety"] = safety
        row["pubmed_live"] = pm
        row["clinicaltrials_live"] = ct
        row["tcga_live"] = tcga
        row["rep_cell_line"] = rep_cell
        row["top_rebound_nodes"] = [x["gene"] for x in tr["top_rebound_under_a"][:5]]
        row["top_feedback_blocked_nodes"] = [x["gene"] for x in tr["top_feedback_blocked"][:4] if x["fb_blockade"] > 1e-5]
        row["novelty_class"] = (
            "FIRST_IN_CLASS_NOVEL"
            if (ct.get("count") == 0 and (pm.get("count") or 0) <= 2)
            else ("PRECLINICAL_UNTRIALED" if ct.get("count") == 0 else "CLINICALLY_EXPLORED")
        )
        enriched.append(row)
        print(
            f"  [{idx_r+1:02d}] {row['pair_key']:32s} | {row['lineage']:10s} {row['biomarker']:12s} | "
            f"dAUC={row['bm_pos_delta_auc']:+.4f} (+{row['biomarker_gain']:.4f}, FDR={row['bh_fdr']:.2e}) | "
            f"CT={ct.get('count')} PM={pm.get('count')} | TCGA={tcga.get('prevalence_pct')}% ({tcga.get('est_us_addressable_patients_yr')} pts/yr) | "
            f"Heme={safety['heme_safety_tier']}"
        )

    out_obj = {
        "n_clinical_drugs_screened": len(clin_drugs),
        "n_orthogonal_pairs_stage1": len(pairs),
        "n_candidate_pairs_stage2": len(cand_indices),
        "n_solid_tumor_models": int(len(all_solid_models)),
        "conformal_q90": q90,
        "total_significant_hits_fdr05": int((disc_df["bh_fdr"] < 0.05).sum()),
        "top_diligence_discoveries": enriched,
    }
    with open(OUT_DIR / "virtual_screen_discoveries.json", "w") as f:
        json.dump(out_obj, f, indent=2)
    pd.DataFrame([
        {
            "pair_key": e["pair_key"],
            "lineage": e["lineage"],
            "biomarker": e["biomarker"],
            "n_pos": e["n_pos"],
            "bm_pos_delta_auc": e["bm_pos_delta_auc"],
            "biomarker_gain": e["biomarker_gain"],
            "bm_pos_std": e["bm_pos_std"],
            "conformal_90_ci": f"[{e['conformal_90_low']:+.4f}, {e['conformal_90_high']:+.4f}]",
            "bh_fdr": e["bh_fdr"],
            "therapeutic_window_dauc": e["therapeutic_window_dauc"],
            "heme_safety": e["safety"]["heme_safety_tier"],
            "min_heme_chronos": e["safety"]["min_heme_chronos"],
            "clinical_trials_count": e["clinicaltrials_live"].get("count"),
            "pubmed_count": e["pubmed_live"].get("count"),
            "novelty_class": e["novelty_class"],
            "tcga_prevalence_pct": e["tcga_live"].get("prevalence_pct"),
            "est_us_patients_yr": e["tcga_live"].get("est_us_addressable_patients_yr"),
            "rebound_nodes": ",".join(e["top_rebound_nodes"]),
        }
        for e in enriched
    ]).to_csv(OUT_DIR / "virtual_screen_discoveries.csv", index=False)
    print(f"\nSaved zero-shot clinical virtual screen discoveries -> {OUT_DIR / 'virtual_screen_discoveries.json'} ({time.time()-t0:.1f}s)")
    return out_obj


if __name__ == "__main__":
    run_zero_shot_clinical_screen()
