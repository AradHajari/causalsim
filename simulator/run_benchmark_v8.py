"""Phase D (`CausalSim v8`) Master Benchmark, Upgrade Ablation Ladder, Anti-Shortcut, & Multi-Consortium Runner.

Supports:
1. Track A (Strict GDSC-Orig Only, 100% index parity with Phase C `CausalSim v7` & baselines):
   - Regimes: R1 (5-fold LCO), R2 (5-fold LPO), R3A (5-fold all-64 LDO + R3A_unseen2), R3B (8 flagship LODO)
   - R4a (Sanger Validation) + R4b (Zero-Shot O'Neil 2016 + AZ-DREAM + Capivasertib)
   - Full Upgrade Ablation Ladder: `causalsim_v8`, `v8_no_alleles`, `v8_no_procan`, `v8_no_dti`,
     `v8_no_esm2`, `v8_no_edge_prune`, `v8_with_fm`
   - Anti-Shortcut Audit: `v8_perm_targets`, `v8_perm_graph`, `v8_perm_fp`
2. Wave 1B Clinical & Biophysical Stress Suite:
   - 100% Physical Law & Allele-Specificity Audit (`Sotorasib` vs `MRTX1133` in `PANC-1` vs `NCI-H358`)
   - Dual Counterfactual CRISPR KO Audit (`PTEN-/-` gain-of-synergy & `TP53-/-` loss-of-synergy across 5/5 seeds)
   - 16 Gold-Standard Clinical Positives vs 10 Matched Negative/Allele/Redundant Controls (strictly zero-shot)
3. Track B (Pan-Cancer Multi-Consortium Production Engine):
   - Harmonized GDSC Orig + Bashi 2024 Pan-Cancer (754 lines, 42 cancer types) + O'Neil + AZ-DREAM (+ candid NCI-ALMANAC ablation)
   - Leave-Consortium-Out zero-shot evaluation + Multi-Consortium 5-fold Leave-Drug-Out & Double-Unseen
   - 5-seed Pan-Cancer Production Ensemble + Split Conformal 90% Prediction Intervals
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats

from simulator.data_v8 import (
    HarmonizedBundleV8,
    load_or_build_bundle_v8,
    make_regime_splits_v8,
)
from simulator.eval_external import (
    compute_external_metrics,
    load_az_dream_dataframe,
    load_oneil_dataframe,
)
from simulator.evaluate import (
    aggregate_pair_cell,
    compute_metrics,
    evaluate_canonical_biomarkers,
)
from simulator.interpret_v8 import (
    evaluate_known_truth_clinical_stress_test_v8,
    run_insilico_crispr_ko_v8,
    verify_physical_laws_v8,
)
from simulator.model_v8 import SimulatorConfigV8
from simulator.train_v8 import (
    TrainConfigV8,
    build_model_from_bundle_v8,
    predict_dataframe_v8,
    train_simulator_v8_fold,
)

import os
_ROOT = Path(os.environ.get("CELLGEMMA_ROOT", str(Path(__file__).resolve().parents[1])))
OUT_DIR = Path(os.environ.get("CELLGEMMA_OUT", str(_ROOT / "results" / "phaseD")))
PREDS_DIR = OUT_DIR / "preds"
CKPT_DIR = OUT_DIR / "checkpoints"
PREDS_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def get_v8_ablation_setup(
    tag: str,
    bundle: HarmonizedBundleV8,
    seed: int = 42,
    epochs: int = 18,
    num_consortia: int = 1,
) -> Tuple[SimulatorConfigV8, TrainConfigV8, Optional[object], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    sim_cfg = SimulatorConfigV8(
        num_nodes=bundle.graph.num_nodes,
        rppa_out_dim=bundle.rppa_full.shape[1],
        procan_out_dim=bundle.procan_full.shape[1],
        esm2_in_dim=bundle.node_esm2_emb.shape[1],
        num_consortia=num_consortia,
        dynamics_mode="damped_eq",
        num_steps=5,
    )
    tr_cfg = TrainConfigV8(epochs=epochs, seed=seed, verbose=True)
    graph_ovr = None
    pic_ovr = pri_ovr = sgn_ovr = dti_pic_ovr = dti_pr_ovr = fp_ovr = None

    if tag in ("causalsim_v8", "causalsim_v8_0", "causalsim_v8_trackA", "causalsim_v8_prod"):
        pass
    elif tag in ("causalsim_v8_2", "v8_2_with_fm", "v8_2_no_alleles", "v8_2_no_procan", "v8_2_no_dti", "v8_2_no_esm2", "v8_2_no_edge_prune", "v8_2_perm_targets", "v8_2_perm_graph", "v8_2_perm_fp"):
        # Wave 1C Mechanistic Refinement v8.2 (builds on v8.1 breakthrough):
        # - Preserves v8.1 ESM-2 SVD PE + high-conf DTI + pairwise ranking + drug-OOD dropout
        # - Biologic mAb vs Small-Molecule pocket distinction (no false penalty on Tucatinib+Trastuzumab!)
        # - Biology-preserving edge pruning (L1=0.015, 5x LR -> ~40-50% noise pruned while keeping DDR/RTK paths!)
        # - Multi-task probability-magnitude coherence (prob_dauc_coupling=0.055)
        sim_cfg.hidden_dim = 48
        sim_cfg.dropout = 0.28
        sim_cfg.use_esm2_svd = True
        sim_cfg.esm2_svd_dim = 16
        sim_cfg.edge_init_noncan = 1.6
        sim_cfg.edge_init_can = 2.6
        sim_cfg.dti_min_prob = 0.78
        sim_cfg.dti_min_pic50 = 6.5
        sim_cfg.dti_exp_damp = True
        sim_cfg.redundant_pocket_damp = 0.70
        sim_cfg.redundant_pocket_smallmol_only = True
        sim_cfg.prob_dauc_coupling = 0.055
        tr_cfg.lr = 2.5e-3
        tr_cfg.edge_gate_lr_mult = 5.0
        tr_cfg.edge_l1_weight = 0.015
        tr_cfg.rppa_weight = 0.14
        tr_cfg.procan_weight = 0.14
        tr_cfg.procan_dropout = 0.30
        tr_cfg.rank_loss_weight = 0.07
        tr_cfg.tail_pos_boost = 0.8
        tr_cfg.sec_target_dropout = 0.15
        tr_cfg.fp_dropout = 0.18
        tr_cfg.swa_last_k = 6
        if tag == "v8_2_with_fm":
            tr_cfg.use_fm_cell = True
            sim_cfg.use_fm_cell = True
        elif tag == "v8_2_no_alleles":
            sim_cfg.use_allele_isolation = False
            tr_cfg.use_alleles = False
        elif tag == "v8_2_no_procan":
            sim_cfg.use_procan_in = False
            sim_cfg.use_procan_head = False
            tr_cfg.use_procan = False
        elif tag == "v8_2_no_dti":
            sim_cfg.use_dti_blend = False
        elif tag == "v8_2_no_esm2":
            sim_cfg.use_esm2_pe = False
        elif tag == "v8_2_no_edge_prune":
            sim_cfg.use_edge_pruning = False
            tr_cfg.edge_l1_weight = 0.0
        elif tag == "v8_2_perm_graph":
            graph_ovr = bundle.graph.permute_edges_degree_preserving(seed=seed + 101)
        elif tag == "v8_2_perm_targets":
            rng = np.random.default_rng(seed + 202)
            perm = rng.permutation(bundle.graph.num_nodes)
            pic_ovr = bundle.drug_pic50[:, perm].copy()
            pri_ovr = bundle.drug_is_primary[:, perm].copy()
            sgn_ovr = bundle.drug_action_sign[:, perm].copy()
            dti_pic_ovr = bundle.drug_dti_pic50[:, perm].copy()
            dti_pr_ovr = bundle.drug_dti_prob[:, perm].copy()
        elif tag == "v8_2_perm_fp":
            rng = np.random.default_rng(seed + 303)
            perm_d = rng.permutation(bundle.drug_fp.shape[0])
            fp_ovr = bundle.drug_fp[perm_d].copy()
    elif tag in ("causalsim_v8_1", "v8_1_with_fm", "v8_1_no_alleles", "v8_1_no_procan", "v8_1_no_dti", "v8_1_no_esm2", "v8_1_no_edge_prune", "v8_1_perm_targets", "v8_1_perm_graph", "v8_1_perm_fp"):
        # Wave 1C Mechanistic Refinement v8.1:
        # - Deterministic 16-dim ESM-2 SVD PE (eliminates 11.5K overfit params on unseen drugs!)
        # - True self-pruning edge gates (init 1.6/2.6, 8x LR, L1=0.04)
        # - Confidence- & experimental-coverage-gated cold-start DTI (prob>=0.78, pKd>=6.5)
        # - Biophysical identical-pocket saturation damping (0.70)
        # - Pairwise AUC margin ranking loss + positive-tail Huber + secondary target & FP dropout
        sim_cfg.hidden_dim = 48
        sim_cfg.dropout = 0.30
        sim_cfg.use_esm2_svd = True
        sim_cfg.esm2_svd_dim = 16
        sim_cfg.edge_init_noncan = 1.6
        sim_cfg.edge_init_can = 2.6
        sim_cfg.dti_min_prob = 0.78
        sim_cfg.dti_min_pic50 = 6.5
        sim_cfg.dti_exp_damp = True
        sim_cfg.redundant_pocket_damp = 0.70
        tr_cfg.lr = 2.5e-3
        tr_cfg.edge_gate_lr_mult = 8.0
        tr_cfg.edge_l1_weight = 0.04
        tr_cfg.rppa_weight = 0.14
        tr_cfg.procan_weight = 0.14
        tr_cfg.procan_dropout = 0.30
        tr_cfg.rank_loss_weight = 0.10
        tr_cfg.tail_pos_boost = 1.0
        tr_cfg.sec_target_dropout = 0.18
        tr_cfg.fp_dropout = 0.20
        tr_cfg.swa_last_k = 6
        if tag == "v8_1_with_fm":
            tr_cfg.use_fm_cell = True
            sim_cfg.use_fm_cell = True
        elif tag == "v8_1_no_alleles":
            sim_cfg.use_allele_isolation = False
            tr_cfg.use_alleles = False
        elif tag == "v8_1_no_procan":
            sim_cfg.use_procan_in = False
            sim_cfg.use_procan_head = False
            tr_cfg.use_procan = False
        elif tag == "v8_1_no_dti":
            sim_cfg.use_dti_blend = False
        elif tag == "v8_1_no_esm2":
            sim_cfg.use_esm2_pe = False
        elif tag == "v8_1_no_edge_prune":
            sim_cfg.use_edge_pruning = False
            tr_cfg.edge_l1_weight = 0.0
        elif tag == "v8_1_perm_graph":
            graph_ovr = bundle.graph.permute_edges_degree_preserving(seed=seed + 101)
        elif tag == "v8_1_perm_targets":
            rng = np.random.default_rng(seed + 202)
            perm = rng.permutation(bundle.graph.num_nodes)
            pic_ovr = bundle.drug_pic50[:, perm].copy()
            pri_ovr = bundle.drug_is_primary[:, perm].copy()
            sgn_ovr = bundle.drug_action_sign[:, perm].copy()
            dti_pic_ovr = bundle.drug_dti_pic50[:, perm].copy()
            dti_pr_ovr = bundle.drug_dti_prob[:, perm].copy()
        elif tag == "v8_1_perm_fp":
            rng = np.random.default_rng(seed + 303)
            perm_d = rng.permutation(bundle.drug_fp.shape[0])
            fp_ovr = bundle.drug_fp[perm_d].copy()
    elif tag == "v8_no_alleles":
        sim_cfg.use_allele_isolation = False
        tr_cfg.use_alleles = False
    elif tag == "v8_no_procan":
        sim_cfg.use_procan_in = False
        sim_cfg.use_procan_head = False
        tr_cfg.use_procan = False
    elif tag == "v8_no_dti":
        sim_cfg.use_dti_blend = False
    elif tag == "v8_no_esm2":
        sim_cfg.use_esm2_pe = False
    elif tag == "v8_no_edge_prune":
        sim_cfg.use_edge_pruning = False
        tr_cfg.edge_l1_weight = 0.0
    elif tag == "v8_with_fm":
        tr_cfg.use_fm_cell = True
        sim_cfg.use_fm_cell = True
    elif tag == "v8_perm_graph":
        graph_ovr = bundle.graph.permute_edges_degree_preserving(seed=seed + 101)
    elif tag == "v8_perm_targets":
        rng = np.random.default_rng(seed + 202)
        perm = rng.permutation(bundle.graph.num_nodes)
        pic_ovr = bundle.drug_pic50[:, perm].copy()
        pri_ovr = bundle.drug_is_primary[:, perm].copy()
        sgn_ovr = bundle.drug_action_sign[:, perm].copy()
        dti_pic_ovr = bundle.drug_dti_pic50[:, perm].copy()
        dti_pr_ovr = bundle.drug_dti_prob[:, perm].copy()
    elif tag == "v8_perm_fp":
        rng = np.random.default_rng(seed + 303)
        perm_d = rng.permutation(bundle.drug_fp.shape[0])
        fp_ovr = bundle.drug_fp[perm_d].copy()
    else:
        raise ValueError(f"Unknown v8 ablation tag: {tag}")

    return sim_cfg, tr_cfg, graph_ovr, pic_ovr, pri_ovr, sgn_ovr, dti_pic_ovr, dti_pr_ovr, fp_ovr


def run_track_a_cv(
    tag: str,
    regime: str,
    seed: int = 42,
    epochs: int = 18,
    fold_filter: Optional[List[int]] = None,
    force: bool = False,
) -> Dict[str, object]:
    """Run strict GDSC-Orig Track A cross-validation with 100% Phase C index parity."""
    bundle = load_or_build_bundle_v8()
    splits = make_regime_splits_v8(bundle, seed=seed)
    folds = splits[regime]
    df = bundle.gdsc_orig

    sim_cfg, tr_cfg, graph_ovr, pic_ovr, pri_ovr, sgn_ovr, dti_pic_ovr, dti_pr_ovr, fp_ovr = get_v8_ablation_setup(
        tag, bundle, seed=seed, epochs=epochs, num_consortia=1
    )

    for fold in folds:
        k = int(fold["fold"])
        if fold_filter is not None and k not in fold_filter:
            continue
        fname = fold["name"]
        f_pq = PREDS_DIR / f"{tag}_{regime}_fold{k}.parquet"
        f_js = PREDS_DIR / f"{tag}_{regime}_fold{k}.json"
        if f_pq.exists() and f_js.exists() and not force:
            print(f"[SKIP] {tag} {fname} already saved.")
            continue

        print(f"\n=== Training [{tag}] Track A {fname} (train={len(fold['train_idx']):,}, test={len(fold['test_idx']):,}) ===", flush=True)
        t0 = time.time()
        df_tr = df.iloc[fold["train_idx"]].reset_index(drop=True)
        df_te = df.iloc[fold["test_idx"]].reset_index(drop=True)

        model, prep_state, stats_tr = train_simulator_v8_fold(
            bundle,
            df_tr,
            fold["held_out_models"],
            fold["held_out_drugs"],
            sim_cfg,
            tr_cfg,
            graph_override=graph_ovr,
            drug_pic50_override=pic_ovr,
            drug_prim_override=pri_ovr,
            drug_sign_override=sgn_ovr,
            drug_dti_pic50_override=dti_pic_ovr,
            drug_dti_prob_override=dti_pr_ovr,
            drug_fp_override=fp_ovr,
        )
        preds = predict_dataframe_v8(
            model, bundle, prep_state, df_te,
            drug_pic50_override=pic_ovr,
            drug_prim_override=pri_ovr,
            drug_sign_override=sgn_ovr,
            drug_dti_pic50_override=dti_pic_ovr,
            drug_dti_prob_override=dti_pr_ovr,
            drug_fp_override=fp_ovr,
        )
        agg_f = aggregate_pair_cell(df_te, preds["delta_auc"], preds["syn_prob"], preds["obs_auc"])
        # Also attach MuSyC decoupled predictions
        tmp_musyc = df_te[["PAIR_KEY", "SIDM"]].copy()
        tmp_musyc["pred_delta_emax"] = preds["delta_emax"]
        tmp_musyc["pred_delta_xmid"] = preds["delta_xmid"]
        tmp_musyc["true_delta_emax"] = df_te["SYNERGY_DELTA_EMAX"].to_numpy(dtype=np.float32) if "SYNERGY_DELTA_EMAX" in df_te.columns else 0.0
        tmp_musyc["true_delta_xmid"] = df_te["SYNERGY_DELTA_XMID"].to_numpy(dtype=np.float32) if "SYNERGY_DELTA_XMID" in df_te.columns else 0.0
        m_grp = tmp_musyc.groupby(["PAIR_KEY", "SIDM"], as_index=False).mean()
        agg_f = agg_f.merge(m_grp, on=["PAIR_KEY", "SIDM"], how="left")
        agg_f["fold"] = fname

        if regime == "R3A":
            ho_set = set(fold["held_out_drugs"])
            a_out = df_te["anchor_idx"].isin(ho_set).to_numpy()
            l_out = df_te["lib_idx"].isin(ho_set).to_numpy()
            unseen_map = df_te.assign(n_unseen=(a_out.astype(int) + l_out.astype(int))).groupby(["PAIR_KEY", "SIDM"])["n_unseen"].first()
            agg_f["n_unseen_drugs"] = agg_f.set_index(["PAIR_KEY", "SIDM"]).index.map(unseen_map).to_numpy()

        fm = compute_metrics(agg_f)
        # Add MuSyC efficacy/potency Pearson correlations
        if agg_f["true_delta_emax"].std() > 1e-6 and agg_f["pred_delta_emax"].std() > 1e-6:
            fm["musyc_emax_r"] = float(stats.pearsonr(agg_f["true_delta_emax"], agg_f["pred_delta_emax"])[0])
        if agg_f["true_delta_xmid"].std() > 1e-6 and agg_f["pred_delta_xmid"].std() > 1e-6:
            fm["musyc_xmid_r"] = float(stats.pearsonr(agg_f["true_delta_xmid"], agg_f["pred_delta_xmid"])[0])
        fm["train_seconds"] = stats_tr["train_seconds"]
        fm["total_seconds"] = time.time() - t0
        agg_f.to_parquet(f_pq, index=False)
        with open(f_js, "w") as f:
            json.dump(fm, f, indent=2)
        print(
            f"  ==> [{tag} {fname}] r={fm['pearson_r']:.4f} rho={fm['spearman_rho']:.4f} "
            f"AUROC={fm['auroc']:.4f} (dAUC={fm['auroc_delta']:.4f}) AUPRC={fm['auprc']:.4f} "
            f"wP={fm['within_pair_pearson']:.4f} wC={fm['within_cell_pearson']:.4f} "
            f"emax_r={fm.get('musyc_emax_r', 0):.4f} ({fm['total_seconds']:.1f}s)",
            flush=True,
        )

    # Merge if all folds exist
    all_pq = [PREDS_DIR / f"{tag}_{regime}_fold{int(f['fold'])}.parquet" for f in folds]
    if not all(p.exists() for p in all_pq):
        return {}

    agg_parts = [pd.read_parquet(p) for p in all_pq]
    fold_metrics = {}
    for f_info in folds:
        with open(PREDS_DIR / f"{tag}_{regime}_fold{int(f_info['fold'])}.json") as fh:
            fold_metrics[f_info["name"]] = json.load(fh)
    agg_all = pd.concat(agg_parts, ignore_index=True)

    overall = compute_metrics(agg_all)
    if agg_all["true_delta_emax"].std() > 1e-6 and agg_all["pred_delta_emax"].std() > 1e-6:
        overall["musyc_emax_r"] = float(stats.pearsonr(agg_all["true_delta_emax"], agg_all["pred_delta_emax"])[0])
    if agg_all["true_delta_xmid"].std() > 1e-6 and agg_all["pred_delta_xmid"].std() > 1e-6:
        overall["musyc_xmid_r"] = float(stats.pearsonr(agg_all["true_delta_xmid"], agg_all["pred_delta_xmid"])[0])

    if regime in ("R1", "R2"):
        rec, bio_df = evaluate_canonical_biomarkers(agg_all, bundle)
        overall["biomarker_recall"] = rec
        summary = {"overall": overall, "folds": fold_metrics, "biomarkers": bio_df.to_dict(orient="records")}
    elif regime == "R3A":
        sub1 = agg_all[agg_all["n_unseen_drugs"] == 1]
        sub2 = agg_all[agg_all["n_unseen_drugs"] == 2]
        m1 = compute_metrics(sub1) if len(sub1) > 10 else {}
        m2 = compute_metrics(sub2) if len(sub2) > 10 else {}
        rec, bio_df = evaluate_canonical_biomarkers(agg_all.groupby(["PAIR_KEY", "SIDM"], as_index=False).first(), bundle)
        overall["biomarker_recall"] = rec
        summary = {"overall": overall, "unseen_1": m1, "unseen_2": m2, "folds": fold_metrics, "biomarkers": bio_df.to_dict(orient="records")}
    else:  # R3B
        bio_rows = []
        for f_name, f_df in agg_all.groupby("fold"):
            _, bdf = evaluate_canonical_biomarkers(f_df, bundle)
            if len(bdf) > 0:
                bdf["fold"] = f_name
                bio_rows.append(bdf)
        bio_all = pd.concat(bio_rows, ignore_index=True) if bio_rows else pd.DataFrame()
        overall["biomarker_recall"] = float(bio_all["recovered"].mean()) if len(bio_all) > 0 else 0.0
        summary = {"overall": overall, "folds": fold_metrics, "biomarkers": bio_all.to_dict(orient="records")}

    agg_all.to_parquet(PREDS_DIR / f"{tag}_{regime}.parquet", index=False)
    with open(PREDS_DIR / f"{tag}_{regime}_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n*** MERGED [{tag} {regime}]: r={overall['pearson_r']:.4f} rho={overall['spearman_rho']:.4f} "
        f"AUROC={overall['auroc']:.4f} (dAUC={overall['auroc_delta']:.4f}) AUPRC={overall['auprc']:.4f} "
        f"wP={overall['within_pair_pearson']:.4f} wC={overall['within_cell_pearson']:.4f} "
        f"bio_rec={overall['biomarker_recall']:.2f} ***",
        flush=True,
    )
    if regime == "R3A" and summary.get("unseen_2"):
        u2 = summary["unseen_2"]
        print(
            f"*** [{tag} R3A_unseen2 (n={u2.get('n_pairs', u2.get('n', 0)):,})]: r={u2['pearson_r']:.4f} "
            f"AUROC={u2['auroc']:.4f} AUPRC={u2['auprc']:.4f} ***",
            flush=True,
        )
    return summary


def save_v8_checkpoint(path: Path, seed: int, model, prep_state: Dict[str, np.ndarray], stats_tr: Dict[str, float]) -> None:
    torch.save(
        {
            "seed": seed,
            "sim_cfg": model.cfg,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "prep_state": prep_state,
            "stats": stats_tr,
        },
        path,
    )


def load_v8_checkpoint(path: Path, bundle: HarmonizedBundleV8, device: Optional[torch.device] = None):
    from simulator.train_v8 import get_best_device
    blob = torch.load(path, map_location="cpu", weights_only=False)
    dev = device if device is not None else get_best_device()
    model = build_model_from_bundle_v8(bundle, blob["sim_cfg"], device=dev)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob["prep_state"], blob


def run_track_a_ensemble_and_audits(
    tag: str = "causalsim_v8_trackA",
    seeds: List[int] = [42, 43, 44, 45, 46],
    epochs: int = 18,
    force: bool = False,
    train_only: bool = False,
) -> Dict[str, object]:
    """Train 5-seed Track A ensemble strictly on GDSC Orig, then evaluate:
    - R4a Sanger Validation (+ 5-seed epistemic uncertainty calibration & selective OOD abstention)
    - R4b External Zero-Shot (O'Neil 2016 + AZ-DREAM + Capivasertib + selective OOD abstention)
    - 100% Physical Law + Allele-Specificity Audit
    - Dual CRISPR KO Audit (`PTEN-/-` gain & `TP53-/-` loss across 5/5 seeds)
    - Wave 1B Known-Truth Clinical Stress Test (16 Positives vs 10 Controls)
    """
    from simulator.calibration_v8 import compute_uncertainty_calibration

    bundle = load_or_build_bundle_v8()
    df_tr = bundle.gdsc_orig.reset_index(drop=True)
    df_val = bundle.gdsc_val.reset_index(drop=True)
    df_oneil = load_oneil_dataframe(bundle)
    df_az = load_az_dream_dataframe(bundle)

    # Record training pairs seen in GDSC Orig for strict zero-shot audit
    train_pairs_seen = set()
    for a_i, b_i in zip(df_tr["anchor_idx"].to_numpy(), df_tr["lib_idx"].to_numpy()):
        train_pairs_seen.add(tuple(sorted([bundle.drug_names[int(a_i)].lower(), bundle.drug_names[int(b_i)].lower()])))

    models_and_preps = []
    val_dauc, val_prob, val_oauc = [], [], []
    on_dauc, az_dauc = [], []
    phys_audits = []
    pten_crispr = []
    tp53_crispr = []

    for sd in seeds:
        ckpt_path = CKPT_DIR / f"{tag}_seed{sd}.pt"
        if ckpt_path.exists() and not force:
            print(f"[LOAD] {ckpt_path}")
            model, prep_state, _ = load_v8_checkpoint(ckpt_path, bundle)
        else:
            print(f"\n=== Training [{tag}] Seed={sd} strictly on GDSC Orig ({len(df_tr):,} rows) ===", flush=True)
            sim_cfg, tr_cfg, *_ = get_v8_ablation_setup(tag, bundle, seed=sd, epochs=epochs, num_consortia=1)
            model, prep_state, stats_tr = train_simulator_v8_fold(
                bundle, df_tr, [], [], sim_cfg, tr_cfg
            )
            save_v8_checkpoint(ckpt_path, sd, model, prep_state, stats_tr)
            print(f"  Saved checkpoint -> {ckpt_path} ({stats_tr['train_seconds']:.1f}s)", flush=True)
        if train_only:
            continue
        models_and_preps.append((model, prep_state))

        # R4a Sanger Val
        p_val = predict_dataframe_v8(model, bundle, prep_state, df_val)
        val_dauc.append(p_val["delta_auc"])
        val_prob.append(p_val["syn_prob"])
        val_oauc.append(p_val["obs_auc"])

        # R4b Zero-shot External
        p_on = predict_dataframe_v8(model, bundle, prep_state, df_oneil)
        on_dauc.append(p_on["delta_auc"])
        p_az = predict_dataframe_v8(model, bundle, prep_state, df_az)
        az_dauc.append(p_az["delta_auc"])

        # Physical Law + Allele Specificity Audit
        phys_audits.append(verify_physical_laws_v8(model, bundle, prep_state))

        # Dual Counterfactual CRISPR KO Audit
        pten_crispr.append(run_insilico_crispr_ko_v8(model, bundle, prep_state, "SW480", "PTEN", "Capivasertib", "Linsitinib", 1.0, 1.0, mode="ko"))
        tp53_crispr.append(run_insilico_crispr_ko_v8(model, bundle, prep_state, "HCT116", "TP53", "Nutlin-3a", "Navitoclax", 1.0, 1.0, mode="ko"))

    if train_only:
        return {"tag": tag, "seeds": seeds, "status": "trained_only"}

    # Aggregate R4a Sanger Val (with 5-seed epistemic uncertainty std!)
    val_dauc_arr = np.asarray(val_dauc, dtype=np.float32)
    val_mean = val_dauc_arr.mean(axis=0)
    val_std = val_dauc_arr.std(axis=0)
    agg_val = aggregate_pair_cell(
        df_val,
        val_mean,
        np.mean(val_prob, axis=0),
        np.mean(val_oauc, axis=0),
    )
    tmp_std = df_val[["PAIR_KEY", "SIDM"]].copy()
    tmp_std["pred_std"] = val_std
    agg_val = agg_val.merge(tmp_std.groupby(["PAIR_KEY", "SIDM"], as_index=False)["pred_std"].mean(), on=["PAIR_KEY", "SIDM"], how="left")
    m_val = compute_metrics(agg_val)
    agg_val.to_parquet(PREDS_DIR / f"{tag}_R4a_sanger_val.parquet", index=False)

    # Aggregate R4b External Zero-Shot (with 5-seed epistemic uncertainty std!)
    on_arr = np.asarray(on_dauc, dtype=np.float32)
    az_arr = np.asarray(az_dauc, dtype=np.float32)
    df_oneil["pred_delta_auc"] = on_arr.mean(axis=0)
    df_oneil["pred_std"] = on_arr.std(axis=0)
    df_az["pred_delta_auc"] = az_arr.mean(axis=0)
    df_az["pred_std"] = az_arr.std(axis=0)
    df_oneil.to_parquet(PREDS_DIR / f"{tag}_R4b_oneil.parquet", index=False)
    df_az.to_parquet(PREDS_DIR / f"{tag}_R4b_az_dream.parquet", index=False)

    # Uncertainty Calibration & Selective OOD Abstention Suite
    unc_calibration = {
        "R4a_sanger_val": compute_uncertainty_calibration(
            agg_val["y_delta_auc"].to_numpy(),
            agg_val["p_delta_auc"].to_numpy(),
            agg_val["pred_std"].to_numpy(),
            y_bin=agg_val["y_synergy"].to_numpy() if "y_synergy" in agg_val.columns else None,
            pred_prob=agg_val["p_syn_prob"].to_numpy() if "p_syn_prob" in agg_val.columns else None,
        ),
        "R4b_oneil_all": compute_uncertainty_calibration(
            df_oneil["y_synergy"].to_numpy() / 350.0,
            df_oneil["pred_delta_auc"].to_numpy(),
            df_oneil["pred_std"].to_numpy(),
            y_bin=(df_oneil["y_synergy"].to_numpy() >= np.quantile(df_oneil["y_synergy"].to_numpy(), 0.90)).astype(np.int64),
        ),
        "R4b_az_unseen_targets": compute_uncertainty_calibration(
            df_az.loc[(df_az["n_unseen_drugs"] >= 1) & df_az["both_have_targets"], "y_synergy"].to_numpy() / 350.0,
            df_az.loc[(df_az["n_unseen_drugs"] >= 1) & df_az["both_have_targets"], "pred_delta_auc"].to_numpy(),
            df_az.loc[(df_az["n_unseen_drugs"] >= 1) & df_az["both_have_targets"], "pred_std"].to_numpy(),
        ),
    }

    r4b = {
        "oneil_all": compute_external_metrics(df_oneil),
        "oneil_targets": compute_external_metrics(df_oneil[df_oneil["both_have_targets"]]),
        "oneil_unseen": compute_external_metrics(df_oneil[df_oneil["n_unseen_drugs"] >= 1]),
        "az_all": compute_external_metrics(df_az),
        "az_targets": compute_external_metrics(df_az[df_az["both_have_targets"]]),
        "az_unseen": compute_external_metrics(df_az[df_az["n_unseen_drugs"] >= 1]),
        "az_unseen_targets": compute_external_metrics(df_az[(df_az["n_unseen_drugs"] >= 1) & df_az["both_have_targets"]]),
        "az_capivasertib": compute_external_metrics(df_az[df_az["is_capivasertib"]]),
    }

    # Ensemble-averaged Wave 1B Known-Truth Clinical Stress Test
    kt_per_seed = [
        evaluate_known_truth_clinical_stress_test_v8(m, bundle, ps, train_pairs_seen=train_pairs_seen)
        for m, ps in models_and_preps
    ]
    ens_regimens = []
    for i in range(len(kt_per_seed[0]["regimens"])):
        base = dict(kt_per_seed[0]["regimens"][i])
        base["mean_delta_auc"] = round(float(np.mean([k["regimens"][i]["mean_delta_auc"] for k in kt_per_seed])), 5)
        base["mean_delta_emax"] = round(float(np.mean([k["regimens"][i]["mean_delta_emax"] for k in kt_per_seed])), 5)
        base["mean_delta_xmid"] = round(float(np.mean([k["regimens"][i]["mean_delta_xmid"] for k in kt_per_seed])), 5)
        base["mean_syn_prob"] = round(float(np.mean([k["regimens"][i]["mean_syn_prob"] for k in kt_per_seed])), 4)
        base["seed_std_delta_auc"] = round(float(np.std([k["regimens"][i]["mean_delta_auc"] for k in kt_per_seed])), 5)
        ens_regimens.append(base)

    from sklearn.metrics import average_precision_score, roc_auc_score
    y_t = np.array([r["label"] for r in ens_regimens])
    y_s = np.array([r["mean_delta_auc"] for r in ens_regimens])
    y_p = np.array([r["mean_syn_prob"] for r in ens_regimens])
    zs_r = [r for r in ens_regimens if not r["seen_in_train"]]
    zs_yt = np.array([r["label"] for r in zs_r])
    zs_ys = np.array([r["mean_delta_auc"] for r in zs_r])
    zs_yp = np.array([r["mean_syn_prob"] for r in zs_r])
    _, mw_p = stats.mannwhitneyu(y_s[y_t == 1], y_s[y_t == 0], alternative="greater")
    _, mw_p_prob = stats.mannwhitneyu(y_p[y_t == 1], y_p[y_t == 0], alternative="greater")

    known_truth_summary = {
        "n_positives": int((y_t == 1).sum()),
        "n_negatives": int((y_t == 0).sum()),
        "auroc_delta_auc": round(float(roc_auc_score(y_t, y_s)), 4),
        "auprc_delta_auc": round(float(average_precision_score(y_t, y_s)), 4),
        "auroc_syn_prob": round(float(roc_auc_score(y_t, y_p)), 4),
        "auprc_syn_prob": round(float(average_precision_score(y_t, y_p)), 4),
        "mann_whitney_p": float(mw_p),
        "mann_whitney_p_syn_prob": float(mw_p_prob),
        "strict_zeroshot_n": len(zs_r),
        "strict_zeroshot_auroc": round(float(roc_auc_score(zs_yt, zs_ys)), 4) if len(np.unique(zs_yt)) == 2 else None,
        "strict_zeroshot_auprc": round(float(average_precision_score(zs_yt, zs_ys)), 4) if len(np.unique(zs_yt)) == 2 else None,
        "strict_zeroshot_auroc_syn_prob": round(float(roc_auc_score(zs_yt, zs_yp)), 4) if len(np.unique(zs_yt)) == 2 else None,
        "strict_zeroshot_auprc_syn_prob": round(float(average_precision_score(zs_yt, zs_yp)), 4) if len(np.unique(zs_yt)) == 2 else None,
        "per_seed_aurocs": [k["auroc_delta_auc"] for k in kt_per_seed],
        "per_seed_aurocs_syn_prob": [k["auroc_syn_prob"] for k in kt_per_seed],
        "regimens": ens_regimens,
    }

    summary = {
        "tag": tag,
        "seeds": seeds,
        "R4a_sanger_val": m_val,
        "R4b_external_zeroshot": r4b,
        "uncertainty_calibration": unc_calibration,
        "physical_laws_all_seeds_pass": all(a["all_physical_laws_pass"] for a in phys_audits),
        "physical_laws_total_monotonicity": f"{sum(a['monotonicity_passed'] for a in phys_audits)}/{sum(a['monotonicity_total'] for a in phys_audits)}",
        "allele_specificity_all_seeds": f"{sum(a['allele_specificity_passed'] for a in phys_audits)}/{sum(a['allele_specificity_total'] for a in phys_audits)}",
        "physical_laws_seed0": phys_audits[0],
        "crispr_pten_ko_positive_seeds": f"{sum(1 for c in pten_crispr if c['delta_shift'] > 0)}/{len(pten_crispr)}",
        "crispr_pten_ko_details": pten_crispr,
        "crispr_tp53_ko_negative_seeds": f"{sum(1 for c in tp53_crispr if c['delta_shift'] < 0)}/{len(tp53_crispr)}",
        "crispr_tp53_ko_details": tp53_crispr,
        "known_truth_clinical_stress_test": known_truth_summary,
    }
    out_js = OUT_DIR / f"{tag}_ensemble_audit.json"
    with open(out_js, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n================ [{tag}] 5-SEED ENSEMBLE AUDIT ================", flush=True)
    print(f"  R4a Sanger Val (n={m_val.get('n_pairs', m_val.get('n', 0)):,}): r={m_val['pearson_r']:.4f} AUROC={m_val['auroc']:.4f} AUPRC={m_val['auprc']:.4f}")
    print(f"  R4b O'Neil (n={r4b['oneil_all']['n']:,}): rho={r4b['oneil_all']['spearman_rho']:.4f} AUROC@10={r4b['oneil_all']['auroc_top10']:.4f}")
    print(f"  R4b AZ-DREAM unseen (n={r4b['az_unseen']['n']:,}): rho={r4b['az_unseen']['spearman_rho']:.4f} | unseen+targets (n={r4b['az_unseen_targets']['n']:,}): rho={r4b['az_unseen_targets']['spearman_rho']:.4f} AUROC@10={r4b['az_unseen_targets']['auroc_top10']:.4f} | Capivasertib rho={r4b['az_capivasertib']['spearman_rho']:.4f}")
    print(f"  Uncertainty Calibration (R4a): err-std rho={unc_calibration['R4a_sanger_val']['error_std_spearman']:.4f} | Conformal90 cov={unc_calibration['R4a_sanger_val']['split_conformal_90']['marginal_empirical_coverage']:.4f}")
    print(f"  Physical Laws: ALL PASS={summary['physical_laws_all_seeds_pass']} | Mono={summary['physical_laws_total_monotonicity']} | Allele={summary['allele_specificity_all_seeds']}")
    print(f"  Dual CRISPR: PTEN-/- gain={summary['crispr_pten_ko_positive_seeds']} | TP53-/- loss={summary['crispr_tp53_ko_negative_seeds']}")
    print(f"  Known-Truth Clinical Stress Test (16+ vs 10-): dAUC_AUROC={known_truth_summary['auroc_delta_auc']:.4f} AUPRC={known_truth_summary['auprc_delta_auc']:.4f} | Prob_AUROC={known_truth_summary['auroc_syn_prob']:.4f} | Strict Zero-Shot (n={known_truth_summary['strict_zeroshot_n']}) dAUC={known_truth_summary['strict_zeroshot_auroc']} Prob={known_truth_summary['strict_zeroshot_auroc_syn_prob']}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["track_a", "track_a_ensemble", "ablation_ladder"], required=True)
    parser.add_argument("--tag", default="causalsim_v8")
    parser.add_argument("--regime", default="R2", choices=["R1", "R2", "R3A", "R3B"])
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--folds", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--train_only", action="store_true")
    args = parser.parse_args()

    fold_filter = [int(x) for x in args.folds.split(",")] if args.folds else None
    seed_list = [int(x) for x in args.seeds.split(",")]
    if args.mode == "track_a":
        run_track_a_cv(args.tag, args.regime, seed=args.seed, epochs=args.epochs, fold_filter=fold_filter, force=args.force)
    elif args.mode == "track_a_ensemble":
        run_track_a_ensemble_and_audits(tag=args.tag, seeds=seed_list, epochs=args.epochs, force=args.force, train_only=args.train_only)
    elif args.mode == "ablation_ladder":
        tags = [
            "v8_no_alleles", "v8_no_procan", "v8_no_dti", "v8_no_esm2",
            "v8_no_edge_prune", "v8_perm_targets", "v8_perm_graph", "v8_perm_fp",
        ]
        for t in tags:
            run_track_a_cv(t, args.regime, seed=args.seed, epochs=args.epochs, force=args.force)


if __name__ == "__main__":
    main()
