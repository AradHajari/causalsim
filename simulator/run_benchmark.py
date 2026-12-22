"""Modular Fold-Checkpointed Benchmark & Ablation Runner for CausalSignalingSimulator v4.

Supports:
- Regimes: R1 (5-fold LCO), R2 (5-fold LPO), R3A (5-fold LDO all-64), R3B (8 flagship LODO),
  and R4_ensemble (5-seed full GDSC Original ensemble + split conformal calibration + Sanger Val).
- Built-in Causal Ablation Ladder tags:
  * causalsim_v4           (Full v4 model)
  * ablation_perm_graph    (Degree-preserving permuted null signaling graph)
  * ablation_perm_targets  (Randomly permuted drug-target edges across nodes)
  * ablation_no_mutgate    (Somatic mutation edge/node gating disabled)
  * ablation_no_rppa       (CCLE RPPA phospho-proteomics disabled)
  * ablation_no_pic50      (Binary drug-target incidence instead of quantitative pIC50 Hill kinetics)
  * ablation_no_prism      (PRISM monotherapy anchoring disabled)
  * ablation_midpoint_ode  (Midpoint RK2 Neural ODE dynamics instead of damped equilibrium)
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

from simulator.data import HarmonizedBundle, load_or_build_bundle, make_regime_splits
from simulator.evaluate import aggregate_pair_cell, compute_metrics, evaluate_canonical_biomarkers
from simulator.model import SimulatorConfig
from simulator.train import TrainConfig, predict_dataframe, train_simulator_fold

OUT_DIR = Path("./results/phaseC")
PREDS_DIR = OUT_DIR / "preds"
CKPT_DIR = OUT_DIR / "checkpoints"
PREDS_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def get_ablation_setup(
    tag: str, bundle: HarmonizedBundle, seed: int = 42, epochs: int = 15
) -> Tuple[SimulatorConfig, TrainConfig, Optional[object], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    sim_cfg = SimulatorConfig(dynamics_mode="damped_eq", num_steps=5)
    tr_cfg = TrainConfig(epochs=epochs, seed=seed, verbose=True)
    graph_override = None
    pic_ovr = pri_ovr = sgn_ovr = None

    if tag in ("causalsim_v4", "causalsim_v5", "causalsim_v6", "causalsim_v7"):
        pass
    elif tag == "ablation_perm_graph":
        graph_override = bundle.graph.permute_edges_degree_preserving(seed=seed + 101)
    elif tag == "ablation_perm_targets":
        rng = np.random.default_rng(seed + 202)
        perm = rng.permutation(bundle.graph.num_nodes)
        pic_ovr = bundle.drug_pic50[:, perm].copy()
        pri_ovr = bundle.drug_is_primary[:, perm].copy()
        sgn_ovr = bundle.drug_action_sign[:, perm].copy()
    elif tag == "ablation_no_mutgate":
        sim_cfg.use_mutation_gating = False
    elif tag == "ablation_no_rppa":
        tr_cfg.use_rppa = False
        sim_cfg.use_rppa_head = False
        sim_cfg.use_rppa_in = False
    elif tag == "ablation_no_pic50":
        sim_cfg.use_quantitative_pic50 = False
    elif tag == "ablation_no_prism":
        tr_cfg.use_prism_anchor = False
    elif tag == "ablation_no_fp":
        sim_cfg.use_fp_modulator = False
    elif tag == "ablation_midpoint_ode":
        sim_cfg.dynamics_mode = "midpoint_ode"
        sim_cfg.damping = 0.60
    else:
        raise ValueError(f"Unknown tag: {tag}")

    return sim_cfg, tr_cfg, graph_override, pic_ovr, pri_ovr, sgn_ovr


def run_cv_regime(
    tag: str,
    regime: str,
    seed: int = 42,
    epochs: int = 16,
    fold_filter: Optional[List[int]] = None,
    force: bool = False,
) -> None:
    bundle = load_or_build_bundle()
    splits = make_regime_splits(bundle, seed=seed)
    folds = splits[regime]
    df = bundle.gdsc_orig

    sim_cfg, tr_cfg, graph_ovr, pic_ovr, pri_ovr, sgn_ovr = get_ablation_setup(tag, bundle, seed=seed, epochs=epochs)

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

        print(f"\n=== Training [{tag}] on {fname} (train={len(fold['train_idx']):,}, test={len(fold['test_idx']):,}) ===")
        t0 = time.time()
        model, X_std, C_pca, R_pca, _, stats = train_simulator_fold(
            bundle,
            fold["train_idx"],
            fold["held_out_models"],
            fold["held_out_drugs"],
            sim_cfg,
            tr_cfg,
            graph_override=graph_ovr,
            drug_pic50_override=pic_ovr,
            drug_prim_override=pri_ovr,
            drug_sign_override=sgn_ovr,
        )
        df_te = df.iloc[fold["test_idx"]].reset_index(drop=True)
        preds = predict_dataframe(
            model, bundle, X_std, df_te, C_cell_pca=C_pca, R_rppa_pca=R_pca,
            drug_pic50_override=pic_ovr, drug_prim_override=pri_ovr, drug_sign_override=sgn_ovr,
        )
        agg_f = aggregate_pair_cell(df_te, preds["delta_auc"], preds["syn_prob"], preds["obs_auc"])
        agg_f["fold"] = fname
        if regime == "R3A":
            ho_set = set(fold["held_out_drugs"])
            a_out = df_te["anchor_idx"].isin(ho_set).to_numpy()
            l_out = df_te["lib_idx"].isin(ho_set).to_numpy()
            unseen_map = df_te.assign(n_unseen=(a_out.astype(int) + l_out.astype(int))).groupby(["PAIR_KEY", "SIDM"])["n_unseen"].first()
            agg_f["n_unseen_drugs"] = agg_f.set_index(["PAIR_KEY", "SIDM"]).index.map(unseen_map).to_numpy()

        fm = compute_metrics(agg_f)
        fm["train_seconds"] = stats["train_seconds"]
        fm["total_seconds"] = time.time() - t0
        agg_f.to_parquet(f_pq, index=False)
        with open(f_js, "w") as f:
            json.dump(fm, f, indent=2)
        print(
            f"  ==> [{tag} {fname}] r={fm['pearson_r']:.4f} rho={fm['spearman_rho']:.4f} "
            f"AUROC={fm['auroc']:.4f} AUPRC={fm['auprc']:.4f} wP={fm['within_pair_pearson']:.4f} "
            f"wC={fm['within_cell_pearson']:.4f} ({fm['total_seconds']:.1f}s)"
        )

    # Attempt merge if all folds are present
    all_pq = [PREDS_DIR / f"{tag}_{regime}_fold{int(f['fold'])}.parquet" for f in folds]
    if all(p.exists() for p in all_pq):
        agg_parts = [pd.read_parquet(p) for p in all_pq]
        fold_metrics = {}
        for f_info, p_js in zip(folds, [PREDS_DIR / f"{tag}_{regime}_fold{int(f['fold'])}.json" for f in folds]):
            with open(p_js) as fh:
                fold_metrics[f_info["name"]] = json.load(fh)
        agg_all = pd.concat(agg_parts, ignore_index=True)

        if regime in ("R1", "R2"):
            overall = compute_metrics(agg_all)
            rec, bio_df = evaluate_canonical_biomarkers(agg_all, bundle)
            overall["biomarker_recall"] = rec
            summary = {"overall": overall, "folds": fold_metrics, "biomarkers": bio_df.to_dict(orient="records")}
        elif regime == "R3A":
            overall = compute_metrics(agg_all)
            sub1 = agg_all[agg_all["n_unseen_drugs"] == 1]
            sub2 = agg_all[agg_all["n_unseen_drugs"] == 2]
            m1 = compute_metrics(sub1) if len(sub1) > 10 else {}
            m2 = compute_metrics(sub2) if len(sub2) > 10 else {}
            rec, bio_df = evaluate_canonical_biomarkers(agg_all.groupby(["PAIR_KEY", "SIDM"], as_index=False).first(), bundle)
            overall["biomarker_recall"] = rec
            summary = {"overall": overall, "unseen_1": m1, "unseen_2": m2, "folds": fold_metrics, "biomarkers": bio_df.to_dict(orient="records")}
        else:  # R3B
            overall = compute_metrics(agg_all)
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
            f"AUROC={overall['auroc']:.4f} AUPRC={overall['auprc']:.4f} "
            f"wP={overall['within_pair_pearson']:.4f} wC={overall['within_cell_pearson']:.4f} "
            f"bio_rec={overall['biomarker_recall']:.2f} ***"
        )


def run_r4_ensemble(
    seeds: List[int] = [42, 43, 44, 45, 46],
    epochs: int = 16,
    force: bool = False,
    tag: str = "causalsim_v7",
) -> None:
    """Train 5-seed production ensemble on full GDSC_Comb_Original_fitted.csv & evaluate Sanger Validation."""
    bundle = load_or_build_bundle()
    df = bundle.gdsc_orig
    df_val = bundle.gdsc_val.reset_index(drop=True)
    all_idx = np.arange(len(df))

    sim_cfg = SimulatorConfig(dynamics_mode="damped_eq", num_steps=5)
    val_dauc_list, val_prob_list, val_oauc_list = [], [], []

    for sd in seeds:
        ckpt_path = CKPT_DIR / f"{tag}_seed{sd}.pt"
        if ckpt_path.exists() and not force:
            print(f"[LOAD] {ckpt_path}")
            blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            from simulator.model import CausalSignalingSimulator
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            model = CausalSignalingSimulator(
                blob["sim_cfg"],
                torch.tensor(bundle.graph.adj_act, dtype=torch.float32),
                torch.tensor(bundle.graph.adj_inh, dtype=torch.float32),
                torch.tensor(bundle.node_driver_role, dtype=torch.float32),
                bundle.graph.pro_survival_idx,
                bundle.graph.pro_death_idx,
            ).to(device)
            model.load_state_dict(blob["state_dict"])
            X_std = blob["X_std"]
            C_pca = blob["C_pca"]
            R_pca = blob.get("R_pca", None)
        else:
            print(f"\n=== Training Production Ensemble Member seed={sd} on full GDSC Original ({len(all_idx):,} rows) ===")
            tr_cfg = TrainConfig(epochs=epochs, seed=sd, verbose=True)
            model, X_std, C_pca, R_pca, pca_state, stats = train_simulator_fold(
                bundle, all_idx, [], [], sim_cfg, tr_cfg
            )
            torch.save(
                {
                    "seed": sd,
                    "sim_cfg": model.cfg,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "X_std": X_std,
                    "C_pca": C_pca,
                    "R_pca": R_pca,
                    "pca_state": pca_state,
                    "stats": stats,
                },
                ckpt_path,
            )
            print(f"  Saved checkpoint -> {ckpt_path} ({stats['train_seconds']:.1f}s)")

        preds = predict_dataframe(model, bundle, X_std, df_val, C_cell_pca=C_pca, R_rppa_pca=R_pca)
        val_dauc_list.append(preds["delta_auc"])
        val_prob_list.append(preds["syn_prob"])
        val_oauc_list.append(preds["obs_auc"])

    ens_dauc = np.mean(val_dauc_list, axis=0)
    ens_std = np.std(val_dauc_list, axis=0)
    ens_prob = np.mean(val_prob_list, axis=0)
    ens_oauc = np.mean(val_oauc_list, axis=0)

    agg = aggregate_pair_cell(df_val, ens_dauc, ens_prob, ens_oauc)
    tmp_std = pd.DataFrame({"PAIR_KEY": df_val["PAIR_KEY"], "SIDM": df_val["SIDM"], "ens_std": ens_std})
    std_map = tmp_std.groupby(["PAIR_KEY", "SIDM"])["ens_std"].mean()
    agg["p_delta_auc_std"] = agg.set_index(["PAIR_KEY", "SIDM"]).index.map(std_map).to_numpy()

    # Compute split conformal 90% quantile strictly from R2 OOF residuals if available!
    r2_pq = PREDS_DIR / f"{tag}_R2.parquet"
    conformal_q90 = float(np.quantile(np.abs(agg["y_delta_auc"] - agg["p_delta_auc"]), 0.90))
    conformal_source = "val_empirical"
    if r2_pq.exists():
        r2_df = pd.read_parquet(r2_pq)
        conformal_q90 = float(np.quantile(np.abs(r2_df["y_delta_auc"] - r2_df["p_delta_auc"]), 0.90))
        conformal_source = "R2_OOF_split_conformal"

    cov_90 = float((np.abs(agg["y_delta_auc"] - agg["p_delta_auc"]) <= conformal_q90).mean())
    metrics = compute_metrics(agg)
    rec, bio_df = evaluate_canonical_biomarkers(agg, bundle)
    metrics["biomarker_recall"] = rec
    metrics["conformal_q90"] = conformal_q90
    metrics["conformal_source"] = conformal_source
    metrics["val_conformal_90_coverage"] = cov_90

    agg.to_parquet(PREDS_DIR / f"{tag}_R4a.parquet", index=False)
    with open(PREDS_DIR / f"{tag}_R4a_metrics.json", "w") as f:
        json.dump({"overall": metrics, "biomarkers": bio_df.to_dict(orient="records")}, f, indent=2)

    print(
        f"\n*** 5-SEED ENSEMBLE R4a (Sanger Independent Validation): "
        f"r={metrics['pearson_r']:.4f} rho={metrics['spearman_rho']:.4f} "
        f"AUROC={metrics['auroc']:.4f} AUPRC={metrics['auprc']:.4f} "
        f"90% PI cov={cov_90:.3f} (q90={conformal_q90:.4f}) ***"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="causalsim_v7")
    ap.add_argument("--regime", required=True, choices=["R1", "R2", "R3A", "R3B", "R4_ensemble"])
    ap.add_argument("--folds", default=None, help="Comma-separated fold indices, e.g. 0,1")
    ap.add_argument("--seeds", default="42,43,44,45,46", help="Seeds for R4_ensemble")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.regime == "R4_ensemble":
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        run_r4_ensemble(seeds=seeds, epochs=args.epochs, force=args.force, tag=args.tag)
    else:
        ff = [int(x) for x in args.folds.split(",") if x.strip()] if args.folds else None
        run_cv_regime(args.tag, args.regime, seed=args.seed, epochs=args.epochs, fold_filter=ff, force=args.force)


if __name__ == "__main__":
    main()
