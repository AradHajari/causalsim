"""Subprocess-Safe CLI Runner for Non-Graph Baselines across Regimes 1, 2, 3A, 3B, and 4a.

Runs a single baseline family per process (ridge, lightgbm, xgboost, mlp) to guarantee zero
OpenMP library conflicts on macOS ARM64, saving fold-level and full-regime OOF predictions
to results/phaseC/preds/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from simulator.baselines import (
    BaselineFeatureExtractor,
    run_deepsynergy_mlp_baseline,
    run_lightgbm_baseline,
    run_ridge_baseline,
    run_xgboost_baseline,
)
from simulator.data import load_or_build_bundle, make_regime_splits
from simulator.evaluate import aggregate_pair_cell, compute_metrics, evaluate_canonical_biomarkers

PREDS_DIR = Path("./results/phaseC/preds")
PREDS_DIR.mkdir(parents=True, exist_ok=True)


def _fit_predict_one(model_name: str, X_tr: np.ndarray, y_tr: np.ndarray, y_bin_tr: np.ndarray, X_te: np.ndarray, seed: int = 42):
    if model_name == "ridge":
        return run_ridge_baseline(X_tr, y_tr, X_te)
    if model_name == "lightgbm":
        return run_lightgbm_baseline(X_tr, y_tr, y_bin_tr, X_te, seed=seed)
    if model_name == "xgboost":
        return run_xgboost_baseline(X_tr, y_tr, y_bin_tr, X_te, seed=seed)
    if model_name == "mlp":
        return run_deepsynergy_mlp_baseline(X_tr, y_tr, y_bin_tr, X_te, seed=seed)
    raise ValueError(f"Unknown baseline: {model_name}")


def run_regime(model_name: str, regime: str, seed: int = 42, force: bool = False) -> None:
    out_parquet = PREDS_DIR / f"{model_name}_{regime}.parquet"
    out_json = PREDS_DIR / f"{model_name}_{regime}_metrics.json"
    if out_parquet.exists() and out_json.exists() and not force:
        print(f"[SKIP] {model_name} {regime} already computed: {out_json}")
        return

    t0 = time.time()
    bundle = load_or_build_bundle()
    df = bundle.gdsc_orig

    if regime == "R4a":
        # Train on full GDSC Original -> predict strictly held-out Sanger Validation Screen
        df_val = bundle.gdsc_val.reset_index(drop=True)
        fe = BaselineFeatureExtractor(seed=seed)
        tr_m = df["model_idx"].to_numpy()
        tr_d = np.concatenate([df["anchor_idx"].to_numpy(), df["lib_idx"].to_numpy()])
        fe.fit(bundle, tr_m, tr_d, use_rppa=True)

        X_tr = fe.build_pair_matrix(
            df["model_idx"].to_numpy(), df["anchor_idx"].to_numpy(), df["ANCHOR_CONC"].to_numpy(),
            df["lib_idx"].to_numpy(), df["LIBRARY_CONC"].to_numpy(), bundle,
        )
        X_te = fe.build_pair_matrix(
            df_val["model_idx"].to_numpy(), df_val["anchor_idx"].to_numpy(), df_val["ANCHOR_CONC"].to_numpy(),
            df_val["lib_idx"].to_numpy(), df_val["LIBRARY_CONC"].to_numpy(), bundle,
        )
        y_tr = df["SYNERGY_DELTA_AUC"].to_numpy(dtype=np.float32)
        yb_tr = df["Synergy"].to_numpy(dtype=np.int32)
        p_d, p_p = _fit_predict_one(model_name, X_tr, y_tr, yb_tr, X_te, seed=seed)
        agg = aggregate_pair_cell(df_val, p_d, p_p)
        agg["fold"] = "R4a_val"
        metrics = compute_metrics(agg)
        rec, bio_df = evaluate_canonical_biomarkers(agg, bundle)
        metrics["biomarker_recall"] = rec
        metrics["seconds"] = time.time() - t0
        agg.to_parquet(out_parquet, index=False)
        with open(out_json, "w") as f:
            json.dump({"overall": metrics, "biomarkers": bio_df.to_dict(orient="records")}, f, indent=2)
        print(f"[{model_name} {regime}] r={metrics['pearson_r']:.4f} rho={metrics['spearman_rho']:.4f} AUROC={metrics['auroc']:.4f} AUPRC={metrics['auprc']:.4f} ({metrics['seconds']:.1f}s)")
        return

    splits = make_regime_splits(bundle, seed=seed)
    folds = splits[regime]
    agg_parts: List[pd.DataFrame] = []
    fold_metrics: Dict[str, Dict] = {}

    for fold in folds:
        ft0 = time.time()
        fname = fold["name"]
        tr_idx = fold["train_idx"]
        te_idx = fold["test_idx"]
        df_tr = df.iloc[tr_idx]
        df_te = df.iloc[te_idx].reset_index(drop=True)

        fe = BaselineFeatureExtractor(seed=seed)
        tr_m = df_tr["model_idx"].to_numpy()
        tr_d = np.concatenate([df_tr["anchor_idx"].to_numpy(), df_tr["lib_idx"].to_numpy()])
        fe.fit(bundle, tr_m, tr_d, use_rppa=True)

        X_tr = fe.build_pair_matrix(
            df_tr["model_idx"].to_numpy(), df_tr["anchor_idx"].to_numpy(), df_tr["ANCHOR_CONC"].to_numpy(),
            df_tr["lib_idx"].to_numpy(), df_tr["LIBRARY_CONC"].to_numpy(), bundle,
        )
        X_te = fe.build_pair_matrix(
            df_te["model_idx"].to_numpy(), df_te["anchor_idx"].to_numpy(), df_te["ANCHOR_CONC"].to_numpy(),
            df_te["lib_idx"].to_numpy(), df_te["LIBRARY_CONC"].to_numpy(), bundle,
        )
        y_tr = df_tr["SYNERGY_DELTA_AUC"].to_numpy(dtype=np.float32)
        yb_tr = df_tr["Synergy"].to_numpy(dtype=np.int32)

        p_d, p_p = _fit_predict_one(model_name, X_tr, y_tr, yb_tr, X_te, seed=seed)

        agg_f = aggregate_pair_cell(df_te, p_d, p_p)
        agg_f["fold"] = fname
        if regime == "R3A":
            ho_set = set(fold["held_out_drugs"])
            a_out = df_te["anchor_idx"].isin(ho_set).to_numpy()
            l_out = df_te["lib_idx"].isin(ho_set).to_numpy()
            unseen_map = df_te.assign(n_unseen=(a_out.astype(int) + l_out.astype(int))).groupby(["PAIR_KEY", "SIDM"])["n_unseen"].first()
            agg_f["n_unseen_drugs"] = agg_f.set_index(["PAIR_KEY", "SIDM"]).index.map(unseen_map).to_numpy()
        fm = compute_metrics(agg_f)
        fold_metrics[fname] = fm
        agg_parts.append(agg_f)
        print(
            f"  [{model_name} {fname}] r={fm['pearson_r']:.4f} rho={fm['spearman_rho']:.4f} "
            f"AUROC={fm['auroc']:.4f} AUPRC={fm['auprc']:.4f} wP={fm['within_pair_pearson']:.4f} wC={fm['within_cell_pearson']:.4f} ({time.time()-ft0:.1f}s)"
        )

    agg_all = pd.concat(agg_parts, ignore_index=True)
    # For R3A/R3B a pair can appear in two folds if both drugs are in different folds; keep fold-resolved AND deduplicated overall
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
        # Biomarkers per held-out drug fold
        bio_rows = []
        for f_name, f_df in agg_all.groupby("fold"):
            _, bdf = evaluate_canonical_biomarkers(f_df, bundle)
            if len(bdf) > 0:
                bdf["fold"] = f_name
                bio_rows.append(bdf)
        bio_all = pd.concat(bio_rows, ignore_index=True) if bio_rows else pd.DataFrame()
        overall["biomarker_recall"] = float(bio_all["recovered"].mean()) if len(bio_all) > 0 else 0.0
        summary = {"overall": overall, "folds": fold_metrics, "biomarkers": bio_all.to_dict(orient="records")}

    summary["seconds"] = time.time() - t0
    agg_all.to_parquet(out_parquet, index=False)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"==> SAVED [{model_name} {regime}]: r={overall['pearson_r']:.4f} rho={overall['spearman_rho']:.4f} AUROC={overall['auroc']:.4f} AUPRC={overall['auprc']:.4f} ({summary['seconds']:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ridge", "lightgbm", "xgboost", "mlp"])
    ap.add_argument("--regime", required=True, choices=["R1", "R2", "R3A", "R3B", "R4a"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_regime(args.model, args.regime, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
