"""Zero-Shot External Cross-Consortium (Regime 4b) Evaluator for Non-Graph Baselines.

Trains Ridge, LightGBM, or XGBoost strictly on GDSC_Comb_Original_fitted.csv and evaluates
zero-shot ranking transfer on Merck/O'Neil 2016 and AstraZeneca-Sanger DREAM (incl. Capivasertib).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from simulator.baselines import (
    BaselineFeatureExtractor,
    run_lightgbm_baseline,
    run_ridge_baseline,
    run_xgboost_baseline,
)
from simulator.data import load_or_build_bundle
from simulator.eval_external import (
    compute_external_metrics,
    load_az_dream_dataframe,
    load_oneil_dataframe,
)

OUT_DIR = Path("./results/phaseC")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ridge", "lightgbm", "xgboost"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bundle = load_or_build_bundle()
    df_tr = bundle.gdsc_orig
    tr_models = df_tr["model_idx"].to_numpy()
    tr_drugs = np.unique(np.concatenate([df_tr["anchor_idx"].to_numpy(), df_tr["lib_idx"].to_numpy()]))
    fe = BaselineFeatureExtractor(seed=args.seed).fit(bundle, tr_models, tr_drugs, use_rppa=True)

    X_tr = fe.build_pair_matrix(
        df_tr["model_idx"].to_numpy(),
        df_tr["anchor_idx"].to_numpy(),
        df_tr["ANCHOR_CONC"].to_numpy(),
        df_tr["lib_idx"].to_numpy(),
        df_tr["LIBRARY_CONC"].to_numpy(),
        bundle,
    )
    y_tr = df_tr["SYNERGY_DELTA_AUC"].to_numpy(dtype=np.float32)
    yb_tr = df_tr["Synergy"].to_numpy(dtype=np.int64)

    df_oneil = load_oneil_dataframe(bundle)
    df_az = load_az_dream_dataframe(bundle)

    # Concatenate both external sets so we fit the baseline model ONCE
    X_o = fe.build_pair_matrix(
        df_oneil["model_idx"].to_numpy(), df_oneil["anchor_idx"].to_numpy(),
        df_oneil["ANCHOR_CONC"].to_numpy(), df_oneil["lib_idx"].to_numpy(),
        df_oneil["LIBRARY_CONC"].to_numpy(), bundle,
    )
    X_a = fe.build_pair_matrix(
        df_az["model_idx"].to_numpy(), df_az["anchor_idx"].to_numpy(),
        df_az["ANCHOR_CONC"].to_numpy(), df_az["lib_idx"].to_numpy(),
        df_az["LIBRARY_CONC"].to_numpy(), bundle,
    )
    X_all = np.vstack([X_o, X_a])

    if args.model == "ridge":
        p_all, _ = run_ridge_baseline(X_tr, y_tr, X_all)
    elif args.model == "lightgbm":
        p_all, _ = run_lightgbm_baseline(X_tr, y_tr, yb_tr, X_all, seed=args.seed)
    else:
        p_all, _ = run_xgboost_baseline(X_tr, y_tr, yb_tr, X_all, seed=args.seed)

    df_oneil["pred_delta_auc"] = p_all[: len(df_oneil)]
    df_az["pred_delta_auc"] = p_all[len(df_oneil) :]

    results = {}
    for name, df_ext in [("oneil_2016", df_oneil), ("az_dream", df_az)]:
        res_sub = {
            "all_rows": compute_external_metrics(df_ext),
            "both_targeted": compute_external_metrics(df_ext[df_ext["both_have_targets"]]),
            "strictly_unseen_drug_pairs": compute_external_metrics(
                df_ext[df_ext["both_have_targets"] & (df_ext["n_unseen_drugs"] >= 1)]
            ),
        }
        if name == "az_dream":
            capi = df_ext[df_ext["is_capivasertib"] & df_ext["both_have_targets"]]
            res_sub["capivasertib_zero_shot"] = compute_external_metrics(capi)
        results[name] = res_sub
        m_t = res_sub["both_targeted"]
        m_u = res_sub["strictly_unseen_drug_pairs"]
        print(
            f"  ==> [{args.model} R4b {name}] targeted (n={m_t['n']:,}): rho={m_t['spearman_rho']:.4f} "
            f"r={m_t['pearson_r']:.4f} AUROC20={m_t['auroc_20']:.4f} | "
            f"unseen_drug (n={m_u['n']:,}): rho={m_u['spearman_rho']:.4f} AUROC20={m_u['auroc_20']:.4f}"
        )

    out_path = OUT_DIR / f"{args.model}_R4b_external_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
