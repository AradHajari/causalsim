"""Rigorous Paired Cluster-Bootstrap Statistical Comparison Suite for Phase C.

Computes:
1. Paired cluster-bootstrap (n_boot=2000, seed=42) 95% CIs and exact two-sided p-values comparing
   CausalSim v6 against all non-graph baselines (Ridge, LightGBM, XGBoost, DeepSynergy MLP)
   across Regimes R1, R2, R3A, R3B, and R4a.
2. Paired cluster-bootstrap deltas for the 7-row Causal Ablation Ladder on R3A & R2.
3. Saves structured JSON & Markdown leaderboard tables to results/phaseC/bootstrap_leaderboard.json.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PREDS_DIR = Path("./results/phaseC/preds")
OUT_DIR = Path("./results/phaseC")


def _fast_metrics(y: np.ndarray, yb: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    n = len(y)
    if n < 10:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "auroc": 0.5, "auprc": 0.0, "rmse": 1.0}
    dy = y - y.mean()
    dp = p - p.mean()
    vy = float(np.dot(dy, dy))
    vp = float(np.dot(dp, dp))
    if vy < 1e-12 or vp < 1e-12:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "auroc": 0.5, "auprc": 0.0, "rmse": 1.0}
    r = float(np.dot(dy, dp) / np.sqrt(vy * vp))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))

    # Fast exact single-argsort AUROC, AUPRC, and Spearman rank correlation
    ord_p = np.argsort(-p, kind="mergesort")
    yb_s = yb[ord_p]
    n_pos = int(yb_s.sum())
    n_neg = n - n_pos
    if n_pos > 0 and n_neg > 0:
        tp = np.cumsum(yb_s)
        fp = np.arange(1, n + 1, dtype=np.float64) - tp
        # Exact trapezoid AUROC (equivalent to Mann-Whitney U)
        auroc = float(1.0 - np.sum(fp[yb_s == 1]) / (float(n_pos) * float(n_neg)))
        # Exact average precision
        prec_at_pos = tp[yb_s == 1] / (np.where(yb_s == 1)[0].astype(np.float64) + 1.0)
        auprc = float(prec_at_pos.mean())
    else:
        auroc = 0.5
        auprc = 0.0

    # Fast rank correlation (Spearman) using argsort ranks
    rk_p = np.empty(n, dtype=np.float64)
    rk_p[ord_p] = np.arange(n, 0, -1, dtype=np.float64)
    ord_y = np.argsort(y, kind="mergesort")
    rk_y = np.empty(n, dtype=np.float64)
    rk_y[ord_y] = np.arange(1, n + 1, dtype=np.float64)
    rk_y -= rk_y.mean()
    rk_p -= rk_p.mean()
    rho = float(np.dot(rk_y, rk_p) / np.sqrt(np.dot(rk_y, rk_y) * np.dot(rk_p, rk_p)))
    return {"pearson_r": r, "spearman_rho": rho, "auroc": auroc, "auprc": auprc, "rmse": rmse}


def paired_cluster_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    cluster_col: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Paired cluster bootstrap comparing model A (df_a) vs model B (df_b) on identical aligned rows."""
    key_cols = ["PAIR_KEY", "SIDM"] + (["fold"] if "fold" in df_a.columns and "fold" in df_b.columns else [])
    y_col = "y_synergy_any" if "y_synergy_any" in df_a.columns else "y_synergy"
    m = df_a[key_cols + ["y_delta_auc", y_col, "p_delta_auc"]].merge(
        df_b[key_cols + ["p_delta_auc"]],
        on=key_cols,
        suffixes=("_a", "_b"),
    )
    if len(m) == 0:
        return {}

    y = m["y_delta_auc"].to_numpy(dtype=np.float64)
    yb = m[y_col].to_numpy(dtype=np.int64)
    pa = m["p_delta_auc_a"].to_numpy(dtype=np.float64)
    pb = m["p_delta_auc_b"].to_numpy(dtype=np.float64)

    base_a = _fast_metrics(y, yb, pa)
    base_b = _fast_metrics(y, yb, pb)

    # Pre-group row indices by cluster for fast resampling
    clusters = m[cluster_col].to_numpy()
    uniq_c, inv_c = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    order_c = np.argsort(inv_c, kind="mergesort")
    counts_c = np.bincount(inv_c, minlength=n_c)
    starts_c = np.cumsum(np.concatenate([[0], counts_c[:-1]]))
    c_indices = [order_c[starts_c[i] : starts_c[i] + counts_c[i]] for i in range(n_c)]

    rng = np.random.default_rng(seed)
    metrics_keys = ["pearson_r", "spearman_rho", "auroc", "auprc", "rmse"]
    deltas = {k: np.zeros(n_boot, dtype=np.float64) for k in metrics_keys}

    for b in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_indices[c] for c in draw])
        ma = _fast_metrics(y[idx], yb[idx], pa[idx])
        mb = _fast_metrics(y[idx], yb[idx], pb[idx])
        for k in metrics_keys:
            deltas[k][b] = ma[k] - mb[k]

    out: Dict[str, Dict[str, float]] = {}
    for k in metrics_keys:
        d = deltas[k]
        obs_diff = base_a[k] - base_b[k]
        p_pos = float(np.mean(d <= 0.0))
        p_neg = float(np.mean(d >= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        p_two = max(p_two, 1.0 / (n_boot + 1))
        out[k] = {
            "model_a": base_a[k],
            "model_b": base_b[k],
            "diff": float(obs_diff),
            "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)),
            "p_value": float(p_two),
            "n_rows": int(len(m)),
            "n_clusters": int(n_c),
        }
    return out


def _run_job(job: Tuple[str, str, str, str, str, str, int, bool]) -> Tuple[str, str, str, Dict[str, Dict[str, float]]]:
    section, reg, other, main_pq_s, other_pq_s, cluster_col, n_boot, unseen2_only = job
    df_a = pd.read_parquet(main_pq_s)
    df_b = pd.read_parquet(other_pq_s)
    if unseen2_only:
        if "n_unseen_drugs" in df_a.columns:
            df_a = df_a[df_a["n_unseen_drugs"] == 2]
        if "n_unseen_drugs" in df_b.columns:
            df_b = df_b[df_b["n_unseen_drugs"] == 2]
    cmp = paired_cluster_bootstrap(df_a, df_b, cluster_col=cluster_col, n_boot=n_boot, seed=42)
    return section, reg, other, cmp


def run_all_bootstrap_comparisons(
    main_tag: str = "causalsim_v7",
    baselines: List[str] = ["ridge", "lightgbm", "xgboost", "mlp"],
    regimes: List[str] = ["R1", "R2", "R3A", "R3B", "R4a"],
    n_boot: int = 2000,
) -> Dict[str, object]:
    cluster_map = {
        "R1": "SIDM",
        "R2": "PAIR_KEY",
        "R3A": "PAIR_KEY",
        "R3B": "PAIR_KEY",
        "R4a": "PAIR_KEY",
    }
    jobs: List[Tuple[str, str, str, str, str, str, int, bool]] = []
    for reg in regimes:
        main_pq = PREDS_DIR / f"{main_tag}_{reg}.parquet"
        if not main_pq.exists():
            continue
        for base in baselines:
            b_pq = PREDS_DIR / f"{base}_{reg}.parquet"
            if b_pq.exists():
                jobs.append(("regimes", reg, base, str(main_pq), str(b_pq), cluster_map[reg], n_boot, False))
                if reg == "R3A":
                    jobs.append(("regimes", "R3A_unseen2", base, str(main_pq), str(b_pq), "PAIR_KEY", n_boot, True))

    ablation_tags = [
        "ablation_perm_graph",
        "ablation_perm_targets",
        "ablation_no_mutgate",
        "ablation_no_rppa",
        "ablation_no_pic50",
        "ablation_no_prism",
        "ablation_midpoint_ode",
    ]
    for reg in ("R3A", "R2"):
        main_pq = PREDS_DIR / f"{main_tag}_{reg}.parquet"
        if not main_pq.exists():
            continue
        for atag in ablation_tags:
            a_pq = PREDS_DIR / f"{atag}_{reg}.parquet"
            if a_pq.exists():
                jobs.append(("ablations", reg, atag, str(main_pq), str(a_pq), cluster_map[reg], n_boot, False))

    report: Dict[str, object] = {"main_tag": main_tag, "n_boot": n_boot, "regimes": {}, "ablations": {}}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for section, reg, other, cmp in ex.map(_run_job, jobs):
            report[section].setdefault(reg, {})[other] = cmp
            r_c = cmp["pearson_r"]
            au_c = cmp["auroc"]
            ap_c = cmp["auprc"]
            print(
                f"[{section[:3].upper()} {reg:11s}] {main_tag} vs {other:22s}: "
                f"d_r={r_c['diff']:+.4f} (p={r_c['p_value']:.4f}) | "
                f"d_AUROC={au_c['diff']:+.4f} (p={au_c['p_value']:.4f}) | "
                f"d_AUPRC={ap_c['diff']:+.4f} (p={ap_c['p_value']:.4f})"
            )

    out_path = OUT_DIR / "bootstrap_leaderboard.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved paired cluster-bootstrap leaderboard -> {out_path}")
    return report


if __name__ == "__main__":
    run_all_bootstrap_comparisons()
