"""Phase D (`CausalSim v8`) 2,000-Iteration Paired Cluster-Bootstrap Statistical Suite.

Compares `CausalSim v8` (strict Track A predictions in `results/phaseD/preds/`) directly against:
1. Frozen `CausalSim v7` (`results/phaseC/preds/causalsim_v7_*.parquet`)
2. All strong non-graph ML baselines (`XGBoost`, `LightGBM`, `DeepSynergy MLP`, `Ridge`)
3. Full Phase D Upgrade Ablation Ladder & Anti-Shortcut controls (`v8_no_alleles`, `v8_no_procan`,
   `v8_no_dti`, `v8_no_esm2`, `v8_no_edge_prune`, `v8_with_fm`, `v8_perm_targets`, `v8_perm_graph`, `v8_perm_fp`)
across `R1`, `R2`, `R3A`, `R3A_unseen2`, `R3B`, and `R4a` with exact row alignment & cluster resampling.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from simulator.bootstrap_stats import _fast_metrics, paired_cluster_bootstrap

import os
_ROOT = Path(os.environ.get("CELLGEMMA_ROOT", str(Path(__file__).resolve().parents[1])))
PHASEC_PREDS = _ROOT / "results" / "phaseC" / "preds"
PHASED_PREDS = Path(os.environ.get("CELLGEMMA_OUT", str(_ROOT / "results" / "phaseD"))) / "preds"
OUT_DIR = Path(os.environ.get("CELLGEMMA_OUT", str(_ROOT / "results" / "phaseD")))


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


def run_v8_bootstrap_suite(
    main_tag: str = "causalsim_v8",
    regimes: List[str] = ["R1", "R2", "R3A", "R3B"],
    n_boot: int = 2000,
) -> Dict[str, object]:
    cluster_map = {"R1": "SIDM", "R2": "PAIR_KEY", "R3A": "PAIR_KEY", "R3B": "PAIR_KEY", "R4a": "PAIR_KEY"}
    baselines = ["causalsim_v7", "xgboost", "lightgbm", "mlp", "ridge"]
    ablations = [
        "causalsim_v8_0", "causalsim_v8_1",
        "v8_no_alleles", "v8_no_procan", "v8_no_dti", "v8_no_esm2",
        "v8_no_edge_prune", "v8_with_fm", "v8_perm_targets", "v8_perm_graph", "v8_perm_fp",
        "v8_1_no_alleles", "v8_1_no_procan", "v8_1_no_dti", "v8_1_no_esm2",
        "v8_1_no_edge_prune", "v8_1_with_fm", "v8_1_perm_targets", "v8_1_perm_graph", "v8_1_perm_fp",
        "v8_2_no_alleles", "v8_2_no_procan", "v8_2_no_dti", "v8_2_no_esm2",
        "v8_2_no_edge_prune", "v8_2_with_fm", "v8_2_perm_targets", "v8_2_perm_graph", "v8_2_perm_fp",
    ]

    jobs = []
    for reg in regimes:
        main_pq = PHASED_PREDS / f"{main_tag}_{reg}.parquet"
        if not main_pq.exists():
            continue
        for b in baselines:
            other_pq = PHASEC_PREDS / f"{b}_{reg}.parquet"
            if other_pq.exists():
                jobs.append(("vs_baselines", reg, b, str(main_pq), str(other_pq), cluster_map[reg], n_boot, False))
                if reg == "R3A":
                    jobs.append(("vs_baselines", "R3A_unseen2", b, str(main_pq), str(other_pq), "PAIR_KEY", n_boot, True))

        for ab in ablations:
            ab_pq = PHASED_PREDS / f"{ab}_{reg}.parquet"
            if ab_pq.exists():
                jobs.append(("vs_ablations", reg, ab, str(main_pq), str(ab_pq), cluster_map[reg], n_boot, False))
                if reg == "R3A":
                    jobs.append(("vs_ablations", "R3A_unseen2", ab, str(main_pq), str(ab_pq), "PAIR_KEY", n_boot, True))

    results: Dict[str, Dict[str, Dict[str, object]]] = {"vs_baselines": {}, "vs_ablations": {}}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for section, reg, other, cmp in ex.map(_run_job, jobs):
            results[section].setdefault(reg, {})[other] = cmp

    out_path = OUT_DIR / f"bootstrap_leaderboard_{main_tag}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved paired cluster-bootstrap leaderboard -> {out_path}")

    for reg, comp_map in results["vs_baselines"].items():
        print(f"\n=== {reg} ({main_tag} vs v7 & ML Baselines, n_boot={n_boot}) ===")
        for other, m in comp_map.items():
            if not m:
                continue
            r = m["pearson_r"]
            au = m["auroc"]
            ap = m["auprc"]
            print(
                f"  vs {other:14s}: r={r['model_a']:.4f} vs {r['model_b']:.4f} (d={r['diff']:+.4f}, 95%CI=[{r['ci_low']:+.4f},{r['ci_high']:+.4f}], p={r['p_value']:.4f}) | "
                f"AUROC={au['model_a']:.4f} vs {au['model_b']:.4f} (d={au['diff']:+.4f}, p={au['p_value']:.4f}) | "
                f"AUPRC={ap['model_a']:.4f} vs {ap['model_b']:.4f} (d={ap['diff']:+.4f})"
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="causalsim_v8")
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    run_v8_bootstrap_suite(main_tag=args.tag, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
