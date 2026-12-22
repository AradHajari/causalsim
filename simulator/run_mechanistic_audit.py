"""Formal Physical Law Verification, Mechanistic Signaling Trace & In-Silico CRISPR Audit.

Runs across the 5-seed CausalSignalingSimulator v6 production ensemble:
1. 100% Mathematical Physical-Law Verification across 5 cells x 5 drug pairs x 5 seeds:
   - Zero-concentration / vehicle boundary (delta_AUC == delta_Emax == delta_Xmid == 0.0)
   - Nonsense zero-target drug "Zqxplorbium" (delta_AUC == 0.0, monotherapy viability == 1.0)
   - Exact permutation symmetry (|pred(A, B) - pred(B, A)| < 1e-5)
   - Strict monotherapy Hill dose monotonicity (100% across 10 log-spaced doses 0 -> 10 uM)
2. Mechanistic Causal Pathway Traces:
   - PTEN_LOSS CRC: MK-2206 + Linsitinib, Capivasertib + Linsitinib, Capivasertib + Xentuzumab
   - ERBB2_AMP Breast: Lapatinib + JQ1, Tucatinib + ZEN-3694
3. Counterfactual In-Silico CRISPR Knockout Experiments (5-seed ensemble):
   - SW480 (PTEN-WT MSS CRC) -> PTEN-/- KO: MK-2206 + Linsitinib & Capivasertib + Linsitinib
   - HT-29 (PTEN-WT MSS CRC) -> PTEN-/- KO: MK-2206 + Linsitinib & Capivasertib + Linsitinib
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from simulator.data import load_or_build_bundle
from simulator.eval_external import load_production_ensemble
from simulator.interpret import (
    extract_causal_trace,
    run_insilico_crispr_experiment,
    verify_physical_laws,
)

OUT_DIR = Path("./results/phaseC")


def run_mechanistic_audit(tag: str = "causalsim_v7", seeds: List[int] = [42, 43, 44, 45, 46]) -> Dict[str, object]:
    bundle = load_or_build_bundle()
    models, X_list, C_list, R_list, P_list = load_production_ensemble(bundle, seeds=seeds, tag=tag)

    # 1. Exhaustive Physical Law Verification across all 5 ensemble seeds
    seed_audits = []
    for sd, m, X_s, C_p, R_p in zip(seeds, models, X_list, C_list, R_list):
        a = verify_physical_laws(m, bundle, X_s, C_cell_pca=C_p, R_rppa_pca=R_p)
        a["seed"] = sd
        seed_audits.append(a)

    phys_summary = {
        "n_seeds": len(seeds),
        "all_seeds_pass": bool(all(a["all_physical_laws_pass"] for a in seed_audits)),
        "max_zero_conc_delta_auc": float(max(a["zero_conc_max_delta_auc"] for a in seed_audits)),
        "max_zero_conc_delta_emax": float(max(a["zero_conc_max_delta_emax"] for a in seed_audits)),
        "max_zqxplorbium_delta_auc": float(max(a["zqxplorbium_max_delta_auc"] for a in seed_audits)),
        "max_zqxplorbium_viab_err": float(max(a["zqxplorbium_viab_err"] for a in seed_audits)),
        "max_permutation_err": float(max(a["permutation_max_err"] for a in seed_audits)),
        "monotonicity_passed_total": int(sum(a["monotonicity_passed"] for a in seed_audits)),
        "monotonicity_checks_total": int(sum(a["monotonicity_total"] for a in seed_audits)),
        "per_seed": seed_audits,
    }
    print(
        f"[PHYSICAL LAWS 5-SEED AUDIT] all_pass={phys_summary['all_seeds_pass']} | "
        f"zero_conc={phys_summary['max_zero_conc_delta_auc']:.2e} | "
        f"Zqxplorbium={phys_summary['max_zqxplorbium_delta_auc']:.2e} | "
        f"sym={phys_summary['max_permutation_err']:.2e} | "
        f"mono={phys_summary['monotonicity_passed_total']}/{phys_summary['monotonicity_checks_total']}"
    )

    # 2. Counterfactual In-Silico PTEN-/- CRISPR Knockout Experiments in PTEN-WT MSS CRC lines (SW480 & HT-29)
    crispr_experiments = {}
    for cell, da, db in [
        ("SW480", "MK-2206", "Linsitinib"),
        ("SW480", "Capivasertib", "Linsitinib"),
        ("SW480", "Capivasertib", "Xentuzumab"),
        ("HT29", "MK-2206", "Linsitinib"),
        ("HT29", "Capivasertib", "Linsitinib"),
    ]:
        key = f"{cell}_PTEN_KO__{da}_plus_{db}"
        res = run_insilico_crispr_experiment(
            models, bundle, X_list, cell, ["PTEN"], da, db,
            conc_a=1.0, conc_b=1.0, C_pca_list=C_list, pca_state_list=P_list, R_pca_list=R_list,
        )
        crispr_experiments[key] = res
        print(
            f"[CRISPR KO] {key:44s}: WT={res['wt_delta_auc_mean']:+.4f} -> KO={res['ko_delta_auc_mean']:+.4f} "
            f"(delta={res['delta_ko_minus_wt']:+.4f}, {res['rel_increase_pct']:+.1f}%, {res['n_seeds_increased']}/{res['n_seeds']} seeds)"
        )

    # 3. Canonical Mechanistic Pathway Traces (seed 42 & ensemble-averaged key nodes)
    trace_queries = [
        ("SKBR3", "Lapatinib", "JQ1"),
        ("SKBR3", "Tucatinib", "ZEN-3694"),
        ("SKBR3", "Sapitinib", "Entinostat"),
        ("SW480", "Capivasertib", "Linsitinib"),
    ]
    # Also find naturally PTEN_LOSS CRC line in GDSC/DepMap
    pten_idx = bundle.graph.node_to_idx["PTEN"]
    bowel_mask = (bundle.cell_meta["OncotreeLineage"].astype(str) == "Bowel").to_numpy()
    pten_loss_mask = bowel_mask & ((bundle.cell_node_raw[:, pten_idx, 3] > 0.5) | (bundle.cell_node_raw[:, pten_idx, 1] < 0.65))
    pten_crc_lines = bundle.cell_meta.loc[pten_loss_mask, "CellLineName"].astype(str).tolist()
    if pten_crc_lines:
        trace_queries.append((pten_crc_lines[0], "MK-2206", "Linsitinib"))
        trace_queries.append((pten_crc_lines[0], "Capivasertib", "Linsitinib"))

    traces = {}
    for cell, da, db in trace_queries:
        t_list = [
            extract_causal_trace(m, bundle, X_s, cell, da, db, 1.0, 1.0, C_cell_pca=C_p, R_rppa_pca=R_p)
            for m, X_s, C_p, R_p in zip(models, X_list, C_list, R_list)
        ]
        key = f"{cell}__{da}_plus_{db}"
        traces[key] = {
            "cell_line": t_list[0]["cell_line"],
            "lineage": t_list[0]["lineage"],
            "drug_a": da,
            "drug_b": db,
            "pred_delta_auc_mean": float(np.mean([t["pred_delta_auc"] for t in t_list])),
            "pred_delta_auc_std": float(np.std([t["pred_delta_auc"] for t in t_list])),
            "pred_syn_prob_mean": float(np.mean([t["pred_syn_prob"] for t in t_list])),
            "top_rebound_under_a": t_list[0]["top_rebound_under_a"][:8],
            "top_feedback_blocked": t_list[0]["top_feedback_blocked"][:8],
            "pathway_nodes_seed42": t_list[0]["pathway_nodes"],
        }

    out = {
        "tag": tag,
        "physical_laws": phys_summary,
        "insilico_crispr_ko": crispr_experiments,
        "canonical_traces": traces,
    }
    out_path = OUT_DIR / "physical_laws_and_crispr_audit.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved formal physical-law & CRISPR audit -> {out_path}")
    return out


if __name__ == "__main__":
    run_mechanistic_audit()
