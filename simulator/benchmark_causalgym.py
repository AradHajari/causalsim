"""CausalGym Hardware Throughput Benchmark: Apple Silicon MPS vs. CPU.

Measures true wall-clock virtual oncology simulation throughput (patient-drug evaluations/second)
across batch sizes and real CORAL-aligned TCGA cohorts — including all 3,417 patients at once —
and saves verified telemetry to `results/phaseD/causalgym_throughput_benchmark.json`.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

from simulator.causalgym import CausalGym, CausalGymAction
from simulator.oracle_v8 import PHASED_OUT, get_oracle_v8

OUT_PATH = PHASED_OUT / "causalgym_throughput_benchmark.json"

BENCH_PARTNERS = [
    "Inavolisib", "Alpelisib", "Capivasertib", "Trametinib",
    "Cetuximab", "Osimertinib", "Palbociclib", "Ribociclib",
    "Venetoclax", "Navitoclax", "Olaparib", "Ceralasertib",
    "Adavosertib", "Vorinostat", "RMC-4630", "Linsitinib",
    "Everolimus", "Sapanisertib", "Savolitinib", "Tucatinib",
    "Lapatinib", "Selumetinib", "Cobimetinib", "Binimetinib",
    "Fulvestrant", "Abemaciclib", "JQ1", "Tovorafenib",
    "Erlotinib", "Gefitinib", "Afatinib", "Neratinib",
    "Dabrafenib", "Encorafenib", "Vemurafenib", "Crizotinib",
]


def _make_actions(n_actions: int, anchor: str = "Daraxonrasib") -> List[CausalGymAction]:
    acts = []
    for i in range(n_actions):
        p = BENCH_PARTNERS[i % len(BENCH_PARTNERS)]
        acts.append(CausalGymAction(drug_a=anchor, conc_a_uM=0.35, drug_b=p, conc_b_uM=0.25))
    return acts


def run_benchmark() -> Dict[str, Any]:
    oracle = get_oracle_v8()
    scenarios = [
        ("PAAD_177x1_5seed", "PAAD", 1, True, 2048),
        ("PAAD_177x16_5seed", "PAAD", 16, True, 2048),
        ("PAAD_177x36_5seed", "PAAD", 36, True, 2048),
        ("LUAD_510x16_5seed", "LUAD", 16, True, 2048),
        ("ALL_TCGA_3417x4_5seed", "ALL_TCGA", 4, True, 2048),
        ("ALL_TCGA_3417x8_1seed_RL", "ALL_TCGA", 8, False, 2048),
    ]

    mps_results: List[Dict[str, Any]] = []
    cpu_results: List[Dict[str, Any]] = []

    print("=== CausalGym Throughput Benchmark (Apple Silicon MPS) ===")
    if torch.backends.mps.is_available():
        for name, cohort, n_act, all_seeds, csz in scenarios:
            env = CausalGym(cohort=cohort, device="mps", use_all_seeds=all_seeds, oracle=oracle)
            acts = _make_actions(n_act)
            # Warmup 1 pass
            _ = env.step_batch(acts[:1], compute_jurkat=True, chunk_size=csz, return_per_patient=False)
            # Timed run
            out = env.step_batch(acts, compute_jurkat=True, chunk_size=csz, return_per_patient=False)
            rec = {
                "scenario": name,
                "device": "mps",
                "cohort": cohort,
                "n_patients": env.n_patients,
                "n_actions": n_act,
                "n_seeds": env.n_seeds,
                "chunk_size": csz,
                "total_patient_evals": out["total_patient_evals"],
                "elapsed_ms": out["elapsed_ms"],
                "evals_per_sec": out["evals_per_sec"],
            }
            mps_results.append(rec)
            print(
                f"  [MPS] {name:26s} | {rec['n_patients']:4d} pts x {n_act:2d} acts x {env.n_seeds} seeds "
                f"= {rec['total_patient_evals']:6d} evals | {rec['elapsed_ms']:7.1f} ms | {rec['evals_per_sec']:9,.1f} evals/s"
            )

    # CPU comparison on representative workloads
    print("\n=== CausalGym Throughput Benchmark (CPU Baseline) ===")
    cpu_scenarios = [
        ("PAAD_177x1_5seed", "PAAD", 1, True, 1024),
        ("PAAD_177x16_5seed", "PAAD", 16, True, 1024),
        ("ALL_TCGA_3417x4_5seed", "ALL_TCGA", 4, True, 1024),
    ]
    for name, cohort, n_act, all_seeds, csz in cpu_scenarios:
        env_cpu = CausalGym(cohort=cohort, device="cpu", use_all_seeds=all_seeds, oracle=oracle)
        acts = _make_actions(n_act)
        _ = env_cpu.step_batch(acts[:1], compute_jurkat=True, chunk_size=csz, return_per_patient=False)
        out = env_cpu.step_batch(acts, compute_jurkat=True, chunk_size=csz, return_per_patient=False)
        rec = {
            "scenario": name,
            "device": "cpu",
            "cohort": cohort,
            "n_patients": env_cpu.n_patients,
            "n_actions": n_act,
            "n_seeds": env_cpu.n_seeds,
            "chunk_size": csz,
            "total_patient_evals": out["total_patient_evals"],
            "elapsed_ms": out["elapsed_ms"],
            "evals_per_sec": out["evals_per_sec"],
        }
        cpu_results.append(rec)
        print(
            f"  [CPU] {name:26s} | {rec['n_patients']:4d} pts x {n_act:2d} acts x {env_cpu.n_seeds} seeds "
            f"= {rec['total_patient_evals']:6d} evals | {rec['elapsed_ms']:7.1f} ms | {rec['evals_per_sec']:9,.1f} evals/s"
        )

    # Compute real MPS vs CPU speedups
    cpu_by_name = {r["scenario"]: r for r in cpu_results}
    mps_by_name = {r["scenario"]: r for r in mps_results}
    speedups: Dict[str, float] = {}
    for k, cr in cpu_by_name.items():
        if k in mps_by_name and cr["evals_per_sec"] > 0:
            speedups[k] = round(mps_by_name[k]["evals_per_sec"] / cr["evals_per_sec"], 2)

    peak_mps_5seed = max((r["evals_per_sec"] for r in mps_results if r["n_seeds"] == 5), default=0.0)
    peak_mps_all = max((r["evals_per_sec"] for r in mps_results), default=0.0)
    peak_cpu = max((r["evals_per_sec"] for r in cpu_results), default=0.0)

    payload = {
        "benchmark": "CausalGym_v1_Throughput",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch_version": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
        },
        "summary": {
            "peak_mps_5seed_evals_per_sec": round(peak_mps_5seed, 1),
            "peak_mps_rl_evals_per_sec": round(peak_mps_all, 1),
            "peak_cpu_5seed_evals_per_sec": round(peak_cpu, 1),
            "mps_vs_cpu_speedup": speedups,
            "all_tcga_patients": 3417,
            "n_ensemble_seeds": len(oracle.models),
        },
        "mps_runs": mps_results,
        "cpu_runs": cpu_results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved throughput benchmark -> {OUT_PATH}")
    print("Summary:", json.dumps(payload["summary"], indent=2))
    return payload


if __name__ == "__main__":
    run_benchmark()
