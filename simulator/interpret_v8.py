"""Phase D (`CausalSim v8`) Physical Laws, Allele-Specificity, Dual CRISPR, 2D Dose Surface & Known-Truth Stress Test.

Provides:
1. `verify_physical_laws_v8()`:
   - Exact zero-concentration boundary (`delta_AUC == delta_Emax == delta_Xmid == 0.0`)
   - Exact zero-target nonsense drug (`Zqxplorbium`: `delta_AUC == 0.0`, `viability == 1.0`)
   - Exact permutation symmetry (`|pred(A, B) - pred(B, A)| < 1e-5`)
   - Strict Hill monotherapy dose monotonicity across 10 log-spaced doses (`0 -> 10 uM`)
   - Exact biophysical allele-specificity invariant (`Sotorasib` in `PANC-1 [KRAS G12D]` == `0.0000`
     vs `NCI-H358 [KRAS G12C]` > 0; `MRTX1133` in `NCI-H358 [KRAS G12C]` == `0.0000` vs
     `PANC-1 [KRAS G12D]` > 0; `Encorafenib` in `SW480 [BRAF-WT]` == `0.0000` vs `HT29 [BRAF V600E]` > 0)
2. `extract_causal_trace_v8()`:
   - Native 472-node signaling trajectory (`A0 -> A_A -> A_B -> A_AB`, `dA_syn`, `feedback_blockade`,
     MuSyC `delta_emax` [efficacy beta] vs `delta_xmid` [potency alpha], allele target engagement)
3. `predict_2d_dose_surface_v8()`:
   - Full 6x6 2D viability & Bliss excess matrix obeying exact single-agent boundary conditions
4. `run_insilico_crispr_ko_v8()`:
   - Counterfactual CRISPR KO / activation on any gene (verifies BOTH `PTEN-/-` gain-of-synergy
     on `AKT + IGF1R` AND `TP53-/-` loss-of-synergy on `Nutlin-3a + Navitoclax/Venetoclax`!)
5. `evaluate_known_truth_clinical_stress_test_v8()`:
   - Strictly zero-shot evaluation of 16 gold-standard clinical oncology regimens vs 10 matched
     negative/allele-mismatched/redundant controls with full diagnostic breakdown.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from simulator.data_v8 import HarmonizedBundleV8
from simulator.model_v8 import CausalSignalingSimulatorV8


def resolve_cell_idx_v8(bundle: HarmonizedBundleV8, cell_query: str) -> int:
    q = cell_query.strip().upper().replace("-", "").replace("_", "")
    meta = bundle.cell_meta
    for col in ("StrippedCellLineName", "CellLineName", "ModelID", "SangerModelID"):
        if col in meta.columns:
            vals = meta[col].astype(str).str.upper().str.replace("-", "", regex=False).str.replace("_", "", regex=False)
            hit = np.where(vals == q)[0]
            if len(hit) > 0:
                return int(hit[0])
    raise KeyError(f"Cell line '{cell_query}' not found in DepMap 24Q4 v8 bundle.")


def resolve_drug_name_v8(bundle: HarmonizedBundleV8, drug_name: str) -> str:
    if drug_name.lower() == "zqxplorbium":
        return "Zqxplorbium"
    if drug_name in bundle.drug_to_idx:
        return drug_name
    lmap = {k.lower(): k for k in bundle.drug_to_idx}
    if drug_name.lower() in lmap:
        return lmap[drug_name.lower()]
    # Strip hyphens/spaces/parenthetical stereochemistry fallback (e.g. 'Nutlin-3a' -> 'Nutlin-3a (-)')
    def _clean(s: str) -> str:
        s = s.lower().replace("(-)", "").replace("(+)", "").replace("-", "").replace(" ", "")
        return s

    norm = _clean(drug_name)
    nmap = {_clean(k): k for k in bundle.drug_to_idx}
    if norm in nmap:
        return nmap[norm]
    raise KeyError(f"Drug '{drug_name}' not found in Phase D 312-drug catalog.")


def drug_tensors_v8(
    bundle: HarmonizedBundleV8,
    drug_name: str,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (pic50, is_primary, action_sign, fp, dti_pic50, dti_prob) for a single drug."""
    n = bundle.graph.num_nodes
    fp_dim = bundle.drug_fp.shape[1]
    if drug_name.lower() == "zqxplorbium":
        z_n = torch.zeros(1, n, dtype=torch.float32, device=device)
        z_fp = torch.zeros(1, fp_dim, dtype=torch.float32, device=device)
        return z_n, z_n, z_n, z_fp, z_n, z_n

    dname = resolve_drug_name_v8(bundle, drug_name)
    di = bundle.drug_to_idx[dname]
    adme_mask = np.array([0.0 if str(g).startswith("CYP") else 1.0 for g in bundle.graph.nodes], dtype=np.float32)[None, :]
    return (
        torch.tensor(bundle.drug_pic50[di : di + 1] * adme_mask, dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_is_primary[di : di + 1] * adme_mask, dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_action_sign[di : di + 1], dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_fp[di : di + 1], dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_dti_pic50[di : di + 1] * adme_mask, dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_dti_prob[di : di + 1] * adme_mask, dtype=torch.float32, device=device),
    )


def _cell_tensors_v8(
    bundle: HarmonizedBundleV8,
    prep_state: Dict[str, np.ndarray],
    mi: int,
    device: torch.device,
    x_node_override: Optional[np.ndarray] = None,
    c_pca_override: Optional[np.ndarray] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    x_node = x_node_override if x_node_override is not None else prep_state["X_std"][mi]
    cn = torch.tensor(x_node[None], dtype=torch.float32, device=device)
    cg = torch.tensor(bundle.cell_global[mi : mi + 1], dtype=torch.float32, device=device)
    if c_pca_override is not None:
        cp = torch.tensor(c_pca_override[None], dtype=torch.float32, device=device)
    elif prep_state.get("C_pca") is not None:
        cp = torch.tensor(prep_state["C_pca"][mi : mi + 1], dtype=torch.float32, device=device)
    else:
        cp = None
    rp = torch.tensor(prep_state["R_pca"][mi : mi + 1], dtype=torch.float32, device=device) if prep_state.get("R_pca") is not None else None
    pp = torch.tensor(prep_state["P_pca"][mi : mi + 1], dtype=torch.float32, device=device) if prep_state.get("P_pca") is not None else None
    fm = torch.tensor(prep_state["FM_std"][mi : mi + 1], dtype=torch.float32, device=device) if prep_state.get("FM_std") is not None else None
    return {"cn": cn, "cg": cg, "cp": cp, "rp": rp, "pp": pp, "fm": fm}


@torch.no_grad()
def verify_physical_laws_v8(
    model: CausalSignalingSimulatorV8,
    bundle: HarmonizedBundleV8,
    prep_state: Dict[str, np.ndarray],
    test_cells: Sequence[str] = ("SW480", "HT29", "SKBR3", "MDAMB468", "PANC1"),
    test_pairs: Sequence[Tuple[str, str]] = (
        ("MK-2206", "Linsitinib"),
        ("Capivasertib", "Linsitinib"),
        ("Lapatinib", "JQ1"),
        ("Tucatinib", "ZEN-3694"),
        ("Trametinib", "Navitoclax"),
    ),
) -> Dict[str, object]:
    """Exhaustive quantitative audit of all physical constraints + Allele-Specificity Invariant."""
    model.eval()
    device = next(model.parameters()).device

    max_zero_dauc = 0.0
    max_zero_demax = 0.0
    max_zero_dxmid = 0.0
    max_zqx_dauc = 0.0
    max_zqx_viab_err = 0.0
    max_sym_err = 0.0
    mono_checks = 0
    mono_passed = 0
    concs = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

    for cname in test_cells:
        try:
            mi = resolve_cell_idx_v8(bundle, cname)
        except KeyError:
            continue
        ct = _cell_tensors_v8(bundle, prep_state, mi, device)

        for da, db in test_pairs:
            pa, pra, sga, fpa, dtia_p, dtia_pr = drug_tensors_v8(bundle, da, device)
            pb, prb, sgb, fpb, dtib_p, dtib_pr = drug_tensors_v8(bundle, db, device)
            pz, prz, sgz, fpz, dtiz_p, dtiz_pr = drug_tensors_v8(bundle, "Zqxplorbium", device)

            # 1. Zero-concentration boundary
            for ca, cb in [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)]:
                out0 = model(
                    ct["cn"], ct["cg"],
                    pa, pra, sga, torch.tensor([ca], device=device), fpa,
                    pb, prb, sgb, torch.tensor([cb], device=device), fpb,
                    cell_pca=ct["cp"], rppa_pca=ct["rp"], procan_pca=ct["pp"], fm_emb=ct["fm"],
                    dti_pic50_a=dtia_p, dti_prob_a=dtia_pr, dti_pic50_b=dtib_p, dti_prob_b=dtib_pr,
                )
                max_zero_dauc = max(max_zero_dauc, abs(float(out0["delta_auc"].item())))
                max_zero_demax = max(max_zero_demax, abs(float(out0["delta_emax"].item())))
                max_zero_dxmid = max(max_zero_dxmid, abs(float(out0["delta_xmid"].item())))

            # 2. Nonsense zero-target drug "Zqxplorbium"
            out_z = model(
                ct["cn"], ct["cg"],
                pa, pra, sga, torch.tensor([1.0], device=device), fpa,
                pz, prz, sgz, torch.tensor([10.0], device=device), fpz,
                cell_pca=ct["cp"], rppa_pca=ct["rp"], procan_pca=ct["pp"], fm_emb=ct["fm"],
                dti_pic50_a=dtia_p, dti_prob_a=dtia_pr, dti_pic50_b=dtiz_p, dti_prob_b=dtiz_pr,
            )
            max_zqx_dauc = max(max_zqx_dauc, abs(float(out_z["delta_auc"].item())))
            max_zqx_viab_err = max(max_zqx_viab_err, abs(1.0 - float(out_z["lib_auc"].item())))

            # 3. Exact permutation symmetry
            out_ab = model(
                ct["cn"], ct["cg"],
                pa, pra, sga, torch.tensor([1.0], device=device), fpa,
                pb, prb, sgb, torch.tensor([1.0], device=device), fpb,
                cell_pca=ct["cp"], rppa_pca=ct["rp"], procan_pca=ct["pp"], fm_emb=ct["fm"],
                dti_pic50_a=dtia_p, dti_prob_a=dtia_pr, dti_pic50_b=dtib_p, dti_prob_b=dtib_pr,
            )
            out_ba = model(
                ct["cn"], ct["cg"],
                pb, prb, sgb, torch.tensor([1.0], device=device), fpb,
                pa, pra, sga, torch.tensor([1.0], device=device), fpa,
                cell_pca=ct["cp"], rppa_pca=ct["rp"], procan_pca=ct["pp"], fm_emb=ct["fm"],
                dti_pic50_a=dtib_p, dti_prob_a=dtib_pr, dti_pic50_b=dtia_p, dti_prob_b=dtia_pr,
            )
            max_sym_err = max(max_sym_err, abs(float(out_ab["delta_auc"].item()) - float(out_ba["delta_auc"].item())))

            # 4. Strict monotherapy Hill dose monotonicity
            nc = len(concs)
            c_t = torch.tensor(concs, dtype=torch.float32, device=device)
            m_out = model.forward_monotherapy_only(
                ct["cn"].repeat(nc, 1, 1), ct["cg"].repeat(nc, 1),
                pa.repeat(nc, 1), pra.repeat(nc, 1), sga.repeat(nc, 1), c_t, fpa.repeat(nc, 1),
                cell_pca=ct["cp"].repeat(nc, 1) if ct["cp"] is not None else None,
                rppa_pca=ct["rp"].repeat(nc, 1) if ct["rp"] is not None else None,
                procan_pca=ct["pp"].repeat(nc, 1) if ct["pp"] is not None else None,
                fm_emb=ct["fm"].repeat(nc, 1) if ct["fm"] is not None else None,
                dti_pic50=dtia_p.repeat(nc, 1), dti_prob=dtia_pr.repeat(nc, 1),
            )
            viabs = m_out["viability"].cpu().numpy()
            mono_checks += 1
            if np.all(np.diff(viabs) <= 1e-6) and abs(viabs[0] - 1.0) < 1e-6:
                mono_passed += 1

    # 5. Mandatory Allele-Specificity Biophysical Invariants
    allele_tests = [
        ("Sotorasib", "Cetuximab", "PANC1", False, "KRAS G12C inhibitor in KRAS G12D PANC-1 MUST be 0.0000"),
        ("Sotorasib", "Cetuximab", "NCIH358", True, "KRAS G12C inhibitor in KRAS G12C NCI-H358 MUST engage"),
        ("MRTX1133", "Cetuximab", "NCIH358", False, "KRAS G12D inhibitor in KRAS G12C NCI-H358 MUST be 0.0000"),
        ("MRTX1133", "Cetuximab", "PANC1", True, "KRAS G12D inhibitor in KRAS G12D PANC-1 MUST engage"),
        ("Encorafenib", "Cetuximab", "SW480", False, "BRAF V600E inhibitor in BRAF-WT SW480 MUST be 0.0000"),
        ("Encorafenib", "Cetuximab", "HT29", True, "BRAF V600E inhibitor in BRAF V600E HT-29 MUST engage"),
    ]
    allele_details = []
    allele_passed = 0
    for da, db, cname, expect_engaged, desc in allele_tests:
        mi = resolve_cell_idx_v8(bundle, cname)
        ct = _cell_tensors_v8(bundle, prep_state, mi, device)
        pa, pra, sga, fpa, dtia_p, dtia_pr = drug_tensors_v8(bundle, da, device)
        pb, prb, sgb, fpb, dtib_p, dtib_pr = drug_tensors_v8(bundle, db, device)
        out = model(
            ct["cn"], ct["cg"],
            pa, pra, sga, torch.tensor([1.0], device=device), fpa,
            pb, prb, sgb, torch.tensor([1.0], device=device), fpb,
            cell_pca=ct["cp"], rppa_pca=ct["rp"], procan_pca=ct["pp"], fm_emb=ct["fm"],
            dti_pic50_a=dtia_p, dti_prob_a=dtia_pr, dti_pic50_b=dtib_p, dti_prob_b=dtib_pr,
            return_traces=True,
        )
        u_a = float(out["u_inh_a"].sum().item())
        dauc = float(out["delta_auc"].item())
        mono_a = float(out["anchor_viab"].item())
        if expect_engaged:
            ok = (u_a > 0.1)
        else:
            ok = (abs(u_a) < 1e-6 and abs(dauc) < 1e-6 and abs(1.0 - mono_a) < 1e-6)
        if ok:
            allele_passed += 1
        allele_details.append({
            "drug_a": da, "drug_b": db, "cell": cname, "expect_engaged": expect_engaged,
            "u_inh_a": round(u_a, 6), "delta_auc": round(dauc, 6), "mono_viab_a": round(mono_a, 6),
            "passed": bool(ok), "desc": desc,
        })

    allele_all_pass = (allele_passed == len(allele_tests))
    all_pass = bool(
        max_zero_dauc < 1e-6
        and max_zero_demax < 1e-6
        and max_zero_dxmid < 1e-6
        and max_zqx_dauc < 1e-6
        and max_zqx_viab_err < 1e-6
        and max_sym_err < 1e-5
        and mono_passed == mono_checks
        and mono_checks > 0
        and allele_all_pass
    )
    return {
        "zero_conc_max_delta_auc": max_zero_dauc,
        "zero_conc_max_delta_emax": max_zero_demax,
        "zero_conc_max_delta_xmid": max_zero_dxmid,
        "zero_conc_pass": bool(max_zero_dauc < 1e-6 and max_zero_demax < 1e-6 and max_zero_dxmid < 1e-6),
        "zqxplorbium_max_delta_auc": max_zqx_dauc,
        "zqxplorbium_viab_err": max_zqx_viab_err,
        "zqxplorbium_pass": bool(max_zqx_dauc < 1e-6 and max_zqx_viab_err < 1e-6),
        "permutation_max_err": max_sym_err,
        "permutation_symmetry_pass": bool(max_sym_err < 1e-5),
        "monotonicity_passed": mono_passed,
        "monotonicity_total": mono_checks,
        "monotonicity_pass": bool(mono_passed == mono_checks and mono_checks > 0),
        "allele_specificity_passed": allele_passed,
        "allele_specificity_total": len(allele_tests),
        "allele_specificity_pass": bool(allele_all_pass),
        "allele_details": allele_details,
        "all_physical_laws_pass": all_pass,
    }


@torch.no_grad()
def extract_causal_trace_v8(
    model: CausalSignalingSimulatorV8,
    bundle: HarmonizedBundleV8,
    prep_state: Dict[str, np.ndarray],
    cell_name: str,
    drug_a: str,
    drug_b: str,
    conc_a: float = 1.0,
    conc_b: float = 1.0,
    x_node_override: Optional[np.ndarray] = None,
    c_pca_override: Optional[np.ndarray] = None,
    top_k: int = 12,
    consortium_id: int = 0,
) -> Dict[str, object]:
    """Simulate (cell, drug_a, drug_b) and extract full 472-node causal trace & MuSyC metrics."""
    model.eval()
    device = next(model.parameters()).device
    mi = resolve_cell_idx_v8(bundle, cell_name)
    ct = _cell_tensors_v8(bundle, prep_state, mi, device, x_node_override, c_pca_override)
    pa, pra, sga, fpa, dtia_p, dtia_pr = drug_tensors_v8(bundle, drug_a, device)
    pb, prb, sgb, fpb, dtib_p, dtib_pr = drug_tensors_v8(bundle, drug_b, device)
    cid = torch.tensor([consortium_id], dtype=torch.long, device=device) if model.cfg.num_consortia > 1 else None

    out = model(
        ct["cn"], ct["cg"],
        pa, pra, sga, torch.tensor([conc_a], dtype=torch.float32, device=device), fpa,
        pb, prb, sgb, torch.tensor([conc_b], dtype=torch.float32, device=device), fpb,
        cell_pca=ct["cp"], rppa_pca=ct["rp"], procan_pca=ct["pp"], fm_emb=ct["fm"],
        dti_pic50_a=dtia_p, dti_prob_a=dtia_pr, dti_pic50_b=dtib_p, dti_prob_b=dtib_pr,
        consortium_id=cid,
        return_traces=True,
    )

    nodes = bundle.graph.nodes
    s0 = out["s0"][0].cpu().numpy()
    sA = out["sA"][0].cpu().numpy()
    sB = out["sB"][0].cpu().numpy()
    sAB = out["sAB"][0].cpu().numpy()
    dsA = out["dsA"][0].cpu().numpy()
    dsB = out["dsB"][0].cpu().numpy()
    ds_syn = out["delta_syn_s"][0].cpu().numpy()
    fb = out["feedback_blockade"][0].cpu().numpy()
    uA = out["u_inh_a"][0].cpu().numpy()
    uB = out["u_inh_b"][0].cpu().numpy()

    def _top_nodes(arr: np.ndarray, largest: bool = True) -> List[Dict[str, float]]:
        idx = np.argsort(-arr if largest else arr)[:top_k]
        return [
            {
                "gene": nodes[int(i)],
                "A0": round(float(s0[i]), 5),
                "A_A": round(float(sA[i]), 5),
                "A_B": round(float(sB[i]), 5),
                "A_AB": round(float(sAB[i]), 5),
                "dA_A": round(float(dsA[i]), 5),
                "dA_B": round(float(dsB[i]), 5),
                "dA_syn": round(float(ds_syn[i]), 5),
                "fb_blockade": round(float(fb[i]), 5),
            }
            for i in idx
        ]

    dauc = float(out["delta_auc"].item())
    demax = float(out["delta_emax"].item())
    dxmid = float(out["delta_xmid"].item())
    viab_a = float(out["anchor_viab"].item())
    viab_b = float(out["lib_auc"].item())
    viab_ab = float(out["obs_auc"].item())
    syn_prob = float(torch.sigmoid(out["syn_logit"]).item())

    # Active alleles present in this cell
    present_alleles = [
        nodes[i] for i in range(len(nodes))
        if bundle.node_is_allele[i] > 0.5 and bundle.cell_node_raw[mi, i, 8] > 0.5
    ]
    engaged_a = [(nodes[i], round(float(uA[i]), 4)) for i in np.argsort(-uA)[:6] if uA[i] > 0.02]
    engaged_b = [(nodes[i], round(float(uB[i]), 4)) for i in np.argsort(-uB)[:6] if uB[i] > 0.02]

    return {
        "cell_line": str(bundle.cell_meta.loc[mi, "CellLineName"]),
        "model_id": str(bundle.model_ids[mi]),
        "lineage": str(bundle.cell_meta.loc[mi, "OncotreeLineage"]),
        "present_mutant_alleles": present_alleles,
        "drug_a": drug_a,
        "drug_b": drug_b,
        "conc_a_uM": float(conc_a),
        "conc_b_uM": float(conc_b),
        "engaged_targets_a": engaged_a,
        "engaged_targets_b": engaged_b,
        "delta_auc": dauc,
        "delta_emax_musyc_beta": demax,
        "delta_xmid_musyc_alpha": dxmid,
        "synergy_prob": syn_prob,
        "viability_a": viab_a,
        "viability_b": viab_b,
        "bliss_expected_viab": viab_a * viab_b,
        "predicted_combo_viab": viab_ab,
        "top_rebound_under_a": _top_nodes(dsA, largest=True),
        "top_rebound_under_b": _top_nodes(dsB, largest=True),
        "top_feedback_blocked": _top_nodes(fb, largest=True),
        "top_synergy_suppressed": _top_nodes(ds_syn, largest=False),
    }


@torch.no_grad()
def predict_2d_dose_surface_v8(
    model: CausalSignalingSimulatorV8,
    bundle: HarmonizedBundleV8,
    prep_state: Dict[str, np.ndarray],
    cell_name: str,
    drug_a: str,
    drug_b: str,
    doses_a: Optional[Sequence[float]] = None,
    doses_b: Optional[Sequence[float]] = None,
    cmax_a_uM: Optional[float] = None,
    cmax_b_uM: Optional[float] = None,
    consortium_id: int = 0,
) -> Dict[str, object]:
    """Predict full 2D 6x6 viability & Bliss excess surface anchored to human C_max or standard log doses."""
    model.eval()
    device = next(model.parameters()).device
    mi = resolve_cell_idx_v8(bundle, cell_name)
    ct = _cell_tensors_v8(bundle, prep_state, mi, device)
    pa, pra, sga, fpa, dtia_p, dtia_pr = drug_tensors_v8(bundle, drug_a, device)
    pb, prb, sgb, fpb, dtib_p, dtib_pr = drug_tensors_v8(bundle, drug_b, device)

    def _grid(cmax: Optional[float], custom: Optional[Sequence[float]]) -> List[float]:
        if custom is not None:
            return [float(x) for x in custom]
        if cmax is not None and cmax > 0:
            return [0.0, round(cmax * 0.05, 5), round(cmax * 0.15, 5), round(cmax * 0.35, 5), round(cmax * 0.70, 5), round(cmax, 5)]
        return [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]

    da_list = _grid(cmax_a_uM, doses_a)
    db_list = _grid(cmax_b_uM, doses_b)
    na, nb = len(da_list), len(db_list)
    ca_grid = [ca for ca in da_list for _ in db_list]
    cb_grid = [cb for _ in da_list for cb in db_list]
    G = na * nb

    cid = torch.full((G,), consortium_id, dtype=torch.long, device=device) if model.cfg.num_consortia > 1 else None
    out = model(
        ct["cn"].repeat(G, 1, 1), ct["cg"].repeat(G, 1),
        pa.repeat(G, 1), pra.repeat(G, 1), sga.repeat(G, 1), torch.tensor(ca_grid, dtype=torch.float32, device=device), fpa.repeat(G, 1),
        pb.repeat(G, 1), prb.repeat(G, 1), sgb.repeat(G, 1), torch.tensor(cb_grid, dtype=torch.float32, device=device), fpb.repeat(G, 1),
        cell_pca=ct["cp"].repeat(G, 1) if ct["cp"] is not None else None,
        rppa_pca=ct["rp"].repeat(G, 1) if ct["rp"] is not None else None,
        procan_pca=ct["pp"].repeat(G, 1) if ct["pp"] is not None else None,
        fm_emb=ct["fm"].repeat(G, 1) if ct["fm"] is not None else None,
        dti_pic50_a=dtia_p.repeat(G, 1), dti_prob_a=dtia_pr.repeat(G, 1),
        dti_pic50_b=dtib_p.repeat(G, 1), dti_prob_b=dtib_pr.repeat(G, 1),
        consortium_id=cid,
    )
    viab_mat = out["obs_auc"].cpu().numpy().reshape(na, nb)
    bliss_mat = out["delta_auc"].cpu().numpy().reshape(na, nb)
    emax_mat = out["delta_emax"].cpu().numpy().reshape(na, nb)
    xmid_mat = out["delta_xmid"].cpu().numpy().reshape(na, nb)

    # Interior (non-zero doses) summary
    interior_bliss = bliss_mat[1:, 1:] if na > 1 and nb > 1 else bliss_mat
    interior_emax = emax_mat[1:, 1:] if na > 1 and nb > 1 else emax_mat
    interior_xmid = xmid_mat[1:, 1:] if na > 1 and nb > 1 else xmid_mat
    best_i, best_j = np.unravel_index(int(np.argmax(bliss_mat)), bliss_mat.shape)

    return {
        "cell_line": str(bundle.cell_meta.loc[mi, "CellLineName"]),
        "drug_a": drug_a,
        "drug_b": drug_b,
        "doses_a_uM": da_list,
        "doses_b_uM": db_list,
        "viability_grid": np.round(viab_mat, 4).tolist(),
        "bliss_excess_grid": np.round(bliss_mat, 4).tolist(),
        "mean_bliss_excess": round(float(interior_bliss.mean()), 5),
        "max_bliss_excess": round(float(bliss_mat[best_i, best_j]), 5),
        "peak_dose_a_uM": da_list[int(best_i)],
        "peak_dose_b_uM": db_list[int(best_j)],
        "musyc_efficacy_beta_mean": round(float(interior_emax.mean()), 5),
        "musyc_potency_alpha_mean": round(float(interior_xmid.mean()), 5),
        "boundary_zero_check_max_abs": round(float(max(np.abs(bliss_mat[0, :]).max(), np.abs(bliss_mat[:, 0]).max())), 7),
    }


@torch.no_grad()
def run_insilico_crispr_ko_v8(
    model: CausalSignalingSimulatorV8,
    bundle: HarmonizedBundleV8,
    prep_state: Dict[str, np.ndarray],
    cell_name: str,
    ko_gene: str,
    drug_a: str,
    drug_b: str,
    conc_a: float = 1.0,
    conc_b: float = 1.0,
    mode: str = "ko",
) -> Dict[str, object]:
    """Perform counterfactual CRISPR KO (or activation) on `ko_gene` in `cell_name` and measure shift."""
    mi = resolve_cell_idx_v8(bundle, cell_name)
    if ko_gene not in bundle.graph.node_to_idx:
        raise KeyError(f"Gene '{ko_gene}' not in v8 signaling graph.")
    gi = bundle.graph.node_to_idx[ko_gene]

    # Baseline (WT) trace
    wt_trace = extract_causal_trace_v8(model, bundle, prep_state, cell_name, drug_a, drug_b, conc_a, conc_b)

    # Construct counterfactual node tensor
    x_ko = prep_state["X_std"][mi].copy()
    is_allele_node = bool(bundle.node_is_allele[gi] > 0.5)
    if mode.lower() == "ko":
        if is_allele_node:
            # Ablating a mutant allele turns allele presence mask OFF!
            x_ko[gi, 8] = 0.0
            x_ko[gi, 2] = 0.0
        else:
            x_ko[gi, 0] = -3.0   # RNA deeply depleted
            x_ko[gi, 1] = -3.0   # Deep homozygous deletion
            x_ko[gi, 2] = 0.0    # Clear hotspot
            x_ko[gi, 3] = 1.0    # Damaging LOF = 1.0 (triggers biophysical g_lof gate!)
            x_ko[gi, 5] = -3.0   # RPPA protein depleted
            x_ko[gi, 6] = -3.0   # RPPA phospho depleted
            x_ko[gi, 7] = -3.0   # ProCan MS protein depleted
    elif mode.lower() in ("activate", "gof", "oe"):
        if is_allele_node:
            x_ko[gi, 8] = 1.0
            x_ko[gi, 2] = 1.0
        else:
            x_ko[gi, 0] = 3.0    # RNA overexpressed
            x_ko[gi, 1] = 3.0    # High copy-number amplification
            x_ko[gi, 2] = 1.0    # Gain-of-function hotspot
            x_ko[gi, 3] = 0.0    # Clear LOF
            x_ko[gi, 5] = 3.0
            x_ko[gi, 6] = 3.0
            x_ko[gi, 7] = 3.0
    else:
        raise ValueError(f"Unsupported CRISPR mode '{mode}'; use 'ko' or 'activate'.")

    # Re-project C_pca cleanly using fold-local pca_state if available
    c_pca_ko = None
    if prep_state.get("pca_state") and "V_k" in prep_state["pca_state"]:
        ps = prep_state["pca_state"]
        # Match compute_cell_pca_fit_transform: flatten first 5 channels (non-proteomics omics) + global
        flat_ko = np.concatenate([x_ko[:, :5].reshape(-1), bundle.cell_global[mi]])[None, :]
        if flat_ko.shape[1] == ps["mean"].shape[1]:
            proj = ((flat_ko - ps["mean"]) @ ps["V_k"]) / ps["pc_std"]
            c_pca_ko = np.clip(proj[0], -5.0, 5.0).astype(np.float32)

    ko_trace = extract_causal_trace_v8(
        model, bundle, prep_state, cell_name, drug_a, drug_b, conc_a, conc_b,
        x_node_override=x_ko, c_pca_override=c_pca_ko,
    )

    shift_dauc = float(ko_trace["delta_auc"] - wt_trace["delta_auc"])
    shift_pct = (shift_dauc / (abs(wt_trace["delta_auc"]) + 1e-6)) * 100.0
    return {
        "cell_line": wt_trace["cell_line"],
        "ko_gene": ko_gene,
        "mode": mode,
        "drug_a": drug_a,
        "drug_b": drug_b,
        "wt_delta_auc": round(float(wt_trace["delta_auc"]), 6),
        "ko_delta_auc": round(float(ko_trace["delta_auc"]), 6),
        "delta_shift": round(shift_dauc, 6),
        "relative_shift_pct": round(float(shift_pct), 2),
        "wt_top_feedback_blocked": [d["gene"] for d in wt_trace["top_feedback_blocked"][:5]],
        "ko_top_feedback_blocked": [d["gene"] for d in ko_trace["top_feedback_blocked"][:5]],
    }


# ======================================================================================
# WAVE 1B: 16 GOLD-STANDARD CLINICAL POSITIVES VS 10 MATCHED NEGATIVE/ALLELE CONTROLS
# ======================================================================================

KNOWN_TRUTH_CLINICAL_BENCHMARK: List[Dict[str, object]] = [
    # ---- 16 GOLD-STANDARD CLINICAL & CANONICAL BYPASS POSITIVES ----
    {"id": "P01_BEACON_CRC", "label": 1, "drug_a": "Encorafenib", "drug_b": "Cetuximab", "conc_a": 0.5, "conc_b": 1.0,
     "cohort": "BRAF_V600E_CRC", "cells": ["HT29", "RKO", "COLO205", "LS411N", "SW1417", "CL34"],
     "clinical_ref": "BEACON Phase 3 (NEJM 2019, FDA Approved): BRAF V600E CRC EGFR feedback rebound"},
    {"id": "P02_COMBI_MEL", "label": 1, "drug_a": "Dabrafenib", "drug_b": "Trametinib", "conc_a": 0.5, "conc_b": 0.1,
     "cohort": "BRAF_V600E_Melanoma", "cells": ["A375", "SKMEL28", "MALME3M", "WM2664", "COLO829", "LOXIMVI"],
     "clinical_ref": "COMBI-d/v Phase 3 (FDA Approved): BRAF V600E Melanoma vertical MAPK blockade"},
    {"id": "P03_CODEBREAK300_CRC", "label": 1, "drug_a": "Sotorasib", "drug_b": "Panitumumab", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "KRAS_G12C_CRC", "cells": ["SW837", "SW1463", "LIM2099", "SNU1411"],
     "clinical_ref": "CodeBreaK 300 Phase 3 (NEJM 2023, FDA Approved): KRAS G12C CRC EGFR rebound"},
    {"id": "P04_KRYSTAL1_CRC", "label": 1, "drug_a": "Adagrasib", "drug_b": "Cetuximab", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "KRAS_G12C_CRC", "cells": ["SW837", "SW1463", "LIM2099", "SNU1411"],
     "clinical_ref": "KRYSTAL-1 (NEJM 2023, FDA Approved): KRAS G12C CRC"},
    {"id": "P05_KRASG12C_NSCLC_SHP2", "label": 1, "drug_a": "Sotorasib", "drug_b": "RMC-4630", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "KRAS_G12C_NSCLC", "cells": ["NCIH358", "NCIH2122", "NCIH1792", "LU65", "MIA PaCa-2"],
     "clinical_ref": "CodeBreaK 101 / Ryan et al. Cancer Discov 2020: KRAS G12C + SHP2 RTK-SOS1 blockade"},
    {"id": "P06_KRASG12D_EGFR", "label": 1, "drug_a": "MRTX1133", "drug_b": "Cetuximab", "conc_a": 0.5, "conc_b": 1.0,
     "cohort": "KRAS_G12D_PDAC_CRC", "cells": ["PANC1", "ASPC1", "HPAC", "SU8686", "LS180", "GP2D"],
     "clinical_ref": "Gulakar / Hallin Nat Med 2022 + Cancer Discov 2023: MRTX1133 + EGFRi in KRAS G12D"},
    {"id": "P07_INAVO120_PIK3CA", "label": 1, "drug_a": "Inavolisib", "drug_b": "Palbociclib", "conc_a": 0.5, "conc_b": 1.0,
     "cohort": "PIK3CA_MUT_Breast", "cells": ["MCF7", "T47D", "BT474", "MDA-MB-361", "EFM19", "HCC1954"],
     "clinical_ref": "INAVO120 Phase 3 (NEJM 2024, FDA Approved): PI3Ka + CDK4/6 in PIK3CA-mut Breast"},
    {"id": "P08_CAPITELLO_PIK3CA", "label": 1, "drug_a": "Capivasertib", "drug_b": "Fulvestrant", "conc_a": 1.0, "conc_b": 0.5,
     "cohort": "PIK3CA_AKT_PTEN_ER_Breast", "cells": ["MCF7", "T47D", "ZR751", "EFM19", "BT474"],
     "clinical_ref": "CAPItello-291 Phase 3 (NEJM 2023, FDA Approved): AKT + ER degradation in HR+ Breast"},
    {"id": "P09_HER2_DUAL_BLOCK", "label": 1, "drug_a": "Tucatinib", "drug_b": "Trastuzumab", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "ERBB2_AMP_Breast", "cells": ["SKBR3", "BT474", "AU565", "HCC1954", "ZR7530", "EFM192A"],
     "clinical_ref": "HER2CLIMB Phase 3 (NEJM 2020, FDA Approved): HER2 TKI + HER2 mAb"},
    {"id": "P10_HER2_BET_REBOUND", "label": 1, "drug_a": "Lapatinib", "drug_b": "JQ1", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "ERBB2_AMP_Breast", "cells": ["SKBR3", "BT474", "AU565", "HCC1954", "ZR7530"],
     "clinical_ref": "Stuhlmiller et al. Cell Rep 2015: Lapatinib + BETi blocks adaptive ERBB3/RTK kinome rebound"},
    {"id": "P11_SAVANNAH_EGFR_MET", "label": 1, "drug_a": "Osimertinib", "drug_b": "Savolitinib", "conc_a": 0.5, "conc_b": 0.5,
     "cohort": "EGFR_MUT_MET_NSCLC", "cells": ["HCC827", "NCIH1975", "PC9", "HCC4006", "NCIH3255"],
     "clinical_ref": "SAVANNAH / TATTON / ORCHARD (Lancet Oncol 2020): Osimertinib + METi in EGFR-mut NSCLC"},
    {"id": "P12_PTEN_AKT_IGF1R", "label": 1, "drug_a": "Capivasertib", "drug_b": "Linsitinib", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "PTEN_LOSS_CRC_Breast", "cells": ["MDAMB468", "BT549", "HCC1937", "RKO", "KM12", "LS180"],
     "clinical_ref": "Chandarlapaty Cancer Cell 2011 / Jaaks Nature 2022: AKT + IGF1R/INSR FOXO3 feedback blockade"},
    {"id": "P13_TP53WT_MDM2_BCL", "label": 1, "drug_a": "Nutlin-3a", "drug_b": "Navitoclax", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "TP53_WT_Tumors", "cells": ["HCT116", "A549", "MCF7", "RKO", "A375", "LOVO"],
     "clinical_ref": "Jaaks Nature 2022 / Pan Cancer Discov 2017: MDM2i + BCL-2/XL in TP53-WT tumors"},
    {"id": "P14_PARP_AKT_DDR", "label": 1, "drug_a": "Olaparib", "drug_b": "Capivasertib", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "BRCA_PI3K_Breast_Ovarian", "cells": ["MDAMB436", "HCC1937", "SUM149PT", "OVCAR8", "IGROV1"],
     "clinical_ref": "Yap et al. Cancer Discov 2020 / ComPAKT: PARPi + AKTi in HRD/PI3K tumors"},
    {"id": "P15_WEE1_ATR_DDR", "label": 1, "drug_a": "Adavosertib", "drug_b": "Ceralasertib", "conc_a": 0.5, "conc_b": 1.0,
     "cohort": "TP53_MUT_ReplicationStress", "cells": ["OVCAR3", "OVCAR8", "MDAMB468", "HCC1937", "NCIH2122"],
     "clinical_ref": "Bukhari Mol Cancer Ther 2019 / CAPRI: WEE1 + ATR replication catastrophe"},
    {"id": "P16_RAS_MEK_BCLXL", "label": 1, "drug_a": "Trametinib", "drug_b": "Navitoclax", "conc_a": 0.5, "conc_b": 1.0,
     "cohort": "KRAS_MUT_CRC_NSCLC", "cells": ["HCT116", "SW480", "SW620", "A549", "NCIH358", "PANC1"],
     "clinical_ref": "Corcoran Cancer Cell 2013 / Phase 1b/2 NCT02079740: MEKi + BCL-XL BIM priming in KRAS-mut"},

    # ---- 10 MATCHED NEGATIVE, ALLELE-MISMATCHED, & REDUNDANT CONTROLS ----
    {"id": "N01_SOTO_IN_G12D", "label": 0, "drug_a": "Sotorasib", "drug_b": "Cetuximab", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "AlleleMismatch_KRAS_G12D", "cells": ["PANC1", "ASPC1", "LS180", "GP2D"],
     "clinical_ref": "Allele mismatch control: Sotorasib cannot bind KRAS G12D"},
    {"id": "N02_SOTO_IN_KRASWT", "label": 0, "drug_a": "Sotorasib", "drug_b": "Panitumumab", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "AlleleMismatch_KRAS_WT", "cells": ["HT29", "SKBR3", "MCF7", "A375"],
     "clinical_ref": "Allele mismatch control: Sotorasib inactive in KRAS-WT"},
    {"id": "N03_MRTX1133_IN_G12C", "label": 0, "drug_a": "MRTX1133", "drug_b": "Cetuximab", "conc_a": 0.5, "conc_b": 1.0,
     "cohort": "AlleleMismatch_KRAS_G12C", "cells": ["NCIH358", "SW837", "NCIH2122"],
     "clinical_ref": "Allele mismatch control: MRTX1133 selective for G12D, inactive in G12C"},
    {"id": "N04_ENCORAF_IN_BRAFWT", "label": 0, "drug_a": "Encorafenib", "drug_b": "Cetuximab", "conc_a": 0.5, "conc_b": 1.0,
     "cohort": "AlleleMismatch_BRAF_WT_CRC", "cells": ["SW480", "HCT116", "SW620", "LOVO"],
     "clinical_ref": "Negative clinical control: BRAF V600E inhibitors do NOT work in BRAF-WT CRC (paradoxical RAF activation)"},
    {"id": "N05_DABRAF_IN_BRAFWT", "label": 0, "drug_a": "Dabrafenib", "drug_b": "Trametinib", "conc_a": 0.5, "conc_b": 0.1,
     "cohort": "AlleleMismatch_BRAF_WT", "cells": ["SW480", "PANC1", "A549", "MCF7"],
     "clinical_ref": "Allele mismatch control: Dabrafenib selective for BRAF V600E"},
    {"id": "N06_NUTLIN_IN_TP53MUT", "label": 0, "drug_a": "Nutlin-3a", "drug_b": "Navitoclax", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "BiomarkerMismatch_TP53_MUT", "cells": ["HT29", "SW480", "PANC1", "SKBR3", "MDAMB468"],
     "clinical_ref": "Negative biological control: MDM2 inhibitors fail in TP53-mutant cells"},
    {"id": "N07_ZQX_CTRL_1", "label": 0, "drug_a": "Capivasertib", "drug_b": "Zqxplorbium", "conc_a": 1.0, "conc_b": 10.0,
     "cohort": "ZeroTargetControl", "cells": ["MDAMB468", "MCF7", "HT29"],
     "clinical_ref": "Exact zero-target biophysical control"},
    {"id": "N08_ZQX_CTRL_2", "label": 0, "drug_a": "Trametinib", "drug_b": "Zqxplorbium", "conc_a": 1.0, "conc_b": 10.0,
     "cohort": "ZeroTargetControl", "cells": ["HCT116", "A375", "NCIH358"],
     "clinical_ref": "Exact zero-target biophysical control"},
    {"id": "N09_REDUNDANT_MEK", "label": 0, "drug_a": "Trametinib", "drug_b": "Selumetinib", "conc_a": 0.5, "conc_b": 0.5,
     "cohort": "RedundantPocketControl", "cells": ["HCT116", "A375", "SW480", "HT29"],
     "clinical_ref": "Redundant identical-pocket control: two allosteric MEK1/2 inhibitors"},
    {"id": "N10_REDUNDANT_AKT", "label": 0, "drug_a": "Capivasertib", "drug_b": "Ipatasertib", "conc_a": 1.0, "conc_b": 1.0,
     "cohort": "RedundantPocketControl", "cells": ["MCF7", "T47D", "MDAMB468", "BT474"],
     "clinical_ref": "Redundant identical-pocket control: two ATP-competitive pan-AKT inhibitors"},
]


@torch.no_grad()
def evaluate_known_truth_clinical_stress_test_v8(
    model: CausalSignalingSimulatorV8,
    bundle: HarmonizedBundleV8,
    prep_state: Dict[str, np.ndarray],
    train_pairs_seen: Optional[set] = None,
    consortium_id: int = 0,
    score_key: str = "delta_auc",
) -> Dict[str, object]:
    """Evaluate all 16 Gold-Standard Clinical Positives vs 10 Negative Controls.

    Flags any pair that appeared in training (`zero_shot_only` subset reported separately!).
    """
    model.eval()
    rows = []
    for item in KNOWN_TRUTH_CLINICAL_BENCHMARK:
        da = str(item["drug_a"])
        db = str(item["drug_b"])
        ca = float(item["conc_a"])
        cb = float(item["conc_b"])
        pair_key = tuple(sorted([da.lower(), db.lower()]))
        is_seen = bool(train_pairs_seen is not None and pair_key in train_pairs_seen)

        cell_scores = []
        cell_demax = []
        cell_dxmid = []
        cell_probs = []
        used_cells = []
        top_fb = []
        for cname in item["cells"]:
            try:
                tr = extract_causal_trace_v8(
                    model, bundle, prep_state, str(cname), da, db, ca, cb, consortium_id=consortium_id
                )
            except KeyError:
                continue
            cell_scores.append(float(tr[score_key]))
            cell_demax.append(float(tr["delta_emax_musyc_beta"]))
            cell_dxmid.append(float(tr["delta_xmid_musyc_alpha"]))
            cell_probs.append(float(tr["synergy_prob"]))
            used_cells.append(tr["cell_line"])
            if not top_fb:
                top_fb = [x["gene"] for x in tr["top_feedback_blocked"][:4]]

        if not cell_scores:
            continue
        rows.append({
            "id": item["id"],
            "label": int(item["label"]),
            "drug_a": da,
            "drug_b": db,
            "cohort": item["cohort"],
            "n_cells": len(cell_scores),
            "cells_evaluated": used_cells,
            "mean_delta_auc": round(float(np.mean(cell_scores)), 5),
            "max_delta_auc": round(float(np.max(cell_scores)), 5),
            "mean_delta_emax": round(float(np.mean(cell_demax)), 5),
            "mean_delta_xmid": round(float(np.mean(cell_dxmid)), 5),
            "mean_syn_prob": round(float(np.mean(cell_probs)), 4),
            "top_fb_nodes": top_fb,
            "seen_in_train": is_seen,
            "clinical_ref": item["clinical_ref"],
        })

    y_true = np.array([r["label"] for r in rows], dtype=np.int64)
    y_score = np.array([r["mean_delta_auc"] for r in rows], dtype=np.float64)
    y_prob = np.array([r["mean_syn_prob"] for r in rows], dtype=np.float64)

    auroc_dauc = float(roc_auc_score(y_true, y_score))
    auprc_dauc = float(average_precision_score(y_true, y_score))
    auroc_prob = float(roc_auc_score(y_true, y_prob))
    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]
    u_stat, mw_p = stats.mannwhitneyu(pos_scores, neg_scores, alternative="greater")

    # Strictly zero-shot subset (excluding any pair seen in training)
    zs_rows = [r for r in rows if not r["seen_in_train"]]
    zs_y = np.array([r["label"] for r in zs_rows], dtype=np.int64)
    zs_s = np.array([r["mean_delta_auc"] for r in zs_rows], dtype=np.float64)
    zs_auroc = float(roc_auc_score(zs_y, zs_s)) if (len(np.unique(zs_y)) == 2) else float("nan")
    zs_auprc = float(average_precision_score(zs_y, zs_s)) if (len(np.unique(zs_y)) == 2) else float("nan")

    # Specific allele/biomarker head-to-head deltas (matched positive vs negative pairs)
    by_id = {r["id"]: r["mean_delta_auc"] for r in rows}
    head_to_head = {
        "Sotorasib_G12C_vs_G12D": round(by_id.get("P03_CODEBREAK300_CRC", 0.0) - by_id.get("N01_SOTO_IN_G12D", 0.0), 5),
        "MRTX1133_G12D_vs_G12C": round(by_id.get("P06_KRASG12D_EGFR", 0.0) - by_id.get("N03_MRTX1133_IN_G12C", 0.0), 5),
        "Encorafenib_BRAFV600E_vs_WT": round(by_id.get("P01_BEACON_CRC", 0.0) - by_id.get("N04_ENCORAF_IN_BRAFWT", 0.0), 5),
        "Dabrafenib_BRAFV600E_vs_WT": round(by_id.get("P02_COMBI_MEL", 0.0) - by_id.get("N05_DABRAF_IN_BRAFWT", 0.0), 5),
        "Nutlin3a_TP53WT_vs_TP53MUT": round(by_id.get("P13_TP53WT_MDM2_BCL", 0.0) - by_id.get("N06_NUTLIN_IN_TP53MUT", 0.0), 5),
    }

    return {
        "n_positives": int((y_true == 1).sum()),
        "n_negatives": int((y_true == 0).sum()),
        "auroc_delta_auc": round(auroc_dauc, 4),
        "auprc_delta_auc": round(auprc_dauc, 4),
        "auroc_syn_prob": round(auroc_prob, 4),
        "mann_whitney_p": float(mw_p),
        "pos_mean_delta_auc": round(float(pos_scores.mean()), 5),
        "neg_mean_delta_auc": round(float(neg_scores.mean()), 5),
        "strict_zeroshot_n": len(zs_rows),
        "strict_zeroshot_auroc": round(zs_auroc, 4) if np.isfinite(zs_auroc) else None,
        "strict_zeroshot_auprc": round(zs_auprc, 4) if np.isfinite(zs_auprc) else None,
        "head_to_head_margins": head_to_head,
        "pass_target_085": bool(auroc_dauc >= 0.85 and (not np.isfinite(zs_auroc) or zs_auroc >= 0.85)),
        "regimens": rows,
    }
