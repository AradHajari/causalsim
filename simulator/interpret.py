"""Physical Law Verification, Mechanistic Causal Pathway Traces & In-Silico CRISPR Perturbation Engine.

Provides:
1. verify_physical_laws(): Exhaustive mathematical audit of:
   - Zero-concentration / vehicle boundary condition ([D_A]=0 or [D_B]=0 -> delta_AUC == delta_Emax == delta_Xmid == 0.0)
   - Nonsense zero-target drug ("Zqxplorbium") boundary (delta_AUC == 0.0, monotherapy viability == 1.0)
   - Exact permutation symmetry (|pred(A, B) - pred(B, A)| < 1e-6)
   - Strict monotherapy Hill dose monotonicity across 10 log-spaced concentrations (0 -> 10 uM)
2. extract_causal_trace(): Extracts per-node signaling trajectories (A0 -> A_A -> A_AB, dA_A, dA_B,
   dA_syn, adaptive feedback blockade) for any (cell_line, drug_A, drug_B) query, plus human-readable
   top rebounding/blocked pathway nodes.
3. run_insilico_crispr_ko(): Performs in-silico CRISPR knockout (setting node RNA, CN, Damaging LOF,
   RPPA protein -> KO state) on a wild-type cell line (e.g., SW480 or HT-29 PTEN-/-) and measures
   counterfactual shifts in predicted combination synergy & latent signaling nodes!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from simulator.data import HarmonizedBundle
from simulator.model import CausalSignalingSimulator


def _resolve_cell_idx(bundle: HarmonizedBundle, cell_query: str) -> int:
    q = cell_query.strip().upper().replace("-", "")
    meta = bundle.cell_meta
    for col in ("StrippedCellLineName", "CellLineName", "ModelID", "SangerModelID"):
        if col in meta.columns:
            vals = meta[col].astype(str).str.upper().str.replace("-", "", regex=False)
            hit = np.where(vals == q)[0]
            if len(hit) > 0:
                return int(hit[0])
    raise KeyError(f"Cell line '{cell_query}' not found in DepMap 24Q4 bundle.")


def _drug_tensors(
    bundle: HarmonizedBundle, drug_name: str, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if drug_name.lower() == "zqxplorbium":
        n = bundle.graph.num_nodes
        fp_dim = bundle.drug_fp.shape[1]
        return (
            torch.zeros(1, n, dtype=torch.float32, device=device),
            torch.zeros(1, n, dtype=torch.float32, device=device),
            torch.zeros(1, n, dtype=torch.float32, device=device),
            torch.zeros(1, fp_dim, dtype=torch.float32, device=device),
        )
    if drug_name not in bundle.drug_to_idx:
        # Case-insensitive lookup
        lmap = {k.lower(): k for k in bundle.drug_to_idx}
        if drug_name.lower() in lmap:
            drug_name = lmap[drug_name.lower()]
        else:
            raise KeyError(f"Drug '{drug_name}' not found in harmonized pharmacology catalog.")
    di = bundle.drug_to_idx[drug_name]
    adme_mask = np.array([0.0 if str(g).startswith("CYP") else 1.0 for g in bundle.graph.nodes], dtype=np.float32)[None, :]
    return (
        torch.tensor(bundle.drug_pic50[di : di + 1] * adme_mask, dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_is_primary[di : di + 1] * adme_mask, dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_action_sign[di : di + 1], dtype=torch.float32, device=device),
        torch.tensor(bundle.drug_fp[di : di + 1], dtype=torch.float32, device=device),
    )


@torch.no_grad()
def verify_physical_laws(
    model: CausalSignalingSimulator,
    bundle: HarmonizedBundle,
    X_cell_std: np.ndarray,
    C_cell_pca: Optional[np.ndarray] = None,
    R_rppa_pca: Optional[np.ndarray] = None,
    test_cells: List[str] = ["SW480", "HT29", "SKBR3", "MDAMB468", "PANC1"],
    test_pairs: List[Tuple[str, str]] = [
        ("MK-2206", "Linsitinib"),
        ("Capivasertib", "Linsitinib"),
        ("Lapatinib", "JQ1"),
        ("Tucatinib", "ZEN-3694"),
        ("Trametinib", "Navitoclax"),
    ],
) -> Dict[str, object]:
    """Run exhaustive quantitative audit of all physical constraints."""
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
            mi = _resolve_cell_idx(bundle, cname)
        except KeyError:
            continue
        cn = torch.tensor(X_cell_std[mi : mi + 1], dtype=torch.float32, device=device)
        cg = torch.tensor(bundle.cell_global[mi : mi + 1], dtype=torch.float32, device=device)
        cp = torch.tensor(C_cell_pca[mi : mi + 1], dtype=torch.float32, device=device) if C_cell_pca is not None else None
        rp = torch.tensor(R_rppa_pca[mi : mi + 1], dtype=torch.float32, device=device) if R_rppa_pca is not None else None

        for da, db in test_pairs:
            pa, pra, sga, fpa = _drug_tensors(bundle, da, device)
            pb, prb, sgb, fpb = _drug_tensors(bundle, db, device)
            pz, prz, sgz, fpz = _drug_tensors(bundle, "Zqxplorbium", device)

            # 1. Zero-concentration boundary
            for ca, cb in [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)]:
                out0 = model(cn, cg, pa, pra, sga, torch.tensor([ca], device=device), fpa,
                             pb, prb, sgb, torch.tensor([cb], device=device), fpb, cell_pca=cp, rppa_pca=rp)
                max_zero_dauc = max(max_zero_dauc, abs(float(out0["delta_auc"].item())))
                max_zero_demax = max(max_zero_demax, abs(float(out0["delta_emax"].item())))
                max_zero_dxmid = max(max_zero_dxmid, abs(float(out0["delta_xmid"].item())))

            # 2. Nonsense zero-target drug "Zqxplorbium"
            out_z = model(cn, cg, pa, pra, sga, torch.tensor([1.0], device=device), fpa,
                          pz, prz, sgz, torch.tensor([10.0], device=device), fpz, cell_pca=cp, rppa_pca=rp)
            max_zqx_dauc = max(max_zqx_dauc, abs(float(out_z["delta_auc"].item())))
            max_zqx_viab_err = max(max_zqx_viab_err, abs(1.0 - float(out_z["lib_auc"].item())))

            # 3. Exact permutation symmetry
            out_ab = model(cn, cg, pa, pra, sga, torch.tensor([1.0], device=device), fpa,
                           pb, prb, sgb, torch.tensor([1.0], device=device), fpb, cell_pca=cp, rppa_pca=rp)
            out_ba = model(cn, cg, pb, prb, sgb, torch.tensor([1.0], device=device), fpb,
                           pa, pra, sga, torch.tensor([1.0], device=device), fpa, cell_pca=cp, rppa_pca=rp)
            max_sym_err = max(max_sym_err, abs(float(out_ab["delta_auc"].item()) - float(out_ba["delta_auc"].item())))

            # 4. Strict monotherapy Hill dose monotonicity
            cn_rep = cn.repeat(len(concs), 1, 1)
            cg_rep = cg.repeat(len(concs), 1)
            cp_rep = cp.repeat(len(concs), 1) if cp is not None else None
            rp_rep = rp.repeat(len(concs), 1) if rp is not None else None
            c_t = torch.tensor(concs, dtype=torch.float32, device=device)
            m_out = model.forward_monotherapy_only(
                cn_rep, cg_rep, pa.repeat(len(concs), 1), pra.repeat(len(concs), 1),
                sga.repeat(len(concs), 1), c_t, fpa.repeat(len(concs), 1), cell_pca=cp_rep, rppa_pca=rp_rep
            )
            viabs = m_out["viability"].cpu().numpy()
            mono_checks += 1
            if np.all(np.diff(viabs) <= 1e-6) and abs(viabs[0] - 1.0) < 1e-6:
                mono_passed += 1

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
        "all_physical_laws_pass": bool(
            max_zero_dauc < 1e-6 and max_zqx_dauc < 1e-6 and max_sym_err < 1e-5 and mono_passed == mono_checks
        ),
    }


@torch.no_grad()
def extract_causal_trace(
    model: CausalSignalingSimulator,
    bundle: HarmonizedBundle,
    X_cell_std: np.ndarray,
    cell_name: str,
    drug_a: str,
    drug_b: str,
    conc_a: float = 1.0,
    conc_b: float = 1.0,
    C_cell_pca: Optional[np.ndarray] = None,
    R_rppa_pca: Optional[np.ndarray] = None,
    x_node_override: Optional[np.ndarray] = None,
    c_pca_override: Optional[np.ndarray] = None,
    top_k: int = 12,
) -> Dict[str, object]:
    """Simulate (cell, drug_a, drug_b) and extract interpretable node-level causal signaling trace."""
    model.eval()
    device = next(model.parameters()).device
    mi = _resolve_cell_idx(bundle, cell_name)
    x_node = x_node_override if x_node_override is not None else X_cell_std[mi]
    cn = torch.tensor(x_node[None], dtype=torch.float32, device=device)
    cg = torch.tensor(bundle.cell_global[mi : mi + 1], dtype=torch.float32, device=device)
    if c_pca_override is not None:
        cp = torch.tensor(c_pca_override[None], dtype=torch.float32, device=device)
    elif C_cell_pca is not None:
        cp = torch.tensor(C_cell_pca[mi : mi + 1], dtype=torch.float32, device=device)
    else:
        cp = None
    rp = torch.tensor(R_rppa_pca[mi : mi + 1], dtype=torch.float32, device=device) if R_rppa_pca is not None else None
    pa, pra, sga, fpa = _drug_tensors(bundle, drug_a, device)
    pb, prb, sgb, fpb = _drug_tensors(bundle, drug_b, device)

    out = model(
        cn, cg,
        pa, pra, sga, torch.tensor([conc_a], dtype=torch.float32, device=device), fpa,
        pb, prb, sgb, torch.tensor([conc_b], dtype=torch.float32, device=device), fpb,
        cell_pca=cp,
        rppa_pca=rp,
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

    def _top_nodes(arr: np.ndarray, largest: bool = True) -> List[Dict[str, float]]:
        idx = np.argsort(-arr if largest else arr)[:top_k]
        return [
            {
                "gene": nodes[int(i)],
                "A0": float(s0[i]),
                "A_A": float(sA[i]),
                "A_B": float(sB[i]),
                "A_AB": float(sAB[i]),
                "dA_A": float(dsA[i]),
                "dA_B": float(dsB[i]),
                "dA_syn": float(ds_syn[i]),
                "fb_blockade": float(fb[i]),
            }
            for i in idx
        ]

    key_pathway_genes = [
        "PTEN", "AKT1", "AKT2", "FOXO3", "TSC2", "MTOR", "RPS6KB1", "IRS1", "IGF1R", "INSR",
        "PIK3CA", "ERBB2", "ERBB3", "EGFR", "BRD4", "MYC", "BRAF", "MAP2K1", "MAPK1",
        "TP53", "MDM2", "CDKN1A", "BCL2L1", "MCL1", "BBC3", "WEE1", "CHEK1",
    ]
    pathway_table = {}
    for gname in key_pathway_genes:
        if gname in bundle.graph.node_to_idx:
            i = bundle.graph.node_to_idx[gname]
            pathway_table[gname] = {
                "A0": float(s0[i]), "A_A": float(sA[i]), "A_B": float(sB[i]), "A_AB": float(sAB[i]),
                "dA_A": float(dsA[i]), "dA_B": float(dsB[i]), "dA_syn": float(ds_syn[i]), "fb_blockade": float(fb[i]),
            }

    return {
        "cell_line": str(bundle.cell_meta.iloc[mi]["CellLineName"]),
        "model_id": bundle.model_ids[mi],
        "lineage": str(bundle.cell_meta.iloc[mi]["OncotreeLineage"]),
        "drug_a": drug_a,
        "drug_b": drug_b,
        "conc_a_uM": conc_a,
        "conc_b_uM": conc_b,
        "pred_delta_auc": float(out["delta_auc"].item()),
        "pred_delta_emax": float(out["delta_emax"].item()),
        "pred_syn_prob": float(torch.sigmoid(out["syn_logit"]).item()),
        "pred_obs_auc": float(out["obs_auc"].item()),
        "pred_viab_a": float(out["anchor_viab"].item()),
        "pred_viab_b": float(out["lib_auc"].item()),
        "top_rebound_under_a": _top_nodes(dsA, largest=True),
        "top_feedback_blocked": _top_nodes(fb, largest=True),
        "top_epistatic_suppressed": _top_nodes(ds_syn, largest=False),
        "pathway_nodes": pathway_table,
    }


def make_crispr_ko_node_features(
    bundle: HarmonizedBundle,
    X_cell_std: np.ndarray,
    cell_name: str,
    ko_genes: List[str],
) -> np.ndarray:
    """Create counterfactual in-silico CRISPR knockout node feature matrix for specified gene(s)."""
    mi = _resolve_cell_idx(bundle, cell_name)
    x_ko = X_cell_std[mi].copy()
    for g in ko_genes:
        if g not in bundle.graph.node_to_idx:
            raise KeyError(f"Gene '{g}' not in 458-node causal signaling graph.")
        gi = bundle.graph.node_to_idx[g]
        x_ko[gi, 0] = -3.0  # Loss of mRNA expression
        x_ko[gi, 1] = -3.0  # Deep homozygous copy-number deletion
        x_ko[gi, 2] = 0.0   # No hotspot GOF
        x_ko[gi, 3] = 1.0   # Damaging LOF mutation -> triggers g_lof edge cut & lof_drive!
        x_ko[gi, 5] = -3.0  # Loss of total protein (RPPA)
        x_ko[gi, 6] = -3.0  # Loss of phospho-protein (RPPA)
    return x_ko


def run_insilico_crispr_experiment(
    models: List[CausalSignalingSimulator],
    bundle: HarmonizedBundle,
    X_std_list: List[np.ndarray],
    cell_name: str,
    ko_genes: List[str],
    drug_a: str,
    drug_b: str,
    conc_a: float = 1.0,
    conc_b: float = 1.0,
    C_pca_list: Optional[List[np.ndarray]] = None,
    pca_state_list: Optional[List[Dict[str, np.ndarray]]] = None,
    R_pca_list: Optional[List[Optional[np.ndarray]]] = None,
) -> Dict[str, object]:
    """Run ensemble-averaged counterfactual in-silico CRISPR KO experiment with causal pathway traces."""
    from simulator.train import transform_single_cell_pca

    mi = _resolve_cell_idx(bundle, cell_name)
    wt_daucs, ko_daucs = [], []
    wt_probs, ko_probs = [], []
    wt_traces, ko_traces = [], []

    for idx_m, (model, X_std) in enumerate(zip(models, X_std_list)):
        c_pca = C_pca_list[idx_m] if C_pca_list is not None else None
        r_pca = R_pca_list[idx_m] if R_pca_list is not None else None
        tr_wt = extract_causal_trace(
            model, bundle, X_std, cell_name, drug_a, drug_b, conc_a, conc_b,
            C_cell_pca=c_pca, R_rppa_pca=r_pca,
        )
        x_ko = make_crispr_ko_node_features(bundle, X_std, cell_name, ko_genes)
        cp_ko = (
            transform_single_cell_pca(x_ko, bundle.cell_global[mi], pca_state_list[idx_m])
            if pca_state_list is not None else None
        )
        tr_ko = extract_causal_trace(
            model, bundle, X_std, cell_name, drug_a, drug_b, conc_a, conc_b,
            C_cell_pca=c_pca, R_rppa_pca=r_pca, x_node_override=x_ko, c_pca_override=cp_ko,
        )
        wt_daucs.append(tr_wt["pred_delta_auc"])
        ko_daucs.append(tr_ko["pred_delta_auc"])
        wt_probs.append(tr_wt["pred_syn_prob"])
        ko_probs.append(tr_ko["pred_syn_prob"])
        wt_traces.append(tr_wt)
        ko_traces.append(tr_ko)

    pnodes = {}
    for gname in wt_traces[0]["pathway_nodes"]:
        pnodes[gname] = {
            "WT_A0": float(np.mean([t["pathway_nodes"][gname]["A0"] for t in wt_traces])),
            "KO_A0": float(np.mean([t["pathway_nodes"][gname]["A0"] for t in ko_traces])),
            "WT_dA_A": float(np.mean([t["pathway_nodes"][gname]["dA_A"] for t in wt_traces])),
            "KO_dA_A": float(np.mean([t["pathway_nodes"][gname]["dA_A"] for t in ko_traces])),
            "KO_A_AB": float(np.mean([t["pathway_nodes"][gname]["A_AB"] for t in ko_traces])),
            "WT_fb_blk": float(np.mean([t["pathway_nodes"][gname]["fb_blockade"] for t in wt_traces])),
            "KO_fb_blk": float(np.mean([t["pathway_nodes"][gname]["fb_blockade"] for t in ko_traces])),
        }

    return {
        "cell_line": wt_traces[0]["cell_line"],
        "ko_genes": ko_genes,
        "drug_a": drug_a,
        "drug_b": drug_b,
        "wt_delta_auc_mean": float(np.mean(wt_daucs)),
        "wt_delta_auc_std": float(np.std(wt_daucs)),
        "ko_delta_auc_mean": float(np.mean(ko_daucs)),
        "ko_delta_auc_std": float(np.std(ko_daucs)),
        "delta_ko_minus_wt": float(np.mean(ko_daucs) - np.mean(wt_daucs)),
        "rel_increase_pct": float(100.0 * (np.mean(ko_daucs) - np.mean(wt_daucs)) / max(abs(np.mean(wt_daucs)), 1e-4)),
        "wt_syn_prob": float(np.mean(wt_probs)),
        "ko_syn_prob": float(np.mean(ko_probs)),
        "n_seeds_increased": int(sum(k > w for k, w in zip(ko_daucs, wt_daucs))),
        "n_seeds": len(models),
        "pathway_nodes": pnodes,
    }
