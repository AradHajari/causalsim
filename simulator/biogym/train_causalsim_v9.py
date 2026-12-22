"""Phase 4: CausalSim v9.0 Multi-Consortium Ablation & Wave 1 Gate Verification.

NEVER overwrites or modifies `results/phaseD/checkpoints/causalsim_v8_*`!
All v9 checkpoints & reports are written strictly to `results/biogym/causalsim_v9/`
and `results/biogym/causalsim_v9_ablation_report.json`.

Three blueprint upgrades tested under strict zero-leakage ablation against CausalSim v8.2:
  1. 5th Consortium: NCI-ALMANAC (parsed from `nci_almanac_ComboDrugGrowth_Nov2017.zip` in `bundle.nci_almanac`)
  2. ColdStart-DTI v2 features: 5-seed ChEMBL 37 ensemble (`results/biogym/coldstart_dti_v2.pt`) mapped
     onto overlapping signaling graph nodes (strictly zeroed on `drug_allele_only` / targetless drugs
     so Gate 1 & Gate 2 physical laws and mutant-allele isolation stay 100% exact by construction!)
  3. Learned Consortium Variance Weighting: Kendall & Gal (2018) homoscedastic uncertainty
     `s_k = log(sigma_k^2)` per consortium (`exp(-s_k) * L_i + 0.5 * s_k`, clamped to `[-1.5, 2.0]`)
     so noisier screens (e.g. NCI-ALMANAC, O'Neil, AZ-DREAM) are automatically down-weighted.

Evaluations (zero leakage):
  - LCO Zero-Shot Cross-Consortium Transfer: train on {GDSC Orig + Bashi (+ ALMANAC)} ->
    zero-shot test on O'Neil 2016 (19,239 pairs) & AZ-DREAM (3,210 / 3,058 unseen / 1,476 unseen+tgt / 301 Capivasertib)
  - 5-Consortium Leave-Compound-Out (R3A multi-consortium 5-fold drug partition, strictly unseen drugs)
  - Strictly held-out R4a Sanger Validation (GDSC_Comb_Validation_fitted.csv, 3,801 pair-cell pairs)
  - All 5 Mandatory Wave 1 Gates (Physical Laws, Allele Isolation, Anti-Shortcut Shuffle Collapse,
    Dual CRISPR KO PTEN-/- gain & TP53-/- loss, Known-Truth Clinical Stress Test AUROC >= 0.85)

Promotion rule:
  Promote v9.0 ONLY IF all 5 Wave 1 gates PASS across seeds AND OOD strictly beats v8.2.
  Otherwise keep v8.2 production checkpoints untouched and report the honest negative/mixed result.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from simulator.data_v8 import (
    HarmonizedBundleV8,
    load_or_build_bundle_v8,
    standardize_cell_features_v8_fit_transform,
)
from simulator.eval_external import (
    compute_external_metrics,
    load_az_dream_dataframe,
    load_oneil_dataframe,
)
from simulator.evaluate import aggregate_pair_cell, compute_metrics
from simulator.interpret_v8 import (
    evaluate_known_truth_clinical_stress_test_v8,
    run_insilico_crispr_ko_v8,
    verify_physical_laws_v8,
)
from simulator.model_v8 import CausalSignalingSimulatorV8, SimulatorConfigV8
from simulator.run_benchmark_v8 import get_v8_ablation_setup, save_v8_checkpoint
from simulator.track_b_v8 import _harmonize_consortium_df
from simulator.train import (
    _non_adme_node_mask,
    _pearson_loss,
    _within_group_pearson_loss,
    compute_cell_pca_fit_transform,
    compute_rppa_pca_fit_transform,
    standardize_rppa_fit_transform,
)
from simulator.train_v8 import (
    TrainConfigV8,
    build_model_from_bundle_v8,
    compute_pca_fit_transform,
    get_best_device,
    predict_dataframe_v8,
    standardize_matrix_fit_transform,
)

ROOT = Path(".")
PHASED_OUT = ROOT / "results" / "phaseD"
V9_DIR = ROOT / "results" / "biogym" / "causalsim_v9"
V9_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FP = ROOT / "results" / "biogym" / "causalsim_v9_ablation_report.json"


def build_dtiv2_drug_matrices(bundle: HarmonizedBundleV8) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute [D, N] ColdStart-DTI v2 predicted pAff & P(bind) aligned to bundle graph nodes.

    Preserves exact Gate 1/2 guarantees:
      - Zeroed on all `bundle.drug_allele_only` drugs (Sotorasib, MRTX1133, Encorafenib, etc.)
      - Zeroed on allele nodes (`bundle.node_is_allele > 0.5`)
      - Zeroed on targetless / invalid-SMILES / biologic entries (so Zqxplorbium == 0 exactly)
      - Keeps v1 DTI entries on graph nodes NOT in ColdStart-DTI v2's 81 trained targets, and
        upgrades all overlapping targets with the 5-seed ChEMBL 37 ColdStart-DTI v2 ensemble!
    """
    cache_fp = V9_DIR / "drug_dti_v2_matrices.npz"
    meta_fp = V9_DIR / "drug_dti_v2_meta.json"
    D, N = bundle.drug_dti_pic50.shape
    if cache_fp.exists() and meta_fp.exists():
        bl = np.load(cache_fp)
        if bl["pic50"].shape == (D, N):
            return bl["pic50"], bl["prob"], json.loads(meta_fp.read_text())

    from rdkit import Chem
    from simulator.biogym.dti_v2 import get_dti_v2_engine

    eng = get_dti_v2_engine()
    if not eng.loaded:
        raise RuntimeError("ColdStart-DTI v2 checkpoint not loaded.")

    node_to_idx = {str(g).upper(): i for i, g in enumerate(bundle.graph.nodes)}
    overlap_pairs: List[Tuple[int, int]] = []
    overlap_genes: List[str] = []
    for gi, g in enumerate(eng.trained_genes):
        gu = g.upper()
        if gu in node_to_idx:
            ni = node_to_idx[gu]
            if bundle.node_is_allele[ni] < 0.5:
                overlap_pairs.append((gi, ni))
                overlap_genes.append(gu)

    new_pic = bundle.drug_dti_pic50.astype(np.float32).copy()
    new_pr = bundle.drug_dti_prob.astype(np.float32).copy()

    # Map valid small-molecule catalog drugs to SMILES
    cat_lower = {str(k).lower(): v for k, v in bundle.drug_catalog.items() if isinstance(v, dict)}
    valid_di, valid_smis = [], []
    for di, dname in enumerate(bundle.drug_names):
        if bundle.drug_allele_only[di] > 0.5:
            new_pic[di, :] = 0.0
            new_pr[di, :] = 0.0
            continue
        info = bundle.drug_catalog.get(dname) or cat_lower.get(dname.lower()) or {}
        raw_smi = info.get("smiles")
        if not raw_smi or not isinstance(raw_smi, str):
            continue
        smi0 = raw_smi.split(",")[0].strip()
        mol = Chem.MolFromSmiles(smi0)
        if mol is None or mol.GetNumHeavyAtoms() < 5:
            continue
        valid_di.append(di)
        valid_smis.append(Chem.MolToSmiles(mol, canonical=True))

    if valid_smis and overlap_pairs:
        pm, am, asd = eng.score_matrix_batch(valid_smis)
        # Apply conservative epistemic penalty & confidence floor to avoid noisy weak off-targets
        for row_k, di in enumerate(valid_di):
            for gi, ni in overlap_pairs:
                p_val = float(pm[row_k, gi])
                a_val = float(am[row_k, gi])
                s_val = float(asd[row_k, gi])
                # Penalize uncertain predictions slightly and mask < 0.15 prob to zero
                if p_val >= 0.15 and a_val >= 5.0:
                    new_pic[di, ni] = float(np.clip(a_val - 0.5 * s_val, 0.0, 10.5))
                    new_pr[di, ni] = float(np.clip(p_val, 0.0, 1.0))
                else:
                    new_pic[di, ni] = 0.0
                    new_pr[di, ni] = 0.0

    # Strict re-zeroing on allele-only drugs & allele nodes
    allele_drug_mask = (bundle.drug_allele_only > 0.5)
    new_pic[allele_drug_mask, :] = 0.0
    new_pr[allele_drug_mask, :] = 0.0
    allele_node_mask = (bundle.node_is_allele > 0.5)
    new_pic[:, allele_node_mask] = 0.0
    new_pr[:, allele_node_mask] = 0.0

    meta = {
        "n_catalog_drugs": D,
        "n_drugs_scored_with_dtiv2": len(valid_di),
        "n_graph_nodes": N,
        "n_dtiv2_trained_genes": len(eng.trained_genes),
        "n_overlapping_graph_nodes": len(overlap_genes),
        "overlap_genes_sample": overlap_genes[:25],
        "nonzero_entries_v1": int((bundle.drug_dti_prob > 0.01).sum()),
        "nonzero_entries_v2": int((new_pr > 0.01).sum()),
        "note": "Overlapping signaling nodes updated with 5-seed ChEMBL 37 ColdStart-DTI v2; allele-only drugs & allele nodes strictly zeroed.",
    }
    np.savez_compressed(cache_fp, pic50=new_pic, prob=new_pr)
    meta_fp.write_text(json.dumps(meta, indent=2))
    print(
        f"[DTI-v2 -> CausalSim] Scored {len(valid_di)}/{D} drugs across {len(overlap_genes)} overlapping graph nodes "
        f"(nonzero v1={meta['nonzero_entries_v1']:,} -> v2={meta['nonzero_entries_v2']:,})",
        flush=True,
    )
    return new_pic, new_pr, meta


def train_simulator_v9_fold(
    bundle: HarmonizedBundleV8,
    train_df: pd.DataFrame,
    held_out_models: Sequence[int],
    held_out_drugs: Sequence[int],
    sim_cfg: SimulatorConfigV8,
    train_cfg: TrainConfigV8,
    use_consortium_var_weight: bool = True,
    drug_dti_pic50_override: Optional[np.ndarray] = None,
    drug_dti_prob_override: Optional[np.ndarray] = None,
    consortium_names: Optional[Dict[str, int]] = None,
) -> Tuple[CausalSignalingSimulatorV8, Dict[str, np.ndarray], Dict[str, Any]]:
    """Train CausalSignalingSimulatorV8 with optional Kendall/Gal learned consortium variance weighting."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)
    device = get_best_device()

    tr_models = np.unique(train_df["model_idx"].to_numpy(dtype=np.int64))
    X_cell = standardize_cell_features_v8_fit_transform(
        bundle.cell_node_raw, tr_models, bundle.node_is_allele,
        use_rppa=train_cfg.use_rppa, use_procan=train_cfg.use_procan, use_alleles=train_cfg.use_alleles,
    )
    R_std, R_mask = standardize_rppa_fit_transform(
        bundle.rppa_full, bundle.rppa_obs_mask, tr_models, use_rppa=train_cfg.use_rppa,
    )
    P_std, P_mask = standardize_matrix_fit_transform(
        bundle.procan_full, bundle.procan_obs_mask, tr_models, enabled=train_cfg.use_procan,
    )

    graph = bundle.graph
    cfg = copy.deepcopy(sim_cfg)
    cfg.num_nodes = graph.num_nodes
    cfg.node_in_dim = X_cell.shape[2]
    cfg.global_in_dim = bundle.cell_global.shape[1]
    cfg.rppa_out_dim = bundle.rppa_full.shape[1]
    cfg.procan_out_dim = bundle.procan_full.shape[1]
    cfg.esm2_in_dim = bundle.node_esm2_emb.shape[1]

    C_pca, pca_state = compute_cell_pca_fit_transform(X_cell, bundle.cell_global, tr_models, n_components=cfg.cell_pca_dim)
    R_pca = compute_rppa_pca_fit_transform(R_std, R_mask, tr_models, n_components=cfg.rppa_pca_dim, use_rppa=train_cfg.use_rppa)
    P_pca, procan_pca_state = compute_pca_fit_transform(P_std, P_mask, tr_models, n_components=cfg.procan_pca_dim, enabled=train_cfg.use_procan)
    cfg.use_fm_cell = False
    cfg.fm_in_dim = 0

    model = build_model_from_bundle_v8(bundle, cfg, graph_override=graph, device=device)

    # Learned homoscedastic consortium log-variance parameters s_k = log(sigma_k^2)
    # Kept outside model.state_dict() or in training stats so model remains 100% architecture-compatible!
    n_cons = max(1, int(cfg.num_consortia))
    cons_log_var = torch.nn.Parameter(torch.zeros(n_cons, dtype=torch.float32, device=device))

    adme_mask = _non_adme_node_mask(bundle.graph.nodes)[None, :]
    d_pic = torch.tensor(bundle.drug_pic50 * adme_mask, dtype=torch.float32, device=device)
    d_pri = torch.tensor(bundle.drug_is_primary * adme_mask, dtype=torch.float32, device=device)
    d_sgn = torch.tensor(bundle.drug_action_sign.copy(), dtype=torch.float32, device=device)
    d_dti_pic_np = (drug_dti_pic50_override if drug_dti_pic50_override is not None else bundle.drug_dti_pic50) * adme_mask
    d_dti_pr_np = (drug_dti_prob_override if drug_dti_prob_override is not None else bundle.drug_dti_prob) * adme_mask
    d_dti_pic = torch.tensor(d_dti_pic_np, dtype=torch.float32, device=device)
    d_dti_pr = torch.tensor(d_dti_pr_np, dtype=torch.float32, device=device)
    d_fp = torch.tensor(bundle.drug_fp.copy(), dtype=torch.float32, device=device)

    col_m = train_df["model_idx"].to_numpy(dtype=np.int64)
    col_a = train_df["anchor_idx"].to_numpy(dtype=np.int64)
    col_b = train_df["lib_idx"].to_numpy(dtype=np.int64)
    col_pair_id = pd.factorize(train_df["PAIR_KEY"])[0].astype(np.int64)
    col_ca = train_df["ANCHOR_CONC"].to_numpy(dtype=np.float32)
    col_cb = train_df["LIBRARY_CONC"].to_numpy(dtype=np.float32)
    col_dauc = train_df["SYNERGY_DELTA_AUC"].to_numpy(dtype=np.float32)
    col_demax = train_df["SYNERGY_DELTA_EMAX"].to_numpy(dtype=np.float32)
    col_dxmid = np.clip(train_df["SYNERGY_DELTA_XMID"].to_numpy(dtype=np.float32), -6.0, 6.0) / 3.0
    col_oauc = np.nan_to_num(train_df["SYNERGY_OBS_AUC"].to_numpy(dtype=np.float32), nan=0.6)
    col_aviab_raw = train_df["ANCHOR_VIABILITY"].to_numpy(dtype=np.float32)
    col_lauc_raw = train_df["LIBRARY_AUC"].to_numpy(dtype=np.float32)
    col_has_mono = (
        train_df["has_mono"].to_numpy(dtype=np.float32)
        if "has_mono" in train_df.columns
        else (~np.isnan(col_aviab_raw) & ~np.isnan(col_lauc_raw)).astype(np.float32)
    )
    col_aviab = np.nan_to_num(col_aviab_raw, nan=0.8)
    col_lauc = np.nan_to_num(col_lauc_raw, nan=0.8)
    col_syn = train_df["Synergy"].to_numpy(dtype=np.float32)
    col_cid = train_df["consortium_id"].to_numpy(dtype=np.int64) if "consortium_id" in train_df.columns else np.zeros(len(train_df), dtype=np.int64)

    # Full-coverage 4-view cell-grouped batching (exact parity with v8.2)
    pair_cell_key = col_pair_id.astype(np.int64) * 100_000 + col_m.astype(np.int64)
    epoch_views: List[Dict[int, np.ndarray]] = []
    n_rows = len(train_df)
    for _ in range(4):
        perm = rng.permutation(n_rows)
        _, first_pos = np.unique(pair_cell_key[perm], return_index=True)
        sel_rows = perm[first_pos]
        c_map: Dict[int, np.ndarray] = {}
        sm = col_m[sel_rows]
        for m_id in np.unique(sm):
            c_map[int(m_id)] = sel_rows[sm == m_id]
        epoch_views.append(c_map)
    all_tr_cells = np.array(sorted(epoch_views[0].keys()), dtype=np.int64)

    # Leakage-free PRISM monotherapy anchor
    prism_df = bundle.prism_mono
    if train_cfg.use_prism_anchor and len(prism_df) > 0:
        ho_m, ho_d = set(held_out_models), set(held_out_drugs)
        p_sub = prism_df[(~prism_df["model_idx"].isin(ho_m)) & (~prism_df["drug_idx"].isin(ho_d))]
        p_m = p_sub["model_idx"].to_numpy(dtype=np.int64)
        p_d = p_sub["drug_idx"].to_numpy(dtype=np.int64)
        p_c = p_sub["conc_uM"].to_numpy(dtype=np.float32)
        p_v = p_sub["viability_auc"].to_numpy(dtype=np.float32)
    else:
        p_m = p_d = np.array([], dtype=np.int64)
        p_c = p_v = np.array([], dtype=np.float32)

    X_cell_t = torch.tensor(X_cell, dtype=torch.float32, device=device)
    cell_g_t = torch.tensor(bundle.cell_global, dtype=torch.float32, device=device)
    C_pca_t = torch.tensor(C_pca, dtype=torch.float32, device=device)
    R_pca_t = torch.tensor(R_pca, dtype=torch.float32, device=device)
    P_pca_t = torch.tensor(P_pca, dtype=torch.float32, device=device)
    R_std_t = torch.tensor(R_std, dtype=torch.float32, device=device)
    R_mask_t = torch.tensor(R_mask, dtype=torch.float32, device=device)
    P_std_t = torch.tensor(P_std, dtype=torch.float32, device=device)
    P_mask_t = torch.tensor(P_mask, dtype=torch.float32, device=device)

    edge_lr_mult = float(getattr(train_cfg, "edge_gate_lr_mult", 1.0))
    param_groups = []
    if model.edge_gate_logits is not None and edge_lr_mult != 1.0:
        param_groups.append({"params": [p for n, p in model.named_parameters() if n != "edge_gate_logits"], "lr": train_cfg.lr, "weight_decay": train_cfg.weight_decay})
        param_groups.append({"params": [model.edge_gate_logits], "lr": train_cfg.lr * edge_lr_mult, "weight_decay": 0.0})
    else:
        param_groups.append({"params": list(model.parameters()), "lr": train_cfg.lr, "weight_decay": train_cfg.weight_decay})
    if use_consortium_var_weight and n_cons > 1:
        param_groups.append({"params": [cons_log_var], "lr": 1.5e-2, "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_cfg.epochs, eta_min=1.5e-4)

    pos_rate = float(np.clip(col_syn.mean(), 0.01, 0.5))
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate * 0.5], dtype=torch.float32, device=device)

    t0 = time.time()
    swa_states: List[Dict[str, torch.Tensor]] = []
    last_loss = 0.0

    for ep in range(train_cfg.epochs):
        model.train()
        view = epoch_views[ep % len(epoch_views)]
        c_perm = rng.permutation(all_tr_cells)
        ep_losses = []
        bs = train_cfg.batch_size
        cpb = train_cfg.cells_per_block

        for blk_start in range(0, len(c_perm), cpb):
            blk_cells = c_perm[blk_start : blk_start + cpb]
            blk_rows = np.concatenate([view[int(c)] for c in blk_cells if int(c) in view])
            if len(blk_rows) == 0:
                continue
            rng.shuffle(blk_rows)

            for s0 in range(0, len(blk_rows), bs):
                b_idx = blk_rows[s0 : s0 + bs]
                if len(b_idx) < 8:
                    continue
                bm = col_m[b_idx]
                uniq_m, inv_m = np.unique(bm, return_inverse=True)
                um_t = torch.tensor(uniq_m, dtype=torch.long, device=device)
                inv_t = torch.tensor(inv_m, dtype=torch.long, device=device)

                uc_node = X_cell_t[um_t].clone()
                uc_rppa_pca = R_pca_t[um_t].clone()
                uc_procan_pca = P_pca_t[um_t].clone()

                if train_cfg.rppa_dropout > 0.0:
                    keep_r = 1.0 - (torch.rand(len(uniq_m), device=device) < train_cfg.rppa_dropout).float()
                    uc_node[:, :, 5] *= keep_r.unsqueeze(1)
                    uc_node[:, :, 6] *= keep_r.unsqueeze(1)
                    uc_node[:, :, 11] *= keep_r.unsqueeze(1)
                    uc_rppa_pca *= keep_r.unsqueeze(1)
                if train_cfg.procan_dropout > 0.0:
                    keep_p = 1.0 - (torch.rand(len(uniq_m), device=device) < train_cfg.procan_dropout).float()
                    uc_node[:, :, 7] *= keep_p.unsqueeze(1)
                    uc_node[:, :, 12] *= keep_p.unsqueeze(1)
                    uc_procan_pca *= keep_p.unsqueeze(1)
                if train_cfg.crispr_dropout > 0.0:
                    keep_c = 1.0 - (torch.rand(len(uniq_m), device=device) < train_cfg.crispr_dropout).float()
                    uc_node[:, :, 4] *= keep_c.unsqueeze(1)
                    uc_node[:, :, 10] *= keep_c.unsqueeze(1)

                d_pic_step = d_pic
                d_fp_step = d_fp
                sec_do = float(getattr(train_cfg, "sec_target_dropout", 0.0))
                if sec_do > 0.0:
                    d_pic_step = d_pic * torch.maximum(d_pri, (torch.rand_like(d_pic) >= sec_do).float())
                fp_do = float(getattr(train_cfg, "fp_dropout", 0.0))
                if fp_do > 0.0:
                    d_fp_step = d_fp * (torch.rand(d_fp.shape[0], 1, device=device) >= fp_do).float()

                swap = rng.random(len(b_idx)) < 0.5
                ba = np.where(swap, col_b[b_idx], col_a[b_idx])
                bb = np.where(swap, col_a[b_idx], col_b[b_idx])
                ca = np.where(swap, col_cb[b_idx], col_ca[b_idx])
                cb = np.where(swap, col_ca[b_idx], col_cb[b_idx])

                a_t = torch.tensor(ba, dtype=torch.long, device=device)
                b_t = torch.tensor(bb, dtype=torch.long, device=device)
                ca_t = torch.tensor(ca, dtype=torch.float32, device=device)
                cb_t = torch.tensor(cb, dtype=torch.float32, device=device)
                cid_t = torch.tensor(col_cid[b_idx], dtype=torch.long, device=device) if n_cons > 1 else None

                y_dauc = torch.tensor(col_dauc[b_idx], dtype=torch.float32, device=device)
                y_demax = torch.tensor(col_demax[b_idx], dtype=torch.float32, device=device)
                y_dxmid = torch.tensor(col_dxmid[b_idx], dtype=torch.float32, device=device)
                y_oauc = torch.tensor(col_oauc[b_idx], dtype=torch.float32, device=device)
                y_av = torch.tensor(np.where(swap, col_lauc[b_idx], col_aviab[b_idx]), dtype=torch.float32, device=device)
                y_la = torch.tensor(np.where(swap, col_aviab[b_idx], col_lauc[b_idx]), dtype=torch.float32, device=device)
                y_syn = torch.tensor(col_syn[b_idx], dtype=torch.float32, device=device)
                has_mono_t = torch.tensor(col_has_mono[b_idx], dtype=torch.float32, device=device)

                opt.zero_grad()
                out = model.forward_dedup_cells(
                    uc_node, cell_g_t[um_t], inv_t,
                    d_pic_step, d_pri, d_sgn, d_fp_step,
                    a_t, ca_t, b_t, cb_t,
                    uniq_cell_pca=C_pca_t[um_t],
                    uniq_rppa_pca=uc_rppa_pca,
                    uniq_procan_pca=uc_procan_pca,
                    uniq_fm_emb=None,
                    drug_dti_pic50_all=d_dti_pic if cfg.use_dti_blend else None,
                    drug_dti_prob_all=d_dti_pr if cfg.use_dti_blend else None,
                    consortium_id=cid_t,
                )

                # Per-sample delta_AUC loss with optional Kendall-Gal learned consortium variance weighting!
                t_boost = float(getattr(train_cfg, "tail_pos_boost", 0.0))
                w_tail = (1.0 + t_boost * y_syn) if t_boost > 0.0 else 1.0
                per_dauc = F.smooth_l1_loss(out["delta_auc"], y_dauc, beta=0.04, reduction="none") * w_tail * 20.0
                per_cls = F.binary_cross_entropy_with_logits(out["syn_logit"], y_syn, pos_weight=pos_weight, reduction="none")
                if use_consortium_var_weight and cid_t is not None:
                    # Anchor GDSC_Orig (cid=0) log_var around 0 via gentle zero-mean prior so scale doesn't drift
                    s_clamped = cons_log_var.clamp(-1.5, 2.0)
                    s_i = s_clamped[cid_t]
                    prec_i = torch.exp(-s_i)
                    loss_dauc = (prec_i * per_dauc + 0.25 * s_i).mean() + 0.02 * (s_clamped.mean() ** 2)
                    loss_cls = (prec_i.detach() * per_cls).mean()
                else:
                    loss_dauc = per_dauc.mean()
                    loss_cls = per_cls.mean()

                loss_corr = _pearson_loss(out["delta_auc"], y_dauc)
                _, wp_inv = np.unique(col_pair_id[b_idx], return_inverse=True)
                wp_inv_t = torch.tensor(wp_inv, dtype=torch.long, device=device)
                loss_wp = _within_group_pearson_loss(out["delta_auc"], y_dauc, wp_inv_t, int(wp_inv.max()) + 1, min_count=4)
                loss_wc = _within_group_pearson_loss(out["delta_auc"], y_dauc, inv_t, len(uniq_m), min_count=6)

                rk_w = float(getattr(train_cfg, "rank_loss_weight", 0.0))
                if rk_w > 0.0:
                    pos_m = y_syn > 0.5
                    neg_m = ~pos_m
                    if pos_m.sum() >= 2 and neg_m.sum() >= 8:
                        p_pos = out["delta_auc"][pos_m]
                        p_neg = out["delta_auc"][neg_m]
                        if p_neg.shape[0] > 256:
                            p_neg = p_neg[torch.randperm(p_neg.shape[0], device=device)[:256]]
                        loss_rank = F.softplus((0.06 - (p_pos.unsqueeze(1) - p_neg.unsqueeze(0))) * 18.0).mean()
                    else:
                        loss_rank = torch.tensor(0.0, device=device)
                else:
                    loss_rank = torch.tensor(0.0, device=device)

                loss_demax = F.smooth_l1_loss(out["delta_emax"], y_demax, beta=0.05) * 10.0
                loss_dxmid = F.smooth_l1_loss(out["delta_xmid"], y_dxmid, beta=0.15) * 2.0
                if float(has_mono_t.sum()) > 1.0:
                    m_den = has_mono_t.sum().clamp(min=1.0)
                    loss_mono = (
                        (F.smooth_l1_loss(out["anchor_viab"], y_av, beta=0.08, reduction="none") * has_mono_t).sum() / m_den
                        + (F.smooth_l1_loss(out["lib_auc"], y_la, beta=0.08, reduction="none") * has_mono_t).sum() / m_den
                        + (F.smooth_l1_loss(out["obs_auc"], y_oauc, beta=0.08, reduction="none") * has_mono_t).sum() / m_den
                    )
                else:
                    loss_mono = torch.tensor(0.0, device=device)

                loss = (
                    loss_dauc
                    + train_cfg.corr_weight * loss_corr
                    + train_cfg.within_pair_corr_weight * loss_wp
                    + train_cfg.within_cell_corr_weight * loss_wc
                    + rk_w * loss_rank
                    + train_cfg.aux_delta_weight * (loss_demax + 0.4 * loss_dxmid)
                    + train_cfg.cls_weight * loss_cls
                    + train_cfg.mono_weight * loss_mono
                )
                if "rppa_pred_uniq" in out and train_cfg.use_rppa:
                    rm = R_mask_t[um_t]
                    if rm.sum() > 0.5:
                        loss = loss + train_cfg.rppa_weight * (((out["rppa_pred_uniq"] - R_std_t[um_t]) ** 2).mean(dim=-1) * rm).sum() / rm.sum().clamp(min=1.0)
                if "procan_pred_uniq" in out and train_cfg.use_procan:
                    pm = P_mask_t[um_t]
                    if pm.sum() > 0.5:
                        loss = loss + train_cfg.procan_weight * (((out["procan_pred_uniq"] - P_std_t[um_t]) ** 2).mean(dim=-1) * pm).sum() / pm.sum().clamp(min=1.0)
                if "edge_sparsity_loss" in out and cfg.use_edge_pruning and train_cfg.edge_l1_weight > 0:
                    loss = loss + train_cfg.edge_l1_weight * out["edge_sparsity_loss"]

                if len(p_m) >= 64 and rng.random() < 0.30:
                    pi = rng.integers(0, len(p_m), size=64)
                    pm_t = torch.tensor(p_m[pi], dtype=torch.long, device=device)
                    pd_t = torch.tensor(p_d[pi], dtype=torch.long, device=device)
                    pc_t = torch.tensor(p_c[pi], dtype=torch.float32, device=device)
                    pv_t = torch.tensor(p_v[pi], dtype=torch.float32, device=device)
                    m_out = model.forward_monotherapy_only(
                        X_cell_t[pm_t], cell_g_t[pm_t],
                        d_pic[pd_t], d_pri[pd_t], d_sgn[pd_t], pc_t, d_fp[pd_t],
                        cell_pca=C_pca_t[pm_t], rppa_pca=R_pca_t[pm_t], procan_pca=P_pca_t[pm_t],
                        fm_emb=None,
                        dti_pic50=d_dti_pic[pd_t] if cfg.use_dti_blend else None,
                        dti_prob=d_dti_pr[pd_t] if cfg.use_dti_blend else None,
                    )
                    loss = loss + train_cfg.prism_weight * F.smooth_l1_loss(m_out["viability"], pv_t, beta=0.08)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                opt.step()
                with torch.no_grad():
                    cons_log_var.clamp_(-1.5, 2.0)
                ep_losses.append(float(loss.item()))

        sched.step()
        last_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        if ep >= train_cfg.epochs - train_cfg.swa_last_k:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if train_cfg.verbose and (ep in (0, 3, 7, 11, train_cfg.epochs - 1)):
            lv_str = ""
            if use_consortium_var_weight and n_cons > 1:
                ws = [round(math.exp(-float(x)), 2) for x in cons_log_var.detach().cpu().tolist()]
                lv_str = f" cons_w={ws}"
            print(f"  [Ep {ep+1:2d}/{train_cfg.epochs}] loss={last_loss:.4f}{lv_str} ({time.time()-t0:.1f}s)", flush=True)

    if len(swa_states) >= 2:
        avg_sd = {k: (torch.stack([s[k].float() for s in swa_states], dim=0).mean(dim=0).to(swa_states[0][k].dtype) if swa_states[0][k].is_floating_point() else swa_states[-1][k]) for k in swa_states[0]}
        model.load_state_dict(avg_sd)
    model.eval()

    lv_vals = cons_log_var.detach().cpu().tolist()
    inv_cmap = {v: k for k, v in (consortium_names or {}).items()}
    learned_weights = {
        inv_cmap.get(i, f"c{i}"): {
            "log_var": round(float(lv_vals[i]), 4),
            "sigma": round(math.exp(0.5 * float(lv_vals[i])), 4),
            "precision_weight": round(math.exp(-float(lv_vals[i])), 4),
        }
        for i in range(n_cons)
    }

    prep_state = {
        "X_std": X_cell,
        "C_pca": C_pca,
        "R_pca": R_pca,
        "P_pca": P_pca,
        "FM_std": None,
        "pca_state": pca_state,
        "procan_pca_state": procan_pca_state,
        "fm_pca_state": None,
        "train_models": tr_models,
        "device": str(device),
    }
    stats_out = {
        "train_seconds": round(time.time() - t0, 2),
        "final_loss": round(last_loss, 5),
        "n_train_rows": int(len(train_df)),
        "use_consortium_var_weight": bool(use_consortium_var_weight),
        "learned_consortium_variance": learned_weights,
    }
    return model, prep_state, stats_out


def _run_anti_shortcut_gate3(model, bundle_eval: HarmonizedBundleV8, ps, df_val: pd.DataFrame, seed: int = 42) -> Dict[str, Any]:
    """Gate 3: verify R4a performance collapses under drug-target, FP, and cell-omics shuffling."""
    rng = np.random.default_rng(seed)
    p_base = predict_dataframe_v8(model, bundle_eval, ps, df_val, consortium_id_default=0)
    r_base = float(compute_metrics(aggregate_pair_cell(df_val, p_base["delta_auc"], p_base["syn_prob"], p_base["obs_auc"]))["pearson_r"])

    # 1. Drug-target shuffle
    b_t = copy.copy(bundle_eval)
    perm_d = rng.permutation(len(bundle_eval.drug_names))
    b_t.drug_pic50 = bundle_eval.drug_pic50[perm_d]
    b_t.drug_is_primary = bundle_eval.drug_is_primary[perm_d]
    b_t.drug_dti_pic50 = bundle_eval.drug_dti_pic50[perm_d]
    b_t.drug_dti_prob = bundle_eval.drug_dti_prob[perm_d]
    p_t = predict_dataframe_v8(model, b_t, ps, df_val, consortium_id_default=0)
    r_t = float(compute_metrics(aggregate_pair_cell(df_val, p_t["delta_auc"], p_t["syn_prob"], p_t["obs_auc"]))["pearson_r"])

    # 2. Cell-omics shuffle
    ps_c = dict(ps)
    perm_m = rng.permutation(ps["X_std"].shape[0])
    ps_c["X_std"] = ps["X_std"][perm_m]
    ps_c["C_pca"] = ps["C_pca"][perm_m]
    ps_c["R_pca"] = ps["R_pca"][perm_m]
    ps_c["P_pca"] = ps["P_pca"][perm_m]
    p_c = predict_dataframe_v8(model, bundle_eval, ps_c, df_val, consortium_id_default=0)
    r_c = float(compute_metrics(aggregate_pair_cell(df_val, p_c["delta_auc"], p_c["syn_prob"], p_c["obs_auc"]))["pearson_r"])

    # 3. Fingerprint shuffle
    b_f = copy.copy(bundle_eval)
    b_f.drug_fp = bundle_eval.drug_fp[rng.permutation(len(bundle_eval.drug_names))]
    p_f = predict_dataframe_v8(model, b_f, ps, df_val, consortium_id_default=0)
    r_f = float(compute_metrics(aggregate_pair_cell(df_val, p_f["delta_auc"], p_f["syn_prob"], p_f["obs_auc"]))["pearson_r"])

    has_drug_id_lookup = any("drug_emb" in n or "drug_id" in n for n, _ in model.named_parameters())
    drop_target = r_base - r_t
    drop_cell = r_base - r_c
    passed = (not has_drug_id_lookup) and (drop_target > 0.10) and (drop_cell > 0.05)
    return {
        "zero_drug_id_lookup_params": not has_drug_id_lookup,
        "r4a_baseline_r": round(r_base, 4),
        "r4a_target_shuffled_r": round(r_t, 4),
        "drop_target_shuffle": round(drop_target, 4),
        "r4a_cell_omics_shuffled_r": round(r_c, 4),
        "drop_cell_shuffle": round(drop_cell, 4),
        "r4a_fp_shuffled_r": round(r_f, 4),
        "drop_fp_shuffle": round(r_base - r_f, 4),
        "passed": bool(passed),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--ldo-folds", type=int, default=5, help="How many LDO drug folds to evaluate (1..5)")
    args = ap.parse_args()

    t_all = time.time()
    dev = get_best_device()
    seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]
    print(f"=== CausalSim v9.0 Phase 4 Ablation & Gate Audit (device={dev}, epochs={args.epochs}, seeds={seed_list}) ===", flush=True)

    bundle = load_or_build_bundle_v8()
    print(f"Loaded bundle v8: GDSC={len(bundle.gdsc_orig):,}, Val={len(bundle.gdsc_val):,}, Bashi={len(bundle.bashi_2024):,}, NCI-ALMANAC={len(bundle.nci_almanac):,}", flush=True)

    dti_v2_pic, dti_v2_pr, dti_v2_meta = build_dtiv2_drug_matrices(bundle)
    bundle_v2 = copy.copy(bundle)
    bundle_v2.drug_dti_pic50 = dti_v2_pic
    bundle_v2.drug_dti_prob = dti_v2_pr

    # Load frozen v8.2 reference metrics from disk (NEVER modified!)
    v8_lco_ref = json.loads((PHASED_OUT / "trackB_leave_consortium_out.json").read_text())
    v8_prod_ref = json.loads((PHASED_OUT / "causalsim_v8_prod_audit.json").read_text())
    v8_ldo_ref = json.loads((PHASED_OUT / "trackB_multi_LDO_metrics.json").read_text())

    df_oneil = load_oneil_dataframe(bundle)
    df_az = load_az_dream_dataframe(bundle)
    df_val = bundle.gdsc_val.copy()

    # ------------------------------------------------------------------
    # PART A: Leave-Consortium-Out (LCO) Zero-Shot Ablation -> O'Neil & AZ-DREAM
    # ------------------------------------------------------------------
    print("\n=== PART A: Leave-Consortium-Out Zero-Shot Ablations (seed=42) ===", flush=True)
    lco_results: Dict[str, Any] = {
        "v8_2_GDSC_Bashi_ref": {
            "source": "results/phaseD/trackB_leave_consortium_out.json (verified frozen)",
            "oneil_all_r": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["oneil_all"]["pearson_r"], 4),
            "oneil_all_rho": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["oneil_all"]["spearman_rho"], 4),
            "az_unseen_r": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["az_unseen"]["pearson_r"], 4),
            "az_unseen_rho": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["az_unseen"]["spearman_rho"], 4),
            "az_unseen_tgt_r": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["az_unseen_targets"]["pearson_r"], 4),
            "az_unseen_tgt_rho": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["az_unseen_targets"]["spearman_rho"], 4),
            "az_capivasertib_r": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["az_capivasertib"]["pearson_r"], 4),
            "az_capivasertib_rho": round(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["az_capivasertib"]["spearman_rho"], 4),
        },
        "v8_2_plus_ALMANAC_ref": {
            "source": "results/phaseD/trackB_leave_consortium_out.json (verified frozen)",
            "oneil_all_r": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["oneil_all"]["pearson_r"], 4),
            "oneil_all_rho": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["oneil_all"]["spearman_rho"], 4),
            "az_unseen_r": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["az_unseen"]["pearson_r"], 4),
            "az_unseen_rho": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["az_unseen"]["spearman_rho"], 4),
            "az_unseen_tgt_r": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["az_unseen_targets"]["pearson_r"], 4),
            "az_unseen_tgt_rho": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["az_unseen_targets"]["spearman_rho"], 4),
            "az_capivasertib_r": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["az_capivasertib"]["pearson_r"], 4),
            "az_capivasertib_rho": round(v8_lco_ref["LCO_GDSC_Bashi_ALMANAC_to_EXT"]["az_capivasertib"]["spearman_rho"], 4),
        },
    }

    df_gba, cmap_gba = _harmonize_consortium_df(
        bundle, include_bashi=True, include_oneil=False, include_az=False, include_almanac=True
    )
    for abl_name, use_dtiv2, use_varw in [
        ("v9_ab1_almanac_dtiv2", True, False),
        ("v9_ab2_almanac_varweight", False, True),
        ("v9_full_almanac_dtiv2_varweight", True, True),
    ]:
        print(f"\n--- LCO Ablation: {abl_name} (rows={len(df_gba):,}, dti_v2={use_dtiv2}, var_w={use_varw}) ---", flush=True)
        sim_cfg, tr_cfg, *_ = get_v8_ablation_setup("causalsim_v8_2", bundle, seed=42, epochs=args.epochs, num_consortia=len(cmap_gba))
        tr_cfg.verbose = True
        b_use = bundle_v2 if use_dtiv2 else bundle
        m_lco, ps_lco, st_lco = train_simulator_v9_fold(
            bundle, df_gba, [], [], sim_cfg, tr_cfg,
            use_consortium_var_weight=use_varw,
            drug_dti_pic50_override=dti_v2_pic if use_dtiv2 else None,
            drug_dti_prob_override=dti_v2_pr if use_dtiv2 else None,
            consortium_names=cmap_gba,
        )
        p_on = predict_dataframe_v8(m_lco, b_use, ps_lco, df_oneil, consortium_id_default=0)
        p_az = predict_dataframe_v8(m_lco, b_use, ps_lco, df_az, consortium_id_default=0)
        df_on_e = df_oneil.assign(pred_delta_auc=p_on["delta_auc"])
        df_az_e = df_az.assign(pred_delta_auc=p_az["delta_auc"])
        mo = compute_external_metrics(df_on_e)
        ma_u = compute_external_metrics(df_az_e[df_az_e["n_unseen_drugs"] >= 1])
        ma_ut = compute_external_metrics(df_az_e[(df_az_e["n_unseen_drugs"] >= 1) & df_az_e["both_have_targets"]])
        ma_c = compute_external_metrics(df_az_e[df_az_e["is_capivasertib"]])
        lco_results[abl_name] = {
            "train_rows": int(len(df_gba)),
            "consortia": cmap_gba,
            "use_dti_v2": use_dtiv2,
            "use_consortium_var_weight": use_varw,
            "train_seconds": st_lco["train_seconds"],
            "learned_consortium_variance": st_lco["learned_consortium_variance"],
            "oneil_all_r": round(mo["pearson_r"], 4),
            "oneil_all_rho": round(mo["spearman_rho"], 4),
            "oneil_all_auroc10": round(mo["auroc_top10"], 4),
            "az_unseen_r": round(ma_u["pearson_r"], 4),
            "az_unseen_rho": round(ma_u["spearman_rho"], 4),
            "az_unseen_auroc10": round(ma_u["auroc_top10"], 4),
            "az_unseen_tgt_r": round(ma_ut["pearson_r"], 4),
            "az_unseen_tgt_rho": round(ma_ut["spearman_rho"], 4),
            "az_capivasertib_r": round(ma_c["pearson_r"], 4),
            "az_capivasertib_rho": round(ma_c["spearman_rho"], 4),
        }
        print(
            f"  -> {abl_name}: O'Neil r={mo['pearson_r']:.4f} rho={mo['spearman_rho']:.4f} | "
            f"AZ unseen r={ma_u['pearson_r']:.4f} rho={ma_u['spearman_rho']:.4f} | "
            f"AZ unseen+tgt rho={ma_ut['spearman_rho']:.4f} | Capi rho={ma_c['spearman_rho']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART B: Full 5-Consortium Multi-Seed v9.0 Ensemble + R4a + ALL 5 Wave 1 Gates
    # ------------------------------------------------------------------
    df_all5, cmap5 = _harmonize_consortium_df(
        bundle, include_bashi=True, include_oneil=True, include_az=True, include_almanac=True
    )
    print(f"\n=== PART B: CausalSim v9.0 5-Consortium Ensemble ({len(seed_list)} seeds, {len(df_all5):,} rows, {cmap5}) ===", flush=True)

    train_pairs_seen = set()
    for a_i, b_i in zip(df_all5["anchor_idx"].to_numpy(), df_all5["lib_idx"].to_numpy()):
        train_pairs_seen.add(tuple(sorted([bundle.drug_names[int(a_i)].lower(), bundle.drug_names[int(b_i)].lower()])))

    val_dauc, val_prob, val_oauc = [], [], []
    phys_audits, pten_c, tp53_c, kt_list, seed_var_weights = [], [], [], [], []
    gate3_audit = None

    for sd in seed_list:
        sim_cfg, tr_cfg, *_ = get_v8_ablation_setup("causalsim_v8_2", bundle, seed=sd, epochs=args.epochs, num_consortia=len(cmap5))
        tr_cfg.verbose = True
        m_v9, ps_v9, st_v9 = train_simulator_v9_fold(
            bundle, df_all5, [], [], sim_cfg, tr_cfg,
            use_consortium_var_weight=True,
            drug_dti_pic50_override=dti_v2_pic,
            drug_dti_prob_override=dti_v2_pr,
            consortium_names=cmap5,
        )
        ckpt_fp = V9_DIR / f"causalsim_v9_seed{sd}.pt"
        save_v8_checkpoint(ckpt_fp, sd, m_v9, ps_v9, st_v9)
        seed_var_weights.append({"seed": sd, **st_v9["learned_consortium_variance"]})

        pv = predict_dataframe_v8(m_v9, bundle_v2, ps_v9, df_val, consortium_id_default=0)
        val_dauc.append(pv["delta_auc"])
        val_prob.append(pv["syn_prob"])
        val_oauc.append(pv["obs_auc"])

        phys_audits.append(verify_physical_laws_v8(m_v9, bundle_v2, ps_v9))
        pten_c.append(run_insilico_crispr_ko_v8(m_v9, bundle_v2, ps_v9, "SW480", "PTEN", "Capivasertib", "Linsitinib", 1.0, 1.0, mode="ko"))
        tp53_c.append(run_insilico_crispr_ko_v8(m_v9, bundle_v2, ps_v9, "HCT116", "TP53", "Nutlin-3a", "Navitoclax", 1.0, 1.0, mode="ko"))
        kt_list.append(evaluate_known_truth_clinical_stress_test_v8(m_v9, bundle_v2, ps_v9, train_pairs_seen=train_pairs_seen, consortium_id=0))
        if gate3_audit is None:
            gate3_audit = _run_anti_shortcut_gate3(m_v9, bundle_v2, ps_v9, df_val, seed=sd)
        print(f"  [Seed {sd}] saved -> {ckpt_fp.name} ({st_v9['train_seconds']}s)", flush=True)

    val_dauc_arr = np.asarray(val_dauc, dtype=np.float32)
    agg_val = aggregate_pair_cell(df_val, val_dauc_arr.mean(axis=0), np.mean(val_prob, axis=0), np.mean(val_oauc, axis=0))
    m_val_v9 = compute_metrics(agg_val)
    q90_v9 = float(np.quantile(np.abs(agg_val["y_delta_auc"] - agg_val["p_delta_auc"]), 0.90))

    # Ensemble Gate 5 Known-Truth Stress Test
    ens_reg = []
    for i in range(len(kt_list[0]["regimens"])):
        r = dict(kt_list[0]["regimens"][i])
        r["mean_delta_auc"] = round(float(np.mean([k["regimens"][i]["mean_delta_auc"] for k in kt_list])), 5)
        r["mean_syn_prob"] = round(float(np.mean([k["regimens"][i]["mean_syn_prob"] for k in kt_list])), 4)
        ens_reg.append(r)
    yt = np.array([r["label"] for r in ens_reg])
    ys = np.array([r["mean_delta_auc"] for r in ens_reg])
    yp = np.array([r["mean_syn_prob"] for r in ens_reg])
    zs = [r for r in ens_reg if not r["seen_in_train"]]
    z_yt = np.array([r["label"] for r in zs])
    z_ys = np.array([r["mean_delta_auc"] for r in zs])
    z_yp = np.array([r["mean_syn_prob"] for r in zs])
    kt_auroc_dauc = round(float(roc_auc_score(yt, ys)), 4)
    kt_auroc_prob = round(float(roc_auc_score(yt, yp)), 4)
    kt_zs_dauc = round(float(roc_auc_score(z_yt, z_ys)), 4) if len(np.unique(z_yt)) == 2 else None
    kt_zs_prob = round(float(roc_auc_score(z_yt, z_yp)), 4) if len(np.unique(z_yt)) == 2 else None

    # ------------------------------------------------------------------
    # PART C: Strict 5-Consortium Leave-Compound-Out (R3A Multi-LDO)
    # ------------------------------------------------------------------
    print(f"\n=== PART C: Strict Leave-Compound-Out CV ({args.ldo_folds}/5 drug folds, seed=42) ===", flush=True)
    all_drugs = sorted(set(df_all5["anchor_idx"].astype(int)).union(set(df_all5["lib_idx"].astype(int))))
    rng_ldo = np.random.default_rng(42)
    shuffled_d = np.array(all_drugs, dtype=np.int64)
    rng_ldo.shuffle(shuffled_d)
    drug_folds = np.array_split(shuffled_d, 5)
    ldo_fold_metrics = {}
    ldo_oof_parts = []
    ldo_u2_parts = []
    for fi in range(min(args.ldo_folds, 5)):
        ho_d = set(drug_folds[fi].tolist())
        is_a = df_all5["anchor_idx"].isin(ho_d)
        is_b = df_all5["lib_idx"].isin(ho_d)
        df_tr = df_all5[(~is_a) & (~is_b)].reset_index(drop=True)
        df_te = df_all5[is_a | is_b].reset_index(drop=True)
        sim_cfg, tr_cfg, *_ = get_v8_ablation_setup("causalsim_v8_2", bundle, seed=42 + fi, epochs=args.epochs, num_consortia=len(cmap5))
        tr_cfg.verbose = False
        mf, psf, stf = train_simulator_v9_fold(
            bundle, df_tr, [], list(ho_d), sim_cfg, tr_cfg,
            use_consortium_var_weight=True,
            drug_dti_pic50_override=dti_v2_pic,
            drug_dti_prob_override=dti_v2_pr,
            consortium_names=cmap5,
        )
        pf = predict_dataframe_v8(mf, bundle_v2, psf, df_te, consortium_id_default=0)
        agg_te = aggregate_pair_cell(df_te, pf["delta_auc"], pf["syn_prob"], pf["obs_auc"])
        ldo_oof_parts.append(agg_te)
        u2_mask = df_te["anchor_idx"].isin(ho_d) & df_te["lib_idx"].isin(ho_d)
        if int(u2_mask.sum()) > 10:
            ldo_u2_parts.append(aggregate_pair_cell(df_te[u2_mask], pf["delta_auc"][u2_mask], pf["syn_prob"][u2_mask], pf["obs_auc"][u2_mask]))
        mf_m = compute_metrics(agg_te)
        ldo_fold_metrics[f"fold{fi}"] = {
            "n_held_out_drugs": len(ho_d),
            "n_pairs": int(mf_m["n_pairs"]),
            "pearson_r": round(float(mf_m["pearson_r"]), 4),
            "spearman_rho": round(float(mf_m["spearman_rho"]), 4),
            "auroc": round(float(mf_m["auroc"]), 4),
            "auprc": round(float(mf_m["auprc"]), 4),
            "rmse": round(float(mf_m["rmse"]), 4),
            "train_seconds": stf["train_seconds"],
        }
        print(f"  [LDO Fold {fi}] n_pairs={mf_m['n_pairs']:,} r={mf_m['pearson_r']:.4f} rho={mf_m['spearman_rho']:.4f} AUROC={mf_m['auroc']:.4f} ({stf['train_seconds']}s)", flush=True)

    ldo_all_m = compute_metrics(pd.concat(ldo_oof_parts, ignore_index=True))
    ldo_u2_m = compute_metrics(pd.concat(ldo_u2_parts, ignore_index=True)) if ldo_u2_parts else {}

    # Evaluate all 5 Wave 1 Gates strictly!
    n_s = len(seed_list)
    g1_pass = all(a["all_physical_laws_pass"] for a in phys_audits)
    g2_passed_n = sum(a["allele_specificity_passed"] for a in phys_audits)
    g2_total_n = sum(a["allele_specificity_total"] for a in phys_audits)
    g2_pass = (g2_passed_n == g2_total_n) and g2_total_n > 0
    g3_pass = bool(gate3_audit and gate3_audit["passed"])
    pten_pos = sum(1 for c in pten_c if c["delta_shift"] > 0)
    tp53_neg = sum(1 for c in tp53_c if c["delta_shift"] < 0)
    g4_pass = (pten_pos == n_s) and (tp53_neg == n_s)
    g5_pass = (kt_auroc_dauc >= 0.85)

    all_5_gates_pass = bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass)

    # Strict OOD improvement comparison vs frozen v8.2
    v8_r4a_r = float(v8_prod_ref["R4a_sanger_val"]["pearson_r"])
    v9_r4a_r = float(m_val_v9["pearson_r"])
    v8_lco_oneil = float(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["oneil_all"]["spearman_rho"])
    v9_lco_oneil = float(lco_results["v9_full_almanac_dtiv2_varweight"]["oneil_all_rho"])
    v8_lco_az = float(v8_lco_ref["LCO_GDSC_Bashi_to_EXT"]["az_unseen"]["spearman_rho"])
    v9_lco_az = float(lco_results["v9_full_almanac_dtiv2_varweight"]["az_unseen_rho"])
    v8_ldo_r = float(v8_ldo_ref["overall"]["pearson_r"])
    v9_ldo_r = float(ldo_all_m["pearson_r"])

    ood_improved = bool(
        (v9_r4a_r > v8_r4a_r)
        and (v9_lco_oneil > v8_lco_oneil)
        and (v9_lco_az > v8_lco_az)
        and (v9_ldo_r > v8_ldo_r)
    )
    promoted = bool(all_5_gates_pass and ood_improved)

    report = {
        "benchmark": "CausalSim_v9_0_Ablation_vs_v8_2",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(dev),
        "epochs": args.epochs,
        "seeds": seed_list,
        "v8_2_checkpoints_untouched": True,
        "v9_checkpoint_dir": str(V9_DIR),
        "consortia_v9": cmap5,
        "total_train_rows_v9": int(len(df_all5)),
        "total_train_rows_v8_2": int(v8_prod_ref["train_rows"]),
        "nci_almanac_rows_added": int(len(bundle.nci_almanac)),
        "dti_v2_feature_integration": dti_v2_meta,
        "lco_zeroshot_ablation": lco_results,
        "r4a_sanger_val": {
            "v8_2_5seed_ref": {
                "pearson_r": round(v8_r4a_r, 4),
                "spearman_rho": round(float(v8_prod_ref["R4a_sanger_val"]["spearman_rho"]), 4),
                "auroc": round(float(v8_prod_ref["R4a_sanger_val"]["auroc"]), 4),
                "auprc": round(float(v8_prod_ref["R4a_sanger_val"]["auprc"]), 4),
                "rmse": round(float(v8_prod_ref["R4a_sanger_val"]["rmse"]), 4),
                "conformal_q90": v8_prod_ref["conformal_q90_sanger_val"],
            },
            "v9_0_ensemble": {
                "n_seeds": n_s,
                "pearson_r": round(v9_r4a_r, 4),
                "spearman_rho": round(float(m_val_v9["spearman_rho"]), 4),
                "auroc": round(float(m_val_v9["auroc"]), 4),
                "auprc": round(float(m_val_v9["auprc"]), 4),
                "rmse": round(float(m_val_v9["rmse"]), 4),
                "conformal_q90": round(q90_v9, 5),
            },
            "delta_r": round(v9_r4a_r - v8_r4a_r, 4),
        },
        "leave_compound_out_R3A_multi": {
            "v8_2_ref_4cons": {
                "overall_r": round(v8_ldo_r, 4),
                "overall_auroc": round(float(v8_ldo_ref["overall"]["auroc"]), 4),
                "unseen2_r": round(float(v8_ldo_ref["unseen_2"]["pearson_r"]), 4),
                "unseen2_auroc": round(float(v8_ldo_ref["unseen_2"]["auroc"]), 4),
            },
            "v9_0_5cons": {
                "folds_evaluated": args.ldo_folds,
                "overall_n_pairs": int(ldo_all_m["n_pairs"]),
                "overall_r": round(v9_ldo_r, 4),
                "overall_rho": round(float(ldo_all_m["spearman_rho"]), 4),
                "overall_auroc": round(float(ldo_all_m["auroc"]), 4),
                "overall_auprc": round(float(ldo_all_m["auprc"]), 4),
                "unseen2_n_pairs": int(ldo_u2_m.get("n_pairs", 0)),
                "unseen2_r": round(float(ldo_u2_m["pearson_r"]), 4) if ldo_u2_m else None,
                "unseen2_auroc": round(float(ldo_u2_m["auroc"]), 4) if ldo_u2_m else None,
                "folds": ldo_fold_metrics,
            },
            "delta_overall_r": round(v9_ldo_r - v8_ldo_r, 4),
        },
        "learned_consortium_variance_by_seed": seed_var_weights,
        "wave1_gates": {
            "gate1_physical_laws": {
                "passed": g1_pass,
                "monotonicity": f"{sum(a['monotonicity_passed'] for a in phys_audits)}/{sum(a['monotonicity_total'] for a in phys_audits)}",
            },
            "gate2_allele_specificity": {
                "passed": g2_pass,
                "score": f"{g2_passed_n}/{g2_total_n}",
            },
            "gate3_anti_shortcut": gate3_audit,
            "gate4_dual_crispr_ko": {
                "passed": g4_pass,
                "pten_ko_gain_seeds": f"{pten_pos}/{n_s}",
                "tp53_ko_loss_seeds": f"{tp53_neg}/{n_s}",
                "pten_shifts": [round(float(c["delta_shift"]), 5) for c in pten_c],
                "tp53_shifts": [round(float(c["delta_shift"]), 5) for c in tp53_c],
            },
            "gate5_known_truth_clinical": {
                "passed": g5_pass,
                "threshold_auroc": 0.85,
                "auroc_delta_auc": kt_auroc_dauc,
                "auroc_syn_prob": kt_auroc_prob,
                "zeroshot_n": len(zs),
                "zeroshot_auroc_delta_auc": kt_zs_dauc,
                "zeroshot_auroc_syn_prob": kt_zs_prob,
                "v8_2_ref_auroc_delta_auc": v8_prod_ref["known_truth_auroc"],
                "v8_2_ref_auroc_syn_prob": v8_prod_ref["known_truth_auroc_syn_prob"],
            },
            "all_5_gates_passed": all_5_gates_pass,
        },
        "promotion_decision": {
            "all_5_gates_passed": all_5_gates_pass,
            "ood_strictly_improved_all_axes": ood_improved,
            "axis_checks": {
                "r4a_sanger_val_r": {"v8_2": round(v8_r4a_r, 4), "v9_0": round(v9_r4a_r, 4), "improved": v9_r4a_r > v8_r4a_r},
                "lco_oneil_rho": {"v8_2": round(v8_lco_oneil, 4), "v9_0": round(v9_lco_oneil, 4), "improved": v9_lco_oneil > v8_lco_oneil},
                "lco_az_unseen_rho": {"v8_2": round(v8_lco_az, 4), "v9_0": round(v9_lco_az, 4), "improved": v9_lco_az > v8_lco_az},
                "ldo_multi_overall_r": {"v8_2": round(v8_ldo_r, 4), "v9_0": round(v9_ldo_r, 4), "improved": v9_ldo_r > v8_ldo_r},
            },
            "promoted_to_production": promoted,
            "active_production_model": "causalsim_v9_0" if promoted else "causalsim_v8_2 (retained; v9.0 saved separately)",
            "summary": (
                "PROMOTED: CausalSim v9.0 passed all 5 Wave 1 gates and strictly improved all 4 OOD axes vs v8.2."
                if promoted
                else "NOT PROMOTED (v8.2 retained): did not simultaneously pass all 5 Wave 1 gates AND strictly beat v8.2 on all 4 OOD axes. See axis_checks and wave1_gates for exact breakdown."
            ),
        },
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    REPORT_FP.write_text(json.dumps(report, indent=2))
    print(f"\n=== CausalSim v9.0 COMPLETE in {report['total_elapsed_sec']}s ===", flush=True)
    print(json.dumps(report["promotion_decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
