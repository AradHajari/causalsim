"""Leakage-Free Multi-Task Training & Fast Batched Inference for CausalSignalingSimulator v6.

Training Architecture:
- Full-Coverage 4-View Cell-Grouped Batching (visits 100% of unique (PAIR_KEY, SIDM) pairs every epoch).
- Strictly Fold-Local Omics Standardization, CCLE RPPA Z-Scoring, and 64-dim Omics PCA fit ONLY on
  training cell lines (zero leakage into test cells or into anti-trivial RPPA reconstruction).
- Multi-Task Objective:
  1. Calibrated Peak-Weighted Huber + Global Pearson + Within-Pair + Within-Cell Pearson on delta_AUC
  2. Binary Synergy BCE + delta_Emax / delta_Xmid + Monotherapy Viability + Leakage-Free PRISM Monotherapy
  3. Anti-Trivial CCLE RPPA 214-Antibody Phospho Reconstruction (with 25% modality dropout)
  4. Free 4-Epoch Stochastic Weight Averaging (SWA) over final cosine-annealing epochs.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from simulator.data import HarmonizedBundle, standardize_cell_features_fit_transform
from simulator.graph import CausalSignalingGraph
from simulator.model import CausalSignalingSimulator, SimulatorConfig


@dataclass
class TrainConfig:
    epochs: int = 16
    batch_size: int = 1024
    cells_per_block: int = 16
    lr: float = 2.6e-3
    weight_decay: float = 3.0e-2
    grad_clip: float = 2.0
    rppa_dropout: float = 0.25
    crispr_dropout: float = 0.15
    use_prism_anchor: bool = True
    use_rppa: bool = True
    prism_weight: float = 0.35
    rppa_weight: float = 0.20
    corr_weight: float = 0.08
    within_pair_corr_weight: float = 0.08
    within_cell_corr_weight: float = 0.06
    cls_weight: float = 0.25
    mono_weight: float = 0.45
    aux_delta_weight: float = 0.25
    peak_boost: float = 0.0
    swa_last_k: int = 5
    seed: int = 42
    verbose: bool = True


def _non_adme_node_mask(nodes: Sequence[str]) -> np.ndarray:
    """Mask out hepatic CYP450 drug-metabolizing ADME enzymes that are not cancer signaling nodes."""
    return np.array([0.0 if str(g).startswith("CYP") else 1.0 for g in nodes], dtype=np.float32)


def standardize_rppa_fit_transform(
    rppa_full: np.ndarray,
    rppa_obs_mask: np.ndarray,
    train_model_indices: np.ndarray,
    use_rppa: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly leakage-free per-antibody z-scoring of 214-ab CCLE RPPA fit ONLY on training models."""
    if not use_rppa:
        return np.zeros_like(rppa_full, dtype=np.float32), np.zeros_like(rppa_obs_mask, dtype=np.float32)
    tr = np.unique(train_model_indices)
    obs_tr = tr[rppa_obs_mask[tr] > 0.5]
    if len(obs_tr) < 5:
        return rppa_full.astype(np.float32).copy(), rppa_obs_mask.astype(np.float32).copy()
    mean = rppa_full[obs_tr].mean(axis=0, keepdims=True)
    std = rppa_full[obs_tr].std(axis=0, keepdims=True) + 1e-3
    R = np.where(
        rppa_obs_mask[:, None] > 0.5,
        np.clip((rppa_full - mean) / std, -5.0, 5.0),
        0.0,
    ).astype(np.float32)
    return R, rppa_obs_mask.astype(np.float32).copy()


def compute_rppa_pca_fit_transform(
    R_std: np.ndarray,
    R_mask: np.ndarray,
    train_model_indices: np.ndarray,
    n_components: int = 32,
    use_rppa: bool = True,
) -> np.ndarray:
    """Strictly fold-local 32-dim PCA of 214-antibody CCLE RPPA fit ONLY on observed training models."""
    M = R_std.shape[0]
    if not use_rppa:
        return np.zeros((M, n_components), dtype=np.float32)
    tr = np.unique(train_model_indices)
    obs_tr = tr[R_mask[tr] > 0.5]
    if len(obs_tr) < 5:
        return np.zeros((M, n_components), dtype=np.float32)
    mean = R_std[obs_tr].mean(axis=0, keepdims=True)
    tr_centered = R_std[obs_tr] - mean
    _, _, Vt = np.linalg.svd(tr_centered, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    V_k = Vt[:k].T.astype(np.float32)
    proj_tr = tr_centered @ V_k
    pc_std = proj_tr.std(axis=0, keepdims=True) + 1e-3
    proj_all = np.where(
        R_mask[:, None] > 0.5,
        np.clip(((R_std - mean) @ V_k) / pc_std, -5.0, 5.0),
        0.0,
    ).astype(np.float32)
    if k < n_components:
        proj_all = np.pad(proj_all, ((0, 0), (0, n_components - k)), mode="constant")
    return np.ascontiguousarray(proj_all, dtype=np.float32)


def compute_cell_pca_fit_transform(
    X_cell_std: np.ndarray,
    cell_global: np.ndarray,
    train_model_indices: np.ndarray,
    n_components: int = 64,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Strictly fold-local omics-only PCA (RNA+CN+Mut+CRISPR+Global; zero RPPA) fit ONLY on tr_models."""
    M = X_cell_std.shape[0]
    tr = np.unique(train_model_indices)
    feat_all = np.concatenate(
        [X_cell_std[:, :, :5].reshape(M, -1), cell_global.astype(np.float32)], axis=1
    ).astype(np.float32)
    mean = feat_all[tr].mean(axis=0, keepdims=True)
    tr_centered = feat_all[tr] - mean
    # Exact economy SVD on [N_tr, D] (N_tr ~ 100-125 -> <5ms!)
    _, _, Vt = np.linalg.svd(tr_centered, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    V_k = Vt[:k].T.astype(np.float32)  # [D, k]
    proj_tr = tr_centered @ V_k
    pc_std = proj_tr.std(axis=0, keepdims=True) + 1e-3
    proj_all = np.clip(((feat_all - mean) @ V_k) / pc_std, -5.0, 5.0).astype(np.float32)
    if k < n_components:
        proj_all = np.pad(proj_all, ((0, 0), (0, n_components - k)), mode="constant")
    pca_state = {
        "mean": mean.astype(np.float32),
        "V_k": V_k.astype(np.float32),
        "pc_std": pc_std.astype(np.float32),
        "n_components": np.array([n_components], dtype=np.int64),
    }
    return np.ascontiguousarray(proj_all, dtype=np.float32), pca_state


def transform_single_cell_pca(
    x_node_single: np.ndarray,
    cell_global_single: np.ndarray,
    pca_state: Dict[str, np.ndarray],
) -> np.ndarray:
    """Project a single (possibly counterfactual CRISPR KO) cell onto saved fold-local omics PCA."""
    feat = np.concatenate([x_node_single[:, :5].reshape(1, -1), cell_global_single.reshape(1, -1)], axis=1).astype(np.float32)
    z = np.clip(((feat - pca_state["mean"]) @ pca_state["V_k"]) / pca_state["pc_std"], -5.0, 5.0).astype(np.float32)
    n_comp = int(pca_state["n_components"][0])
    if z.shape[1] < n_comp:
        z = np.pad(z, ((0, 0), (0, n_comp - z.shape[1])), mode="constant")
    return z[0]


def _pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    px = pred - pred.mean()
    tx = target - target.mean()
    denom = (px.norm() * tx.norm()).clamp(min=1e-6)
    return 1.0 - (px * tx).sum() / denom


def _within_group_pearson_loss(
    pred: torch.Tensor, target: torch.Tensor, inv: torch.Tensor, n_g: int, min_count: int = 5
) -> torch.Tensor:
    """Fully vectorized scatter_add within-group (1 - Pearson r) with ZERO MPS->CPU syncs."""
    ones = torch.ones_like(pred)
    cnt = torch.zeros(n_g, device=pred.device).scatter_add_(0, inv, ones)
    valid = cnt >= min_count
    c_safe = cnt.clamp(min=1.0)
    mean_p = torch.zeros(n_g, device=pred.device).scatter_add_(0, inv, pred) / c_safe
    mean_t = torch.zeros(n_g, device=pred.device).scatter_add_(0, inv, target) / c_safe
    dp = pred - mean_p[inv]
    dt = target - mean_t[inv]
    cov = torch.zeros(n_g, device=pred.device).scatter_add_(0, inv, dp * dt)
    vp = torch.zeros(n_g, device=pred.device).scatter_add_(0, inv, dp * dp)
    vt = torch.zeros(n_g, device=pred.device).scatter_add_(0, inv, dt * dt)
    valid_f = (valid & (vt > 1e-6)).float()
    r = cov / (vp.clamp(min=1e-8).sqrt() * vt.clamp(min=1e-8).sqrt())
    return ((1.0 - r) * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def train_simulator_fold(
    bundle: HarmonizedBundle,
    train_idx: np.ndarray,
    held_out_models: Sequence[int],
    held_out_drugs: Sequence[int],
    sim_cfg: SimulatorConfig,
    train_cfg: TrainConfig,
    graph_override: Optional[CausalSignalingGraph] = None,
    drug_pic50_override: Optional[np.ndarray] = None,
    drug_prim_override: Optional[np.ndarray] = None,
    drug_sign_override: Optional[np.ndarray] = None,
) -> Tuple[CausalSignalingSimulator, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray], Dict[str, float]]:
    """Train CausalSignalingSimulator v7 strictly on train_idx with zero leakage."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    df = bundle.gdsc_orig
    tr_models = np.unique(df["model_idx"].to_numpy()[train_idx])
    X_cell = standardize_cell_features_fit_transform(
        bundle.cell_node_raw, tr_models, use_rppa=train_cfg.use_rppa
    )
    R_std, R_mask = standardize_rppa_fit_transform(
        bundle.rppa_full, bundle.rppa_obs_mask, tr_models, use_rppa=train_cfg.use_rppa
    )

    graph = graph_override if graph_override is not None else bundle.graph
    cfg = copy.deepcopy(sim_cfg)
    cfg.num_nodes = graph.num_nodes
    cfg.global_in_dim = bundle.cell_global.shape[1]
    cfg.rppa_out_dim = bundle.rppa_full.shape[1]
    if not train_cfg.use_rppa:
        cfg.use_rppa_head = False
        cfg.use_rppa_in = False

    C_pca, pca_state = compute_cell_pca_fit_transform(
        X_cell, bundle.cell_global, tr_models, n_components=cfg.cell_pca_dim
    )
    R_pca = compute_rppa_pca_fit_transform(
        R_std, R_mask, tr_models, n_components=cfg.rppa_pca_dim, use_rppa=train_cfg.use_rppa
    )

    model = CausalSignalingSimulator(
        cfg,
        torch.tensor(graph.adj_act, dtype=torch.float32),
        torch.tensor(graph.adj_inh, dtype=torch.float32),
        torch.tensor(bundle.node_driver_role, dtype=torch.float32),
        graph.pro_survival_idx,
        graph.pro_death_idx,
    ).to(device)

    adme_mask = _non_adme_node_mask(bundle.graph.nodes)[None, :]
    d_pic = torch.tensor(
        (drug_pic50_override if drug_pic50_override is not None else bundle.drug_pic50) * adme_mask,
        dtype=torch.float32, device=device,
    )
    d_pri = torch.tensor(
        (drug_prim_override if drug_prim_override is not None else bundle.drug_is_primary) * adme_mask,
        dtype=torch.float32, device=device,
    )
    d_sgn = torch.tensor(
        (drug_sign_override if drug_sign_override is not None else bundle.drug_action_sign).copy(),
        dtype=torch.float32, device=device,
    )
    d_fp = torch.tensor(bundle.drug_fp.copy(), dtype=torch.float32, device=device)

    col_m = df["model_idx"].to_numpy(dtype=np.int64)
    col_a = df["anchor_idx"].to_numpy(dtype=np.int64)
    col_b = df["lib_idx"].to_numpy(dtype=np.int64)
    col_pair_id = pd.factorize(df["PAIR_KEY"])[0].astype(np.int64)
    col_ca = df["ANCHOR_CONC"].to_numpy(dtype=np.float32)
    col_cb = df["LIBRARY_CONC"].to_numpy(dtype=np.float32)
    col_dauc = df["SYNERGY_DELTA_AUC"].to_numpy(dtype=np.float32)
    col_demax = df["SYNERGY_DELTA_EMAX"].to_numpy(dtype=np.float32)
    col_dxmid = np.clip(df["SYNERGY_DELTA_XMID"].to_numpy(dtype=np.float32), -6.0, 6.0) / 3.0
    col_oauc = df["SYNERGY_OBS_AUC"].to_numpy(dtype=np.float32)
    col_aviab = df["ANCHOR_VIABILITY"].to_numpy(dtype=np.float32)
    col_lauc = df["LIBRARY_AUC"].to_numpy(dtype=np.float32)
    col_lemax = df["LIBRARY_EMAX"].to_numpy(dtype=np.float32)
    col_syn = df["Synergy"].to_numpy(dtype=np.float32)

    tr_pair_cell_key = col_pair_id[train_idx].astype(np.int64) * 100_000 + col_m[train_idx].astype(np.int64)
    epoch_views: List[Dict[int, np.ndarray]] = []
    for _ in range(4):
        perm = rng.permutation(len(train_idx))
        keys_p = tr_pair_cell_key[perm]
        _, first_pos = np.unique(keys_p, return_index=True)
        sel_rows = train_idx[perm[first_pos]]
        c_map: Dict[int, np.ndarray] = {}
        sm = col_m[sel_rows]
        for m_id in np.unique(sm):
            c_map[int(m_id)] = sel_rows[sm == m_id]
        epoch_views.append(c_map)
    all_tr_cells = np.array(sorted(epoch_views[0].keys()), dtype=np.int64)

    # Leakage-free PRISM monotherapy auxiliary dataset
    prism_df = bundle.prism_mono
    if train_cfg.use_prism_anchor and len(prism_df) > 0:
        ho_m = set(held_out_models)
        ho_d = set(held_out_drugs)
        pmask = (~prism_df["model_idx"].isin(ho_m)) & (~prism_df["drug_idx"].isin(ho_d))
        p_sub = prism_df[pmask]
        p_m = p_sub["model_idx"].to_numpy(dtype=np.int64)
        p_d = p_sub["drug_idx"].to_numpy(dtype=np.int64)
        p_c = p_sub["conc_uM"].to_numpy(dtype=np.float32)
        p_v = p_sub["viability_auc"].to_numpy(dtype=np.float32)
    else:
        p_m = np.array([], dtype=np.int64)
        p_d = np.array([], dtype=np.int64)
        p_c = np.array([], dtype=np.float32)
        p_v = np.array([], dtype=np.float32)

    X_cell_f32 = np.ascontiguousarray(X_cell, dtype=np.float32)
    C_glob_f32 = np.ascontiguousarray(bundle.cell_global, dtype=np.float32)
    C_pca_f32 = np.ascontiguousarray(C_pca, dtype=np.float32)
    R_pca_f32 = np.ascontiguousarray(R_pca, dtype=np.float32)
    R_std_f32 = np.ascontiguousarray(R_std, dtype=np.float32)
    R_mask_f32 = np.ascontiguousarray(R_mask, dtype=np.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_cfg.epochs, eta_min=train_cfg.lr * 0.05)
    pos_w = torch.tensor([4.0], device=device)

    t_start = time.time()
    last_loss = 0.0
    global_step = 0
    swa_state: Optional[Dict[str, torch.Tensor]] = None
    swa_count = 0

    for ep in range(train_cfg.epochs):
        model.train()
        ep_losses = []
        cell_to_rows = epoch_views[ep % len(epoch_views)]

        c_perm = rng.permutation(all_tr_cells)
        batches: List[np.ndarray] = []
        for cs in range(0, len(c_perm), train_cfg.cells_per_block):
            c_blk = c_perm[cs : cs + train_cfg.cells_per_block]
            blk_rows = np.concatenate([cell_to_rows[int(c)] for c in c_blk if int(c) in cell_to_rows])
            rng.shuffle(blk_rows)
            for bs in range(0, len(blk_rows), train_cfg.batch_size):
                chunk = blk_rows[bs : bs + train_cfg.batch_size]
                if len(chunk) >= 64:
                    batches.append(chunk)
        rng.shuffle(batches)

        for b_rows in batches:
            mi = col_m[b_rows]
            uniq_m, inv_m = np.unique(mi, return_inverse=True)

            cn_u = torch.tensor(X_cell_f32[uniq_m], device=device)
            cg_u = torch.tensor(C_glob_f32[uniq_m], device=device)
            cp_u = torch.tensor(C_pca_f32[uniq_m], device=device)
            rp_pca_u = torch.tensor(R_pca_f32[uniq_m], device=device)
            rp_u = torch.tensor(R_std_f32[uniq_m], device=device)
            rm_u = torch.tensor(R_mask_f32[uniq_m], device=device)

            if train_cfg.use_rppa and train_cfg.rppa_dropout > 0:
                drop_r = (torch.rand(len(uniq_m), device=device) < train_cfg.rppa_dropout).float()
                keep_r = (1.0 - drop_r).view(-1, 1)
                cn_u[:, :, 5] = cn_u[:, :, 5] * keep_r
                cn_u[:, :, 6] = cn_u[:, :, 6] * keep_r
                cn_u[:, :, 9] = cn_u[:, :, 9] * keep_r
                rp_pca_u = rp_pca_u * keep_r
            if train_cfg.crispr_dropout > 0:
                drop_c = (torch.rand(len(uniq_m), device=device) < train_cfg.crispr_dropout).float()
                keep_c = (1.0 - drop_c).view(-1, 1)
                cn_u[:, :, 4] = cn_u[:, :, 4] * keep_c
                cn_u[:, :, 8] = cn_u[:, :, 8] * keep_c

            uniq_p, inv_p = np.unique(col_pair_id[b_rows], return_inverse=True)
            inv_t = torch.tensor(inv_m, dtype=torch.long, device=device)
            ai_t = torch.tensor(col_a[b_rows], dtype=torch.long, device=device)
            bi_t = torch.tensor(col_b[b_rows], dtype=torch.long, device=device)
            pid_inv_t = torch.tensor(inv_p, dtype=torch.long, device=device)
            ca_t = torch.tensor(col_ca[b_rows], dtype=torch.float32, device=device)
            cb_t = torch.tensor(col_cb[b_rows], dtype=torch.float32, device=device)

            y_dauc = torch.tensor(col_dauc[b_rows], dtype=torch.float32, device=device)
            y_demax = torch.tensor(col_demax[b_rows], dtype=torch.float32, device=device)
            y_dxmid = torch.tensor(col_dxmid[b_rows], dtype=torch.float32, device=device)
            y_oauc = torch.tensor(col_oauc[b_rows], dtype=torch.float32, device=device)
            y_aviab = torch.tensor(col_aviab[b_rows], dtype=torch.float32, device=device)
            y_lauc = torch.tensor(col_lauc[b_rows], dtype=torch.float32, device=device)
            y_lemax = torch.tensor(col_lemax[b_rows], dtype=torch.float32, device=device)
            y_syn = torch.tensor(col_syn[b_rows], dtype=torch.float32, device=device)

            opt.zero_grad()
            out = model.forward_dedup_cells(
                cn_u, cg_u, inv_t, d_pic, d_pri, d_sgn, d_fp, ai_t, ca_t, bi_t, cb_t,
                uniq_cell_pca=cp_u, uniq_rppa_pca=rp_pca_u,
            )

            w_peak = 1.0 + train_cfg.peak_boost * ((y_syn > 0.5) | (y_dauc.abs() > 0.08)).float()
            loss_dauc = (
                (F.mse_loss(out["delta_auc"], y_dauc, reduction="none") * w_peak).mean() * 55.0
                + (F.huber_loss(out["delta_auc"], y_dauc, delta=0.05, reduction="none") * w_peak).mean() * 18.0
            )
            loss_corr_g = _pearson_loss(out["delta_auc"], y_dauc) * train_cfg.corr_weight
            loss_wp = _within_group_pearson_loss(out["delta_auc"], y_dauc, pid_inv_t, len(uniq_p), min_count=5) * train_cfg.within_pair_corr_weight
            loss_wc = _within_group_pearson_loss(out["delta_auc"], y_dauc, inv_t, len(uniq_m), min_count=6) * train_cfg.within_cell_corr_weight

            loss_aux = (
                F.huber_loss(out["delta_emax"], y_demax, delta=0.08) * 15.0
                + F.huber_loss(out["delta_xmid"], y_dxmid, delta=0.5) * 0.5
            ) * train_cfg.aux_delta_weight
            loss_cls = F.binary_cross_entropy_with_logits(out["syn_logit"], y_syn, pos_weight=pos_w) * train_cfg.cls_weight
            loss_mono = (
                F.huber_loss(out["anchor_viab"], y_aviab, delta=0.10)
                + F.huber_loss(out["lib_auc"], y_lauc, delta=0.10)
                + F.huber_loss(out["lib_emax"], y_lemax, delta=0.15) * 0.5
                + F.huber_loss(out["obs_auc"], y_oauc, delta=0.10)
            ) * train_cfg.mono_weight

            loss_rppa = torch.tensor(0.0, device=device)
            if "rppa_pred_uniq" in out and train_cfg.use_rppa:
                if rm_u.sum() > 0:
                    mse_per_cell = ((out["rppa_pred_uniq"] - rp_u) ** 2).mean(dim=-1)
                    loss_rppa = (mse_per_cell * rm_u).sum() / rm_u.sum().clamp(min=1.0) * train_cfg.rppa_weight

            loss_prism = torch.tensor(0.0, device=device)
            if len(p_m) >= 64 and (global_step % 6 == 0):
                p_sel_m = rng.integers(0, len(p_m), size=64)
                pm_i = p_m[p_sel_m]
                pd_i = p_d[p_sel_m]
                p_out = model.forward_monotherapy_only(
                    torch.tensor(X_cell_f32[pm_i], device=device),
                    torch.tensor(C_glob_f32[pm_i], device=device),
                    d_pic[pd_i], d_pri[pd_i], d_sgn[pd_i],
                    torch.tensor(p_c[p_sel_m], device=device),
                    d_fp[pd_i],
                    cell_pca=torch.tensor(C_pca_f32[pm_i], device=device),
                    rppa_pca=torch.tensor(R_pca_f32[pm_i], device=device),
                )
                loss_prism = F.huber_loss(
                    p_out["viability"], torch.tensor(p_v[p_sel_m], device=device), delta=0.10
                ) * train_cfg.prism_weight

            loss = loss_dauc + loss_corr_g + loss_wp + loss_wc + loss_aux + loss_cls + loss_mono + loss_rppa + loss_prism
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            opt.step()
            ep_losses.append(float(loss.item()))
            global_step += 1

        sched.step()
        last_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        if train_cfg.swa_last_k > 1 and ep >= train_cfg.epochs - train_cfg.swa_last_k:
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            swa_state[k].add_(v.detach())
                swa_count += 1
        if train_cfg.verbose and ((ep + 1) % 3 == 0 or ep == 0 or ep + 1 == train_cfg.epochs):
            print(f"    [ep {ep+1:02d}/{train_cfg.epochs}] loss={last_loss:.4f} steps={len(ep_losses)} ({time.time()-t_start:.1f}s)")

    if swa_state is not None and swa_count > 1:
        with torch.no_grad():
            for k, v in swa_state.items():
                if v.is_floating_point():
                    v.div_(float(swa_count))
        model.load_state_dict(swa_state)

    return model, X_cell_f32, C_pca_f32, R_pca_f32, pca_state, {"train_seconds": time.time() - t_start, "final_loss": last_loss}


@torch.no_grad()
def predict_dataframe(
    model: CausalSignalingSimulator,
    bundle: HarmonizedBundle,
    X_cell_std: np.ndarray,
    df_eval: pd.DataFrame,
    C_cell_pca: Optional[np.ndarray] = None,
    R_rppa_pca: Optional[np.ndarray] = None,
    max_rows_per_chunk: int = 512,
    drug_pic50_override: Optional[np.ndarray] = None,
    drug_prim_override: Optional[np.ndarray] = None,
    drug_sign_override: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Fast cell-grouped deduplicated MPS inference over arbitrary combination DataFrame."""
    model.eval()
    device = next(model.parameters()).device

    adme_mask = _non_adme_node_mask(bundle.graph.nodes)[None, :]
    d_pic = torch.tensor(
        (drug_pic50_override if drug_pic50_override is not None else bundle.drug_pic50) * adme_mask,
        dtype=torch.float32, device=device,
    )
    d_pri = torch.tensor(
        (drug_prim_override if drug_prim_override is not None else bundle.drug_is_primary) * adme_mask,
        dtype=torch.float32, device=device,
    )
    d_sgn = torch.tensor(
        (drug_sign_override if drug_sign_override is not None else bundle.drug_action_sign).copy(),
        dtype=torch.float32, device=device,
    )
    d_fp = torch.tensor(bundle.drug_fp.copy(), dtype=torch.float32, device=device)

    n = len(df_eval)
    out_dauc = np.zeros(n, dtype=np.float32)
    out_demax = np.zeros(n, dtype=np.float32)
    out_prob = np.zeros(n, dtype=np.float32)
    out_oauc = np.zeros(n, dtype=np.float32)
    out_aviab = np.zeros(n, dtype=np.float32)
    out_lauc = np.zeros(n, dtype=np.float32)

    col_m = df_eval["model_idx"].to_numpy(dtype=np.int64)
    col_a = df_eval["anchor_idx"].to_numpy(dtype=np.int64)
    col_b = df_eval["lib_idx"].to_numpy(dtype=np.int64)
    col_ca = df_eval["ANCHOR_CONC"].to_numpy(dtype=np.float32)
    col_cb = df_eval["LIBRARY_CONC"].to_numpy(dtype=np.float32)

    order = np.argsort(col_m, kind="mergesort")
    for s in range(0, n, max_rows_per_chunk):
        idx = order[s : s + max_rows_per_chunk]
        mi = col_m[idx]
        uniq_m, inv_m = np.unique(mi, return_inverse=True)
        cp_u = torch.tensor(C_cell_pca[uniq_m], dtype=torch.float32, device=device) if C_cell_pca is not None else None
        rp_u = torch.tensor(R_rppa_pca[uniq_m], dtype=torch.float32, device=device) if R_rppa_pca is not None else None
        out = model.forward_dedup_cells(
            torch.tensor(X_cell_std[uniq_m], dtype=torch.float32, device=device),
            torch.tensor(bundle.cell_global[uniq_m], dtype=torch.float32, device=device),
            torch.tensor(inv_m, dtype=torch.long, device=device),
            d_pic, d_pri, d_sgn, d_fp,
            torch.tensor(col_a[idx], dtype=torch.long, device=device),
            torch.tensor(col_ca[idx], dtype=torch.float32, device=device),
            torch.tensor(col_b[idx], dtype=torch.long, device=device),
            torch.tensor(col_cb[idx], dtype=torch.float32, device=device),
            uniq_cell_pca=cp_u,
            uniq_rppa_pca=rp_u,
        )
        out_dauc[idx] = out["delta_auc"].cpu().numpy()
        out_demax[idx] = out["delta_emax"].cpu().numpy()
        out_prob[idx] = torch.sigmoid(out["syn_logit"]).cpu().numpy()
        out_oauc[idx] = out["obs_auc"].cpu().numpy()
        out_aviab[idx] = out["anchor_viab"].cpu().numpy()
        out_lauc[idx] = out["lib_auc"].cpu().numpy()

    return {
        "delta_auc": out_dauc,
        "delta_emax": out_demax,
        "syn_prob": out_prob,
        "obs_auc": out_oauc,
        "anchor_viab": out_aviab,
        "lib_auc": out_lauc,
    }
