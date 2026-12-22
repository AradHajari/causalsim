"""Leakage-Free Multi-Task Training & Fast Batched Inference for CausalSignalingSimulatorV8.

Supports:
- Track A (Strict GDSC-Orig Only, exact apples-to-apples parity with CausalSim v7)
- Track B (Pan-Cancer Multi-Consortium: GDSC Orig + Bashi 2024 7x7 + O'Neil + AZ-DREAM + NCI-ALMANAC)
- Fold-local standardization of:
  * Per-node 13-channel omics + ProCan DIA-MS proteomics + exact allele masks
  * 64-dim non-proteomics Omics PCA (zero RPPA/ProCan leakage)
  * 32-dim CCLE RPPA PCA + anti-trivial 214-ab RPPA reconstruction head
  * 32-dim ProCan MS Proteomics PCA + anti-trivial 512-protein ProCan reconstruction head
  * Optional Upgrade 4 Foundation-Model cell embeddings (fit strictly on training models)
- Multi-task physics-regularized loss:
  1. Huber + Global Pearson + Within-Pair + Within-Cell Pearson on Bliss `delta_AUC`
  2. MuSyC Decoupled Synergy: Efficacy (`delta_Emax` / beta) + Potency (`delta_Xmid` / alpha)
  3. Binary Synergy BCE + Monotherapy Viability + Leakage-Free PRISM Monotherapy Anchor
  4. Anti-Trivial RPPA + ProCan Mass-Spec Proteomics Reconstruction (with modality dropout)
  5. Self-Pruning Signed Edge L1 Sparsity Penalty (only on non-canonical OmniPath edges)
  6. 5-Epoch Stochastic Weight Averaging (SWA)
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

from simulator.data_v8 import (
    HarmonizedBundleV8,
    standardize_cell_features_v8_fit_transform,
)
from simulator.graph_v8 import CausalSignalingGraphV8
from simulator.model_v8 import CausalSignalingSimulatorV8, SimulatorConfigV8
from simulator.train import (
    _non_adme_node_mask,
    _pearson_loss,
    _within_group_pearson_loss,
    compute_cell_pca_fit_transform,
    compute_rppa_pca_fit_transform,
    standardize_rppa_fit_transform,
)


@dataclass
class TrainConfigV8:
    epochs: int = 18
    batch_size: int = 1024
    cells_per_block: int = 16
    lr: float = 2.4e-3
    weight_decay: float = 3.0e-2
    grad_clip: float = 2.0
    rppa_dropout: float = 0.25
    procan_dropout: float = 0.25
    crispr_dropout: float = 0.15
    use_prism_anchor: bool = True
    use_rppa: bool = True
    use_procan: bool = True
    use_alleles: bool = True
    use_fm_cell: bool = False
    prism_weight: float = 0.35
    rppa_weight: float = 0.18
    procan_weight: float = 0.18
    edge_l1_weight: float = 0.008
    corr_weight: float = 0.08
    within_pair_corr_weight: float = 0.09
    within_cell_corr_weight: float = 0.07
    cls_weight: float = 0.25
    mono_weight: float = 0.45
    aux_delta_weight: float = 0.30
    rank_loss_weight: float = 0.0       # v8.1: pairwise AUC margin loss directly on delta_auc
    tail_pos_boost: float = 0.0         # v8.1: positive-tail Huber weighting (1 + boost * y_syn)
    sec_target_dropout: float = 0.0     # v8.1: drop secondary off-targets during training for OOD drug transfer
    fp_dropout: float = 0.0             # v8.1: drop Morgan FP during training to prevent drug memorization
    edge_gate_lr_mult: float = 1.0      # v8.1: dedicated higher LR for self-pruning edge gates
    swa_last_k: int = 5
    seed: int = 42
    verbose: bool = True


def standardize_matrix_fit_transform(
    mat: np.ndarray,
    obs_mask: np.ndarray,
    train_model_indices: np.ndarray,
    enabled: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly leakage-free per-feature z-scoring fit ONLY on observed training models."""
    if not enabled or mat is None or mat.size == 0:
        return np.zeros_like(mat, dtype=np.float32), np.zeros_like(obs_mask, dtype=np.float32)
    tr = np.unique(train_model_indices)
    obs_tr = tr[obs_mask[tr] > 0.5]
    if len(obs_tr) < 5:
        return mat.astype(np.float32).copy(), obs_mask.astype(np.float32).copy()
    mean = mat[obs_tr].mean(axis=0, keepdims=True)
    std = mat[obs_tr].std(axis=0, keepdims=True) + 1e-3
    out = np.where(obs_mask[:, None] > 0.5, np.clip((mat - mean) / std, -5.0, 5.0), 0.0).astype(np.float32)
    return out, obs_mask.astype(np.float32).copy()


def compute_pca_fit_transform(
    X_std: np.ndarray,
    obs_mask: np.ndarray,
    train_model_indices: np.ndarray,
    n_components: int = 32,
    enabled: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Strictly fold-local PCA fit ONLY on observed training models."""
    M = X_std.shape[0]
    if not enabled:
        return np.zeros((M, n_components), dtype=np.float32), {}
    tr = np.unique(train_model_indices)
    obs_tr = tr[obs_mask[tr] > 0.5]
    if len(obs_tr) < 5:
        return np.zeros((M, n_components), dtype=np.float32), {}
    mean = X_std[obs_tr].mean(axis=0, keepdims=True)
    tr_c = X_std[obs_tr] - mean
    _, _, Vt = np.linalg.svd(tr_c, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    V_k = Vt[:k].T.astype(np.float32)
    proj_tr = tr_c @ V_k
    pc_std = proj_tr.std(axis=0, keepdims=True) + 1e-3
    proj_all = np.where(obs_mask[:, None] > 0.5, np.clip(((X_std - mean) @ V_k) / pc_std, -5.0, 5.0), 0.0).astype(np.float32)
    if k < n_components:
        proj_all = np.pad(proj_all, ((0, 0), (0, n_components - k)), mode="constant")
    state = {"mean": mean.astype(np.float32), "V_k": V_k, "pc_std": pc_std.astype(np.float32), "n_components": np.array([n_components])}
    return np.ascontiguousarray(proj_all, dtype=np.float32), state


def get_best_device() -> torch.device:
    """Select best available accelerator in strict priority: CUDA -> Apple MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model_from_bundle_v8(
    bundle: HarmonizedBundleV8,
    cfg: SimulatorConfigV8,
    graph_override: Optional[CausalSignalingGraphV8] = None,
    device: Optional[torch.device] = None,
) -> CausalSignalingSimulatorV8:
    g = graph_override if graph_override is not None else bundle.graph
    dev = device if device is not None else get_best_device()
    model = CausalSignalingSimulatorV8(
        cfg=cfg,
        adj_act=torch.tensor(g.adj_act, dtype=torch.float32),
        adj_inh=torch.tensor(g.adj_inh, dtype=torch.float32),
        node_driver_role=torch.tensor(bundle.node_driver_role, dtype=torch.float32),
        node_is_allele=torch.tensor(bundle.node_is_allele, dtype=torch.float32),
        node_esm2_emb=torch.tensor(bundle.node_esm2_emb, dtype=torch.float32),
        edge_src=torch.tensor(g.edge_src, dtype=torch.long),
        edge_dst=torch.tensor(g.edge_dst, dtype=torch.long),
        edge_sign=torch.tensor(g.edge_sign, dtype=torch.float32),
        edge_prior_w=torch.tensor(g.edge_prior_w, dtype=torch.float32),
        pro_survival_idx=g.pro_survival_idx,
        pro_death_idx=g.pro_death_idx,
    ).to(dev)
    return model


def train_simulator_v8_fold(
    bundle: HarmonizedBundleV8,
    train_df: pd.DataFrame,
    held_out_models: Sequence[int],
    held_out_drugs: Sequence[int],
    sim_cfg: SimulatorConfigV8,
    train_cfg: TrainConfigV8,
    graph_override: Optional[CausalSignalingGraphV8] = None,
    drug_pic50_override: Optional[np.ndarray] = None,
    drug_prim_override: Optional[np.ndarray] = None,
    drug_sign_override: Optional[np.ndarray] = None,
    drug_dti_pic50_override: Optional[np.ndarray] = None,
    drug_dti_prob_override: Optional[np.ndarray] = None,
    drug_fp_override: Optional[np.ndarray] = None,
) -> Tuple[CausalSignalingSimulatorV8, Dict[str, np.ndarray], Dict[str, float]]:
    """Train CausalSignalingSimulatorV8 strictly on train_df with zero leakage.

    Returns:
      model: trained & SWA-averaged model (eval mode)
      prep_state: dict with fold-local X_std, C_pca, R_pca, P_pca, FM_std, pca_state
      stats: training summary dict
    """
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)
    device = get_best_device()

    tr_models = np.unique(train_df["model_idx"].to_numpy(dtype=np.int64))
    X_cell = standardize_cell_features_v8_fit_transform(
        bundle.cell_node_raw,
        tr_models,
        bundle.node_is_allele,
        use_rppa=train_cfg.use_rppa,
        use_procan=train_cfg.use_procan,
        use_alleles=train_cfg.use_alleles,
    )
    R_std, R_mask = standardize_rppa_fit_transform(
        bundle.rppa_full, bundle.rppa_obs_mask, tr_models, use_rppa=train_cfg.use_rppa
    )
    P_std, P_mask = standardize_matrix_fit_transform(
        bundle.procan_full, bundle.procan_obs_mask, tr_models, enabled=train_cfg.use_procan
    )

    graph = graph_override if graph_override is not None else bundle.graph
    cfg = copy.deepcopy(sim_cfg)
    cfg.num_nodes = graph.num_nodes
    cfg.node_in_dim = X_cell.shape[2]
    cfg.global_in_dim = bundle.cell_global.shape[1]
    cfg.rppa_out_dim = bundle.rppa_full.shape[1]
    cfg.procan_out_dim = bundle.procan_full.shape[1]
    cfg.esm2_in_dim = bundle.node_esm2_emb.shape[1]
    if not train_cfg.use_rppa:
        cfg.use_rppa_head = False
        cfg.use_rppa_in = False
    if not train_cfg.use_procan:
        cfg.use_procan_head = False
        cfg.use_procan_in = False
    if not train_cfg.use_alleles:
        cfg.use_allele_isolation = False

    C_pca, pca_state = compute_cell_pca_fit_transform(
        X_cell, bundle.cell_global, tr_models, n_components=cfg.cell_pca_dim
    )
    R_pca = compute_rppa_pca_fit_transform(
        R_std, R_mask, tr_models, n_components=cfg.rppa_pca_dim, use_rppa=train_cfg.use_rppa
    )
    P_pca, procan_pca_state = compute_pca_fit_transform(
        P_std, P_mask, tr_models, n_components=cfg.procan_pca_dim, enabled=train_cfg.use_procan
    )

    FM_std = None
    fm_pca_state = None
    if train_cfg.use_fm_cell and bundle.fm_cell_emb is not None and bundle.fm_obs_mask is not None:
        FM_raw, _ = standardize_matrix_fit_transform(
            bundle.fm_cell_emb, bundle.fm_obs_mask, tr_models, enabled=True
        )
        FM_std, fm_pca_state = compute_pca_fit_transform(
            FM_raw, bundle.fm_obs_mask, tr_models, n_components=32, enabled=True
        )
        cfg.use_fm_cell = True
        cfg.fm_in_dim = FM_std.shape[1]
    else:
        cfg.use_fm_cell = False
        cfg.fm_in_dim = 0

    model = build_model_from_bundle_v8(bundle, cfg, graph_override=graph, device=device)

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
    d_dti_pic = torch.tensor(
        (drug_dti_pic50_override if drug_dti_pic50_override is not None else bundle.drug_dti_pic50) * adme_mask,
        dtype=torch.float32, device=device,
    )
    d_dti_pr = torch.tensor(
        (drug_dti_prob_override if drug_dti_prob_override is not None else bundle.drug_dti_prob) * adme_mask,
        dtype=torch.float32, device=device,
    )
    d_fp = torch.tensor(
        (drug_fp_override if drug_fp_override is not None else bundle.drug_fp).copy(),
        dtype=torch.float32, device=device,
    )

    col_m = train_df["model_idx"].to_numpy(dtype=np.int64)
    col_a = train_df["anchor_idx"].to_numpy(dtype=np.int64)
    col_b = train_df["lib_idx"].to_numpy(dtype=np.int64)
    col_pair_id = pd.factorize(train_df["PAIR_KEY"])[0].astype(np.int64)
    col_ca = train_df["ANCHOR_CONC"].to_numpy(dtype=np.float32)
    col_cb = train_df["LIBRARY_CONC"].to_numpy(dtype=np.float32)
    col_dauc = train_df["SYNERGY_DELTA_AUC"].to_numpy(dtype=np.float32)
    col_demax = train_df["SYNERGY_DELTA_EMAX"].to_numpy(dtype=np.float32) if "SYNERGY_DELTA_EMAX" in train_df.columns else np.zeros(len(train_df), dtype=np.float32)
    col_dxmid = np.clip(train_df["SYNERGY_DELTA_XMID"].to_numpy(dtype=np.float32), -6.0, 6.0) / 3.0 if "SYNERGY_DELTA_XMID" in train_df.columns else np.zeros(len(train_df), dtype=np.float32)
    col_oauc = train_df["SYNERGY_OBS_AUC"].to_numpy(dtype=np.float32) if "SYNERGY_OBS_AUC" in train_df.columns else np.full(len(train_df), np.nan, dtype=np.float32)
    col_aviab = train_df["ANCHOR_VIABILITY"].to_numpy(dtype=np.float32) if "ANCHOR_VIABILITY" in train_df.columns else np.full(len(train_df), np.nan, dtype=np.float32)
    col_lauc = train_df["LIBRARY_AUC"].to_numpy(dtype=np.float32) if "LIBRARY_AUC" in train_df.columns else np.full(len(train_df), np.nan, dtype=np.float32)
    col_lemax = train_df["LIBRARY_EMAX"].to_numpy(dtype=np.float32) if "LIBRARY_EMAX" in train_df.columns else np.full(len(train_df), np.nan, dtype=np.float32)
    col_syn = train_df["Synergy"].to_numpy(dtype=np.float32)
    col_cid = train_df["consortium_id"].to_numpy(dtype=np.int64) if "consortium_id" in train_df.columns else np.zeros(len(train_df), dtype=np.int64)
    col_has_mono = (~np.isnan(col_aviab) & ~np.isnan(col_lauc)).astype(np.float32)
    col_aviab = np.nan_to_num(col_aviab, nan=0.8)
    col_lauc = np.nan_to_num(col_lauc, nan=0.8)
    col_lemax = np.nan_to_num(col_lemax, nan=0.6)
    col_oauc = np.nan_to_num(col_oauc, nan=0.6)

    # Full-coverage 4-view cell-grouped batching (visits 100% of unique (PAIR_KEY, model_idx) pairs every epoch!)
    pair_cell_key = col_pair_id.astype(np.int64) * 100_000 + col_m.astype(np.int64)
    epoch_views: List[Dict[int, np.ndarray]] = []
    n_rows = len(train_df)
    for _ in range(4):
        perm = rng.permutation(n_rows)
        keys_p = pair_cell_key[perm]
        _, first_pos = np.unique(keys_p, return_index=True)
        sel_rows = perm[first_pos]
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

    X_cell_t = torch.tensor(X_cell, dtype=torch.float32, device=device)
    cell_g_t = torch.tensor(bundle.cell_global, dtype=torch.float32, device=device)
    C_pca_t = torch.tensor(C_pca, dtype=torch.float32, device=device)
    R_pca_t = torch.tensor(R_pca, dtype=torch.float32, device=device)
    P_pca_t = torch.tensor(P_pca, dtype=torch.float32, device=device)
    R_std_t = torch.tensor(R_std, dtype=torch.float32, device=device)
    R_mask_t = torch.tensor(R_mask, dtype=torch.float32, device=device)
    P_std_t = torch.tensor(P_std, dtype=torch.float32, device=device)
    P_mask_t = torch.tensor(P_mask, dtype=torch.float32, device=device)
    FM_t = torch.tensor(FM_std, dtype=torch.float32, device=device) if FM_std is not None else None

    edge_lr_mult = float(getattr(train_cfg, "edge_gate_lr_mult", 1.0))
    if model.edge_gate_logits is not None and edge_lr_mult != 1.0:
        edge_params = [model.edge_gate_logits]
        other_params = [p for n, p in model.named_parameters() if n != "edge_gate_logits"]
        opt = torch.optim.AdamW(
            [
                {"params": other_params, "lr": train_cfg.lr, "weight_decay": train_cfg.weight_decay},
                {"params": edge_params, "lr": train_cfg.lr * edge_lr_mult, "weight_decay": 0.0},
            ]
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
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
                uc_fm = FM_t[um_t] if FM_t is not None else None

                # Modality dropout for robust generalization to unprofiled patients & clinical panels!
                if train_cfg.rppa_dropout > 0.0:
                    drop_r = (torch.rand(len(uniq_m), device=device) < train_cfg.rppa_dropout).float()
                    keep_r = 1.0 - drop_r
                    uc_node[:, :, 5] *= keep_r.unsqueeze(1)
                    uc_node[:, :, 6] *= keep_r.unsqueeze(1)
                    uc_node[:, :, 11] *= keep_r.unsqueeze(1)
                    uc_rppa_pca *= keep_r.unsqueeze(1)
                if train_cfg.procan_dropout > 0.0:
                    drop_p = (torch.rand(len(uniq_m), device=device) < train_cfg.procan_dropout).float()
                    keep_p = 1.0 - drop_p
                    uc_node[:, :, 7] *= keep_p.unsqueeze(1)
                    uc_node[:, :, 12] *= keep_p.unsqueeze(1)
                    uc_procan_pca *= keep_p.unsqueeze(1)
                if train_cfg.crispr_dropout > 0.0:
                    drop_c = (torch.rand(len(uniq_m), device=device) < train_cfg.crispr_dropout).float()
                    keep_c = 1.0 - drop_c
                    uc_node[:, :, 4] *= keep_c.unsqueeze(1)
                    uc_node[:, :, 10] *= keep_c.unsqueeze(1)

                # Drug-OOD augmentation: secondary off-target dropout & Morgan FP dropout (never drops primary targets!)
                d_pic_step = d_pic
                d_fp_step = d_fp
                sec_do = float(getattr(train_cfg, "sec_target_dropout", 0.0))
                if sec_do > 0.0:
                    keep_sec = (torch.rand_like(d_pic) >= sec_do).float()
                    d_pic_step = d_pic * torch.maximum(d_pri, keep_sec)
                fp_do = float(getattr(train_cfg, "fp_dropout", 0.0))
                if fp_do > 0.0:
                    keep_fp = (torch.rand(d_fp.shape[0], 1, device=device) >= fp_do).float()
                    d_fp_step = d_fp * keep_fp

                # Exact symmetric orientation randomization during training
                swap = rng.random(len(b_idx)) < 0.5
                ba = np.where(swap, col_b[b_idx], col_a[b_idx])
                bb = np.where(swap, col_a[b_idx], col_b[b_idx])
                ca = np.where(swap, col_cb[b_idx], col_ca[b_idx])
                cb = np.where(swap, col_ca[b_idx], col_cb[b_idx])

                a_t = torch.tensor(ba, dtype=torch.long, device=device)
                b_t = torch.tensor(bb, dtype=torch.long, device=device)
                ca_t = torch.tensor(ca, dtype=torch.float32, device=device)
                cb_t = torch.tensor(cb, dtype=torch.float32, device=device)
                cid_t = torch.tensor(col_cid[b_idx], dtype=torch.long, device=device) if cfg.num_consortia > 1 else None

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
                    uniq_fm_emb=uc_fm,
                    drug_dti_pic50_all=d_dti_pic if cfg.use_dti_blend else None,
                    drug_dti_prob_all=d_dti_pr if cfg.use_dti_blend else None,
                    consortium_id=cid_t,
                )

                # 1. Primary Bliss delta_AUC (optional positive-tail weighting) + global/within-pair/within-cell Pearson
                t_boost = float(getattr(train_cfg, "tail_pos_boost", 0.0))
                if t_boost > 0.0:
                    w_tail = 1.0 + t_boost * y_syn
                    loss_dauc = (F.smooth_l1_loss(out["delta_auc"], y_dauc, beta=0.04, reduction="none") * w_tail).mean() * 20.0
                else:
                    loss_dauc = F.smooth_l1_loss(out["delta_auc"], y_dauc, beta=0.04) * 20.0
                loss_corr = _pearson_loss(out["delta_auc"], y_dauc)
                _, wp_inv = np.unique(col_pair_id[b_idx], return_inverse=True)
                wp_inv_t = torch.tensor(wp_inv, dtype=torch.long, device=device)
                loss_wp = _within_group_pearson_loss(out["delta_auc"], y_dauc, wp_inv_t, int(wp_inv.max()) + 1, min_count=4)
                loss_wc = _within_group_pearson_loss(out["delta_auc"], y_dauc, inv_t, len(uniq_m), min_count=6)

                # Differentiable Pairwise Margin AUC Ranking Loss directly on biophysical delta_auc
                rk_w = float(getattr(train_cfg, "rank_loss_weight", 0.0))
                if rk_w > 0.0:
                    pos_m = y_syn > 0.5
                    neg_m = ~pos_m
                    if pos_m.sum() >= 2 and neg_m.sum() >= 8:
                        p_pos = out["delta_auc"][pos_m]
                        p_neg = out["delta_auc"][neg_m]
                        # Subsample negatives up to 256 for ultra-fast O(P * 256) pairwise ranking
                        if p_neg.shape[0] > 256:
                            sel_n = torch.randperm(p_neg.shape[0], device=device)[:256]
                            p_neg = p_neg[sel_n]
                        diff_pn = p_pos.unsqueeze(1) - p_neg.unsqueeze(0)
                        loss_rank = F.softplus((0.06 - diff_pn) * 18.0).mean()
                    else:
                        loss_rank = torch.tensor(0.0, device=device)
                else:
                    loss_rank = torch.tensor(0.0, device=device)

                # 2. MuSyC decoupled Efficacy (delta_emax) + Potency (delta_xmid) + Binary Synergy BCE
                loss_demax = F.smooth_l1_loss(out["delta_emax"], y_demax, beta=0.05) * 10.0
                loss_dxmid = F.smooth_l1_loss(out["delta_xmid"], y_dxmid, beta=0.15) * 2.0
                loss_cls = F.binary_cross_entropy_with_logits(out["syn_logit"], y_syn, pos_weight=pos_weight)

                # 3. Monotherapy & observed combination viability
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

                # 4. Anti-Trivial RPPA & ProCan Mass-Spec Proteomics Reconstruction Losses
                if "rppa_pred_uniq" in out and train_cfg.use_rppa:
                    rm = R_mask_t[um_t]
                    if rm.sum() > 0.5:
                        r_mse = ((out["rppa_pred_uniq"] - R_std_t[um_t]) ** 2).mean(dim=-1)
                        loss = loss + train_cfg.rppa_weight * (r_mse * rm).sum() / rm.sum().clamp(min=1.0)
                if "procan_pred_uniq" in out and train_cfg.use_procan:
                    pm = P_mask_t[um_t]
                    if pm.sum() > 0.5:
                        p_mse = ((out["procan_pred_uniq"] - P_std_t[um_t]) ** 2).mean(dim=-1)
                        loss = loss + train_cfg.procan_weight * (p_mse * pm).sum() / pm.sum().clamp(min=1.0)

                # 5. Self-Pruning Signed Edge L1 Sparsity Regularization
                if "edge_sparsity_loss" in out and cfg.use_edge_pruning and train_cfg.edge_l1_weight > 0:
                    loss = loss + train_cfg.edge_l1_weight * out["edge_sparsity_loss"]

                # 6. Leakage-Free PRISM Monotherapy Anchor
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
                        fm_emb=FM_t[pm_t] if FM_t is not None else None,
                        dti_pic50=d_dti_pic[pd_t] if cfg.use_dti_blend else None,
                        dti_prob=d_dti_pr[pd_t] if cfg.use_dti_blend else None,
                    )
                    loss = loss + train_cfg.prism_weight * F.smooth_l1_loss(m_out["viability"], pv_t, beta=0.08)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                opt.step()
                ep_losses.append(float(loss.item()))

        sched.step()
        last_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        if ep >= train_cfg.epochs - train_cfg.swa_last_k:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if train_cfg.verbose and (ep in (0, 4, 9, 13, train_cfg.epochs - 1)):
            pruned_pct = 0.0
            if model.edge_gate_logits is not None:
                with torch.no_grad():
                    g_e = torch.sigmoid(model.edge_gate_logits)
                    non_can = model.edge_is_canonical < 0.5
                    pruned_pct = float((g_e[non_can] < 0.35).float().mean().item()) * 100.0
            print(f"  [Ep {ep+1:2d}/{train_cfg.epochs}] loss={last_loss:.4f} pruned_edges={pruned_pct:.1f}% ({time.time()-t0:.1f}s)", flush=True)

    # Apply Stochastic Weight Averaging (SWA)
    if len(swa_states) >= 2:
        avg_sd = {}
        for k in swa_states[0].keys():
            if swa_states[0][k].is_floating_point():
                avg_sd[k] = torch.stack([sd[k] for sd in swa_states], dim=0).mean(dim=0)
            else:
                avg_sd[k] = swa_states[-1][k]
        model.load_state_dict(avg_sd)
    model.eval()

    prep_state = {
        "X_std": X_cell,
        "C_pca": C_pca,
        "R_pca": R_pca,
        "P_pca": P_pca,
        "FM_std": FM_std,
        "pca_state": pca_state,
        "procan_pca_state": procan_pca_state,
    }
    stats = {"train_seconds": float(time.time() - t0), "final_loss": last_loss}
    return model, prep_state, stats


@torch.no_grad()
def predict_dataframe_v8(
    model: CausalSignalingSimulatorV8,
    bundle: HarmonizedBundleV8,
    prep_state: Dict[str, np.ndarray],
    df_eval: pd.DataFrame,
    batch_size: int = 2048,
    drug_pic50_override: Optional[np.ndarray] = None,
    drug_prim_override: Optional[np.ndarray] = None,
    drug_sign_override: Optional[np.ndarray] = None,
    drug_dti_pic50_override: Optional[np.ndarray] = None,
    drug_dti_prob_override: Optional[np.ndarray] = None,
    drug_fp_override: Optional[np.ndarray] = None,
    consortium_id_default: int = 0,
) -> Dict[str, np.ndarray]:
    """Fast deduplicated batch inference returning Bliss delta_auc, MuSyC delta_emax/delta_xmid, syn_prob, obs_auc."""
    model.eval()
    device = next(model.parameters()).device
    adme_mask = _non_adme_node_mask(bundle.graph.nodes)[None, :]

    d_pic = torch.tensor((drug_pic50_override if drug_pic50_override is not None else bundle.drug_pic50) * adme_mask, dtype=torch.float32, device=device)
    d_pri = torch.tensor((drug_prim_override if drug_prim_override is not None else bundle.drug_is_primary) * adme_mask, dtype=torch.float32, device=device)
    d_sgn = torch.tensor((drug_sign_override if drug_sign_override is not None else bundle.drug_action_sign).copy(), dtype=torch.float32, device=device)
    d_dti_pic = torch.tensor((drug_dti_pic50_override if drug_dti_pic50_override is not None else bundle.drug_dti_pic50) * adme_mask, dtype=torch.float32, device=device)
    d_dti_pr = torch.tensor((drug_dti_prob_override if drug_dti_prob_override is not None else bundle.drug_dti_prob) * adme_mask, dtype=torch.float32, device=device)
    d_fp = torch.tensor((drug_fp_override if drug_fp_override is not None else bundle.drug_fp).copy(), dtype=torch.float32, device=device)

    X_t = torch.tensor(prep_state["X_std"], dtype=torch.float32, device=device)
    cg_t = torch.tensor(bundle.cell_global, dtype=torch.float32, device=device)
    cp_t = torch.tensor(prep_state["C_pca"], dtype=torch.float32, device=device) if prep_state.get("C_pca") is not None else None
    rp_t = torch.tensor(prep_state["R_pca"], dtype=torch.float32, device=device) if prep_state.get("R_pca") is not None else None
    pp_t = torch.tensor(prep_state["P_pca"], dtype=torch.float32, device=device) if prep_state.get("P_pca") is not None else None
    fm_t = torch.tensor(prep_state["FM_std"], dtype=torch.float32, device=device) if prep_state.get("FM_std") is not None else None

    col_m = df_eval["model_idx"].to_numpy(dtype=np.int64)
    col_a = df_eval["anchor_idx"].to_numpy(dtype=np.int64)
    col_b = df_eval["lib_idx"].to_numpy(dtype=np.int64)
    col_ca = df_eval["ANCHOR_CONC"].to_numpy(dtype=np.float32)
    col_cb = df_eval["LIBRARY_CONC"].to_numpy(dtype=np.float32)
    col_cid = df_eval["consortium_id"].to_numpy(dtype=np.int64) if "consortium_id" in df_eval.columns else np.full(len(df_eval), consortium_id_default, dtype=np.int64)

    n = len(df_eval)
    out_dauc = np.zeros(n, dtype=np.float32)
    out_demax = np.zeros(n, dtype=np.float32)
    out_dxmid = np.zeros(n, dtype=np.float32)
    out_prob = np.zeros(n, dtype=np.float32)
    out_oauc = np.zeros(n, dtype=np.float32)

    # Group by cell line for maximal deduplication speed
    order = np.argsort(col_m)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        bm = col_m[idx]
        uniq_m, inv_m = np.unique(bm, return_inverse=True)
        um_t = torch.tensor(uniq_m, dtype=torch.long, device=device)
        inv_t = torch.tensor(inv_m, dtype=torch.long, device=device)
        cid_t = torch.tensor(col_cid[idx], dtype=torch.long, device=device) if model.cfg.num_consortia > 1 else None

        res = model.forward_dedup_cells(
            X_t[um_t], cg_t[um_t], inv_t,
            d_pic, d_pri, d_sgn, d_fp,
            torch.tensor(col_a[idx], dtype=torch.long, device=device),
            torch.tensor(col_ca[idx], dtype=torch.float32, device=device),
            torch.tensor(col_b[idx], dtype=torch.long, device=device),
            torch.tensor(col_cb[idx], dtype=torch.float32, device=device),
            uniq_cell_pca=cp_t[um_t] if cp_t is not None else None,
            uniq_rppa_pca=rp_t[um_t] if rp_t is not None else None,
            uniq_procan_pca=pp_t[um_t] if pp_t is not None else None,
            uniq_fm_emb=fm_t[um_t] if fm_t is not None else None,
            drug_dti_pic50_all=d_dti_pic if model.cfg.use_dti_blend else None,
            drug_dti_prob_all=d_dti_pr if model.cfg.use_dti_blend else None,
            consortium_id=cid_t,
        )
        out_dauc[idx] = res["delta_auc"].cpu().numpy()
        out_demax[idx] = res["delta_emax"].cpu().numpy()
        out_dxmid[idx] = res["delta_xmid"].cpu().numpy()
        out_prob[idx] = torch.sigmoid(res["syn_logit"]).cpu().numpy()
        out_oauc[idx] = res["obs_auc"].cpu().numpy()

    return {
        "delta_auc": out_dauc,
        "delta_emax": out_demax,
        "delta_xmid": out_dxmid,
        "syn_prob": out_prob,
        "obs_auc": out_oauc,
    }
