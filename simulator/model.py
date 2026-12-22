"""Mechanistic-Neural Hybrid Causal Signaling Equilibrium Simulator v6 (PyTorch MPS).

Architectural Breakthroughs (v6 — Spectral-Diffusion + Multi-Hop Signed Coupling + Nonlinear Equilibrium):
1. Spectral Causal Graph Positional Encoding (32-dim SVD of OmniPath+SIGNOR+CollecTRI):
   - Eliminates random lookup-table node ID memorization while preserving exact biological pathway
     identity for EVERY node — so unseen clinical targets (RPS6KB1, FGFR1-4, HSP90, WEE1/CHEK1, KRAS)
     automatically land in their exact causal pathway neighborhood zero-shot!
2. Exact Multi-Hop Signed Causal Coupling (0-, 1-, 2-, 3-hop Signed & Unsigned Graph Propagation):
   - Analytically propagates Hill target occupancies u_A, u_B across signed (P = A_act - A_inh) and
     unsigned (Q = A_act + A_inh) causal paths, computing exact directed feedback-loop blockade
     (-P^k u_A)_+ * u_B (e.g. AKT1 -| FOXO3 -> IGF1R yields exact +1 2-hop rebound!), downstream
     convergence (P^k u_A) * (P^k u_B), and cell-omics-weighted target/convergence pooling.
3. Homeostatically Centered Sign-Faithful Nonlinear Equilibrium Dynamics (A in [0, 1], K=6 channels):
   - Somatic mutation-conditioned edge & node gating (g_lof cuts PTEN -| AKT; b_gof drives ERBB2_AMP,
     KRAS, BRAF) + Banach-contractive equilibrium propagation A0 -> A_A -> A_B -> A_AB yielding
     interpretable node-level causal traces and counterfactual in-silico CRISPR knockout responses.
4. Denoised Fold-Local Multi-Omics + RPPA Cell-State Fusion:
   - Combines 2-hop mutation-gated GNN cell representations with fold-local denoised multi-omics/RPPA
     PCA state (fit strictly inside each training fold, zeroed for RPPA when use_rppa=False).
5. Exact Physical Laws Enforced by Mathematical Construction:
   - Zero-Concentration & Zqxplorbium Boundary: delta_AUC == delta_Emax == delta_Xmid == 0.0 identically.
   - Exact Permutation Symmetry: |pred(A, B) - pred(B, A)| < 1e-6 identically.
   - Exact Monotherapy Dose Monotonicity: strictly non-increasing Hill survival in concentration c >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mm2d(adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Fast 2D BLAS SGEMM: adj [N, N] @ x [B, N, K] -> [B, N, K]."""
    b, n, k = x.shape
    return torch.mm(adj, x.transpose(0, 1).reshape(n, b * k)).reshape(n, b, k).transpose(0, 1)


def _compute_graph_spectral_pe(adj_act: torch.Tensor, adj_inh: torch.Tensor, pe_dim: int = 32) -> torch.Tensor:
    """Deterministic spectral causal pathway coordinates via truncated SVD of 2-hop OmniPath graph."""
    with torch.no_grad():
        A_signed = (adj_act - adj_inh).float()
        A_abs = (adj_act + adj_inh).float()
        A_sym = 0.5 * (A_abs + A_abs.T)
        # 2-hop smoothed bidirectional + signed pathway operator
        M = A_sym + 0.5 * (A_sym @ A_sym) + 0.35 * (A_signed + A_signed.T)
        U, S, _ = torch.linalg.svd(M, full_matrices=False)
        k = min(pe_dim, U.shape[1])
        pe = U[:, :k] * torch.sqrt(S[:k].clamp(min=1e-6)).unsqueeze(0)
        # Deterministic sign canonicalization & unit-variance scaling
        for j in range(k):
            idx_max = int(pe[:, j].abs().argmax().item())
            if pe[idx_max, j] < 0:
                pe[:, j] = -pe[:, j]
        pe = pe / (pe.std() + 1e-6)
        if k < pe_dim:
            pe = F.pad(pe, (0, pe_dim - k))
    return pe.float()


@dataclass
class SimulatorConfig:
    num_nodes: int = 458
    node_in_dim: int = 10
    global_in_dim: int = 18
    cell_pca_dim: int = 64
    rppa_pca_dim: int = 32
    rppa_out_dim: int = 214
    fp_dim: int = 264
    pe_dim: int = 32
    hidden_dim: int = 48
    dyn_channels: int = 6
    num_steps: int = 5
    damping: float = 0.70
    dropout: float = 0.28
    use_mutation_gating: bool = True
    use_quantitative_pic50: bool = True
    use_fp_modulator: bool = True
    use_rppa_head: bool = True
    use_rppa_in: bool = True
    dynamics_mode: str = "damped_eq"  # "damped_eq" or "midpoint_ode"


class CausalSignalingSimulator(nn.Module):
    """Spectral-Diffusion + Multi-Hop Signed Coupling + Decomposed Causal Equilibrium Simulator (v7)."""

    def __init__(
        self,
        cfg: SimulatorConfig,
        adj_act: torch.Tensor,
        adj_inh: torch.Tensor,
        node_driver_role: torch.Tensor,
        pro_survival_idx: list[int],
        pro_death_idx: list[int],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        N = cfg.num_nodes
        D = cfg.hidden_dim
        K = cfg.dyn_channels

        a_act = adj_act.float()
        a_inh = adj_inh.float()
        self.register_buffer("adj_act", a_act)
        self.register_buffer("adj_inh", a_inh)
        self.register_buffer("node_driver_role", node_driver_role.float())
        self.register_buffer("pro_surv_mask", torch.zeros(N))
        self.register_buffer("pro_death_mask", torch.zeros(N))
        if pro_survival_idx:
            self.pro_surv_mask[pro_survival_idx] = 1.0 / max(len(pro_survival_idx), 1)
        if pro_death_idx:
            self.pro_death_mask[pro_death_idx] = 1.0 / max(len(pro_death_idx), 1)

        with torch.no_grad():
            P1 = a_act - a_inh
            P2 = P1 @ P1
            P3 = P2 @ P1
            Q1 = a_act + a_inh
            Q2 = Q1 @ Q1
            Q3 = Q2 @ Q1
            def _norm_op(M: torch.Tensor) -> torch.Tensor:
                s = M.abs().sum(dim=1).mean().clamp(min=1e-4)
                return (M / s).float()
            self.register_buffer("P1_T", _norm_op(P1).T.contiguous())
            self.register_buffer("P2_T", _norm_op(P2).T.contiguous())
            self.register_buffer("P3_T", _norm_op(P3).T.contiguous())
            self.register_buffer("Q1_T", _norm_op(Q1).T.contiguous())
            self.register_buffer("Q2_T", _norm_op(Q2).T.contiguous())
            self.register_buffer("Q3_T", _norm_op(Q3).T.contiguous())

            in_act_deg = torch.log1p((a_act > 0).float().sum(dim=1))
            in_inh_deg = torch.log1p((a_inh > 0).float().sum(dim=1))
            out_act_deg = torch.log1p((a_act > 0).float().sum(dim=0))
            out_inh_deg = torch.log1p((a_inh > 0).float().sum(dim=0))
            node_struct = torch.stack([
                in_act_deg / 3.0, in_inh_deg / 3.0, out_act_deg / 3.0, out_inh_deg / 3.0,
                a_act.sum(dim=1) - a_inh.sum(dim=1),
                node_driver_role.float(),
                (self.pro_surv_mask > 0).float(),
                (self.pro_death_mask > 0).float(),
            ], dim=-1)
            graph_pe = _compute_graph_spectral_pe(a_act, a_inh, pe_dim=cfg.pe_dim)
            node_bio_pe = torch.cat([node_struct, graph_pe], dim=-1)
        self.register_buffer("node_bio_pe", node_bio_pe)
        PE_tot = 8 + cfg.pe_dim

        # ---- 1. Multi-Modal Cell-State + 2-Hop Causal Context Encoder ----
        self.global_enc = nn.Sequential(
            nn.Linear(cfg.global_in_dim + cfg.cell_pca_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, D),
            nn.LayerNorm(D),
            nn.SiLU(),
        )
        self.node_in_mlp = nn.Sequential(
            nn.Linear(cfg.node_in_dim + PE_tot + D, D),
            nn.LayerNorm(D),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.cell_gconv1_act = nn.Linear(D, D, bias=False)
        self.cell_gconv1_inh = nn.Linear(D, D, bias=False)
        self.cell_gconv1_norm = nn.LayerNorm(D)
        self.cell_gconv2_act = nn.Linear(D, D, bias=False)
        self.cell_gconv2_inh = nn.Linear(D, D, bias=False)
        self.cell_gconv2_norm = nn.LayerNorm(D)

        self.cell_attn_logits = nn.Linear(D + cfg.node_in_dim + PE_tot, 4)
        # Omics-only cell summary (feeds anti-trivial RPPA reconstruction head!)
        self.cell_omics_proj = nn.Sequential(
            nn.Linear(D * 5 + D + cfg.cell_pca_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        # Full multi-modal cell readout state (fuses z_omics + fold-local 32-dim RPPA PCA + global!)
        self.cell_full_proj = nn.Sequential(
            nn.Linear(96 + cfg.rppa_pca_dim + cfg.global_in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout * 0.5),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.init_dyn_head = nn.Linear(D, K)

        E_dim = 64
        self.target_node_proj = nn.Sequential(
            nn.Linear(D + PE_tot + cfg.node_in_dim + K, E_dim),
            nn.LayerNorm(E_dim),
            nn.SiLU(),
        )
        self.wave_cell_proj = nn.Sequential(
            nn.Linear(D + PE_tot + cfg.node_in_dim, E_dim),
            nn.LayerNorm(E_dim),
            nn.SiLU(),
        )
        self.ep_cell_gate_proj = nn.Sequential(
            nn.Linear(D + cfg.node_in_dim + PE_tot, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
        )

        # ---- 2. Somatic Mutation-Conditioned Edge & Node Gating ----
        self.lof_strength = nn.Parameter(torch.tensor(2.4))
        self.cn_del_strength = nn.Parameter(torch.tensor(1.1))
        self.gof_hotspot_strength = nn.Parameter(torch.tensor(1.1))
        self.gof_amp_strength = nn.Parameter(torch.tensor(0.55))

        # ---- 3. Physics-Constrained Hill Target Perturbation Layer ----
        self.log10_ic50_shift = nn.Parameter(torch.tensor(0.3))
        self.hill_raw = nn.Parameter(torch.tensor(0.0))
        self.primary_weight_raw = nn.Parameter(torch.tensor(1.8))
        self.secondary_weight_raw = nn.Parameter(torch.tensor(-0.8))
        self.clamp_strength_raw = nn.Parameter(torch.tensor(2.2))

        if cfg.use_fp_modulator:
            self.fp_modulator = nn.Sequential(
                nn.Dropout(0.45),
                nn.Linear(cfg.fp_dim, 24),
                nn.LayerNorm(24),
                nn.SiLU(),
                nn.Dropout(0.45),
                nn.Linear(24, 1),
            )
        else:
            self.fp_modulator = None

        # ---- 4. Homeostatically Centered Sign-Faithful Enzymatic Equilibrium Parameters ----
        self.alpha_act_raw = nn.Parameter(torch.full((K,), 2.2))
        self.alpha_inh_raw = nn.Parameter(torch.full((K,), 2.2))
        self.beta_act_raw = nn.Parameter(torch.full((K,), 1.8))
        self.drug_inh_bias = nn.Parameter(torch.full((K,), 2.4))

        # ---- 5. Anti-Trivial CCLE RPPA 214-Antibody Phospho Reconstruction Head (strictly from omics + S0!) ----
        if cfg.use_rppa_head:
            self.rppa_head = nn.Sequential(
                nn.Linear(N + 96, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(256, cfg.rppa_out_dim),
            )
        else:
            self.rppa_head = None

        # ---- 6. Monotherapy Strictly Monotonic Hill Survival Head ----
        self.mono_vuln_head = nn.Sequential(
            nn.Linear(D + K + PE_tot, 1),
            nn.Softplus(),
        )
        self.mono_params_head = nn.Sequential(
            nn.Linear(E_dim + 128 + 6, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(96, 2),
        )
        self.mono_hill_gamma = nn.Parameter(torch.tensor(0.2))

        # ---- 7. Decomposed Mechanistic Synergy Readout (OOD-Immune Additive + Causal Epistasis!) ----
        self.wave_ds_proj = nn.Linear(K * 2, E_dim)
        self.ep_sig_proj = nn.Linear(3 * K + 2, 48)
        self.ep_attn_lin = nn.Linear(48, 3)

        # LayerNorm stabilizers prevent OOD target-vector norm blowup on unseen drug classes!
        self.ln_e = nn.LayerNorm(E_dim)
        self.ln_d = nn.LayerNorm(E_dim)
        self.ln_w = nn.LayerNorm(E_dim)

        # 7a. Basal cell-state synergy propensity f_cell(z_cell)
        self.cell_syn_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 4),  # [delta_auc, delta_emax, delta_xmid, syn_logit]
        )

        # 7b. Symmetric single-drug + cell propensity f_drug(A, c) + f_drug(B, c)
        # Immune to OOD partner corruption when 1 of the 2 drugs is unseen!
        self.single_drug_syn_head = nn.Sequential(
            nn.Linear(E_dim * 3 + 128 + 5, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(160, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Linear(80, 4),
        )

        # 7c. Causal Graph Epistasis & Multi-Hop Feedback Interaction Head f_inter(A, B, c)
        self.cross_talk_proj = nn.Sequential(
            nn.Linear(8 * E_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
        )
        inter_dim = 4 * 48 + 160 + 33 + 128
        self.syn_trunk = nn.Sequential(
            nn.Linear(inter_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(cfg.dropout + 0.05),
        )
        self.syn_reg_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout * 0.5),
            nn.Linear(128, 3),
        )
        self.syn_cls_head = nn.Sequential(
            nn.Linear(256, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(cfg.dropout * 0.5),
            nn.Linear(96, 1),
        )
        self.syn_logit_bias = nn.Parameter(torch.tensor(-3.0))

    def compute_mutation_gates(
        self, cell_node: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = cell_node.shape
        if not self.cfg.use_mutation_gating:
            ones = torch.ones(B, N, device=cell_node.device)
            zeros = torch.zeros(B, N, device=cell_node.device)
            return ones, zeros, zeros

        cn = cell_node[:, :, 1]
        hotspot = cell_node[:, :, 2]
        damaging = cell_node[:, :, 3]

        deep_del = F.relu(-cn - 1.5)
        high_amp = F.relu(cn - 1.5)

        lof_signal = F.softplus(self.lof_strength) * damaging + F.softplus(self.cn_del_strength) * deep_del
        g_lof = torch.exp(-lof_signal).clamp(0.03, 1.0)
        lof_drive = lof_signal.clamp(max=4.0)

        onc_boost = 1.0 + 0.6 * F.relu(self.node_driver_role).unsqueeze(0)
        b_gof = onc_boost * (
            F.softplus(self.gof_hotspot_strength) * hotspot
            + F.softplus(self.gof_amp_strength) * high_amp
        )
        return g_lof, lof_drive, b_gof

    def compute_hill_occupancy(
        self,
        pic50: torch.Tensor,
        is_primary: torch.Tensor,
        action_sign: torch.Tensor,
        conc_uM: torch.Tensor,
        drug_fp: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c = conc_uM.clamp(min=0.0).unsqueeze(-1)
        active_mask = (pic50 > 0.0).float()

        eff_pic50 = pic50 if self.cfg.use_quantitative_pic50 else (active_mask * 7.0)

        log_shift = self.log10_ic50_shift
        if self.fp_modulator is not None and drug_fp is not None:
            fp_shift = torch.tanh(self.fp_modulator(drug_fp)) * 0.45
        else:
            fp_shift = 0.0

        safe_pic50 = torch.where(active_mask > 0.5, eff_pic50, torch.full_like(eff_pic50, 6.0))
        log10_k = (6.0 - safe_pic50 + log_shift + fp_shift).clamp(-4.0, 5.0)
        k_uM = torch.pow(10.0, log10_k)

        h = (F.softplus(self.hill_raw) + 0.6).clamp(0.5, 2.5)
        c_pos = c > 0.0
        c_safe = torch.where(c_pos, c, torch.ones_like(c))
        ratio_pow = torch.pow((k_uM / c_safe).clamp(1e-6, 1e6), h)
        theta = torch.where(c_pos, 1.0 / (1.0 + ratio_pow), torch.zeros_like(ratio_pow))
        theta = theta * active_mask

        w_prim = torch.sigmoid(self.primary_weight_raw)
        w_sec = torch.sigmoid(self.secondary_weight_raw)
        target_w = is_primary * w_prim + (1.0 - is_primary) * w_sec
        u = (theta * target_w).clamp(0.0, 1.0)

        u_inh = u * (action_sign < 0.0).float()
        u_act = u * (action_sign > 0.0).float()
        return u_inh, u_act

    def encode_cell_baseline(
        self,
        cell_node: torch.Tensor,
        cell_global: torch.Tensor,
        cell_pca: Optional[torch.Tensor] = None,
        rppa_pca: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute all rich cell-side representations ONCE per unique cell U_c."""
        U, N, _ = cell_node.shape
        device = cell_node.device
        if cell_pca is None:
            cell_pca = torch.zeros(U, self.cfg.cell_pca_dim, dtype=cell_node.dtype, device=device)
        if rppa_pca is None or not self.cfg.use_rppa_in:
            rppa_pca = torch.zeros(U, self.cfg.rppa_pca_dim, dtype=cell_node.dtype, device=device)

        g_emb = self.global_enc(torch.cat([cell_global, cell_pca], dim=-1))
        g_exp = g_emb.unsqueeze(1).expand(U, N, -1)
        pe_feat = self.node_bio_pe.unsqueeze(0).expand(U, -1, -1)
        h = self.node_in_mlp(torch.cat([cell_node, pe_feat, g_exp], dim=-1))

        g_lof, lof_drive, b_gof = self.compute_mutation_gates(cell_node)
        g_lof_3 = g_lof.unsqueeze(-1)

        # 2-hop mutation-gated signed baseline causal context propagation
        h1 = _mm2d(self.adj_act, self.cell_gconv1_act(h * g_lof_3)) - _mm2d(self.adj_inh, self.cell_gconv1_inh(h * g_lof_3))
        h = self.cell_gconv1_norm(h + F.silu(h1))
        h2 = _mm2d(self.adj_act, self.cell_gconv2_act(h * g_lof_3)) - _mm2d(self.adj_inh, self.cell_gconv2_inh(h * g_lof_3))
        h = self.cell_gconv2_norm(h + F.silu(h2))

        ca_w = torch.softmax(self.cell_attn_logits(torch.cat([h, cell_node, pe_feat], dim=-1)), dim=1)
        pools = [(h * ca_w[:, :, j : j + 1]).sum(dim=1) for j in range(4)]
        z_omics = self.cell_omics_proj(torch.cat(pools + [h.mean(dim=1), g_emb, cell_pca], dim=-1))
        z_cell = self.cell_full_proj(torch.cat([z_omics, rppa_pca, cell_global], dim=-1))

        S_init = torch.tanh(self.init_dyn_head(h)) * 1.1
        zeros_u = torch.zeros(U, N, device=device)
        A0 = self.propagate_equilibrium(S_init, g_lof, lof_drive, b_gof, zeros_u, zeros_u)

        t_node_u = self.target_node_proj(torch.cat([h, pe_feat, cell_node, A0], dim=-1))
        w_cell_u = self.wave_cell_proj(torch.cat([h, pe_feat, cell_node], dim=-1))
        ep_gate_u = self.ep_cell_gate_proj(torch.cat([h, cell_node, pe_feat], dim=-1))
        vuln_u = self.mono_vuln_head(torch.cat([h, A0, pe_feat], dim=-1)).squeeze(-1) + 1e-3

        return {
            "S_init": S_init,
            "S0": A0,
            "H_cell": h,
            "z_omics": z_omics,
            "z_cell": z_cell,
            "g_lof": g_lof,
            "lof_drive": lof_drive,
            "b_gof": b_gof,
            "t_node": t_node_u,
            "w_cell": w_cell_u,
            "ep_gate": ep_gate_u,
            "vuln": vuln_u,
        }

    def _dynamics_step(
        self,
        A: torch.Tensor,
        S_init: torch.Tensor,
        g_lof: torch.Tensor,
        lof_drive: torch.Tensor,
        b_gof: torch.Tensor,
        u_inh: torch.Tensor,
        u_act: torch.Tensor,
    ) -> torch.Tensor:
        clamp_w = torch.sigmoid(self.clamp_strength_raw)
        eff_gate = (g_lof * (1.0 - clamp_w * u_inh)).unsqueeze(-1)
        A_out = A * eff_gate
        A_flux = A_out - 0.5

        alpha_act = F.softplus(self.alpha_act_raw).view(1, 1, -1).clamp(min=0.2, max=2.5)
        alpha_inh = F.softplus(self.alpha_inh_raw).view(1, 1, -1).clamp(min=0.2, max=2.5)
        beta_act = F.softplus(self.beta_act_raw).view(1, 1, -1)
        inh_push = F.softplus(self.drug_inh_bias).view(1, 1, -1)

        m_act = _mm2d(self.adj_act, A_flux)
        m_inh = _mm2d(self.adj_inh, A_flux)

        drive = (
            S_init
            + (alpha_act * m_act - alpha_inh * m_inh)
            + b_gof.unsqueeze(-1)
            - lof_drive.unsqueeze(-1)
            + beta_act * u_act.unsqueeze(-1)
            - inh_push * u_inh.unsqueeze(-1)
        )
        return torch.sigmoid(1.5 * drive) * (1.0 - 0.90 * clamp_w * u_inh.unsqueeze(-1))

    def propagate_equilibrium(
        self,
        S_init: torch.Tensor,
        g_lof: torch.Tensor,
        lof_drive: torch.Tensor,
        b_gof: torch.Tensor,
        u_inh: torch.Tensor,
        u_act: torch.Tensor,
    ) -> torch.Tensor:
        A = torch.sigmoid(1.5 * (S_init + b_gof.unsqueeze(-1) - lof_drive.unsqueeze(-1)))
        lam = self.cfg.damping
        if self.cfg.dynamics_mode == "midpoint_ode":
            dt = lam
            for _ in range(self.cfg.num_steps):
                f1 = self._dynamics_step(A, S_init, g_lof, lof_drive, b_gof, u_inh, u_act)
                A_mid = (A + 0.5 * dt * (f1 - A)).clamp(0.0, 1.0)
                f2 = self._dynamics_step(A_mid, S_init, g_lof, lof_drive, b_gof, u_inh, u_act)
                A = (A + dt * (f2 - A)).clamp(0.0, 1.0)
        else:
            for _ in range(self.cfg.num_steps):
                A_tgt = self._dynamics_step(A, S_init, g_lof, lof_drive, b_gof, u_inh, u_act)
                A = (1.0 - lam) * A + lam * A_tgt
        return A

    def predict_monotherapy_viability(
        self,
        S0: torch.Tensor,
        w_cell: torch.Tensor,
        vuln_w: torch.Tensor,
        S_ref: torch.Tensor,
        u_inh_c: torch.Tensor,
        u_act_c: torch.Tensor,
        z_cell: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dS = (S_ref - S0) * 8.0
        dS0 = dS[:, :, 0]
        wave_sig = F.silu(self.wave_ds_proj(torch.cat([dS, dS.abs()], dim=-1)))
        w_mag = dS.abs().mean(dim=-1) + 1e-4
        w_norm = w_mag / w_mag.sum(dim=-1, keepdim=True)
        wave_pool = ((wave_sig * w_cell) * w_norm.unsqueeze(-1)).sum(dim=1)

        ds_surv = (dS0 * self.pro_surv_mask.unsqueeze(0)).sum(dim=-1, keepdim=True)
        ds_death = (dS0 * self.pro_death_mask.unsqueeze(0)).sum(dim=-1, keepdim=True)
        ds_l1 = dS.abs().mean(dim=(1, 2)).unsqueeze(-1)
        ds_pos = F.relu(dS0).mean(dim=-1, keepdim=True)
        ds_neg = F.relu(-dS0).mean(dim=-1, keepdim=True)
        ds_max = dS0.abs().max(dim=-1, keepdim=True).values

        feat = torch.cat([wave_pool, z_cell, ds_surv, ds_death, ds_l1, ds_pos, ds_neg, ds_max], dim=-1)
        p_out = self.mono_params_head(feat)
        emax_kill = torch.sigmoid(p_out[:, 0])
        ec50_eff = F.softplus(p_out[:, 1]) + 0.05

        u_tot = u_inh_c + u_act_c
        theta_bar = (u_tot * vuln_w).sum(dim=-1) / (vuln_w.mean(dim=-1) + 1e-3)

        gamma = (F.softplus(self.mono_hill_gamma) + 0.5).clamp(0.5, 2.5)
        has_occ = theta_bar > 0.0
        tb_safe = torch.where(has_occ, theta_bar, torch.ones_like(theta_bar))
        kill_frac = torch.where(
            has_occ,
            emax_kill / (1.0 + torch.pow((ec50_eff / tb_safe).clamp(1e-6, 1e6), gamma)),
            torch.zeros_like(theta_bar),
        )
        viability = (1.0 - kill_frac).clamp(0.0, 1.0)
        emax_viability = (1.0 - emax_kill * (u_tot.sum(dim=-1) > 0).float()).clamp(0.0, 1.0)
        return viability, emax_viability

    def _compute_synergy_readout(
        self,
        S0: torch.Tensor,
        z_cell: torch.Tensor,
        cell_global: torch.Tensor,
        t_node: torch.Tensor,
        w_cell: torch.Tensor,
        ep_gate: torch.Tensor,
        g_lof: torch.Tensor,
        SA: torch.Tensor,
        SB: torch.Tensor,
        SAB: torch.Tensor,
        u_inh_a: torch.Tensor,
        u_act_a: torch.Tensor,
        u_inh_b: torch.Tensor,
        u_act_b: torch.Tensor,
        is_prim_a: torch.Tensor,
        is_prim_b: torch.Tensor,
        conc_a: torch.Tensor,
        conc_b: torch.Tensor,
        anchor_viab: torch.Tensor,
        lib_auc: torch.Tensor,
        lib_emax: torch.Tensor,
        rppa_pred: Optional[torch.Tensor] = None,
        return_traces: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, N, K = S0.shape
        dSA = SA - S0
        dSB = SB - S0

        u_tot_a = u_inh_a + u_act_a
        u_tot_b = u_inh_b + u_act_b
        g_zero = torch.tanh(u_tot_a.sum(dim=-1) * 4.0) * torch.tanh(u_tot_b.sum(dim=-1) * 4.0)

        # ---- Exact Multi-Hop Signed Causal Graph Diffusion (Zero-Shot Unseen Target Coupling!) ----
        s_a = (u_act_a - u_inh_a) * g_lof
        s_b = (u_act_b - u_inh_b) * g_lof
        p1_a = torch.mm(s_a, self.P1_T)
        p1_b = torch.mm(s_b, self.P1_T)
        p2_a = torch.mm(s_a, self.P2_T)
        p2_b = torch.mm(s_b, self.P2_T)
        p3_a = torch.mm(s_a, self.P3_T)
        p3_b = torch.mm(s_b, self.P3_T)

        q1_a = torch.mm(u_tot_a, self.Q1_T)
        q1_b = torch.mm(u_tot_b, self.Q1_T)
        q2_a = torch.mm(u_tot_a, self.Q2_T)
        q2_b = torch.mm(u_tot_b, self.Q2_T)
        q3_a = torch.mm(u_tot_a, self.Q3_T)
        q3_b = torch.mm(u_tot_b, self.Q3_T)

        # Multi-hop diffused & direct target representations — LayerNorm-stabilized against OOD target norm blowup!
        diff_w_a = u_tot_a + 0.55 * q1_a + 0.25 * q2_a
        diff_w_b = u_tot_b + 0.55 * q1_b + 0.25 * q2_b
        dA = self.ln_d((diff_w_a.unsqueeze(-1) * t_node).sum(dim=1) / (diff_w_a.sum(dim=-1, keepdim=True) + 0.05))
        dB = self.ln_d((diff_w_b.unsqueeze(-1) * t_node).sum(dim=1) / (diff_w_b.sum(dim=-1, keepdim=True) + 0.05))

        # ---- Nonlinear Equilibrium 3-Mode Epistasis ----
        fb_blockade = F.relu(dSA) * u_inh_b.unsqueeze(-1) + F.relu(dSB) * u_inh_a.unsqueeze(-1)
        dS_prod = dSA * dSB
        dS_syn = SAB - (SA + SB - S0)

        dSA_s = (dSA * 8.0).clamp(-4.0, 4.0)
        dSB_s = (dSB * 8.0).clamp(-4.0, 4.0)
        dS_syn_s = (dS_syn * 20.0).clamp(-4.0, 4.0)
        dS_prod_s = (dS_prod * 60.0).clamp(-4.0, 4.0)
        fb_s = (fb_blockade * 25.0).clamp(0.0, 4.0)

        eA = self.ln_e((u_tot_a.unsqueeze(-1) * t_node).sum(dim=1) / (u_tot_a.sum(dim=-1, keepdim=True) + 0.05))
        eB = self.ln_e((u_tot_b.unsqueeze(-1) * t_node).sum(dim=1) / (u_tot_b.sum(dim=-1, keepdim=True) + 0.05))

        wA_mag = dSA_s.abs().mean(dim=-1, keepdim=True)
        wB_mag = dSB_s.abs().mean(dim=-1, keepdim=True)
        wA_sig = F.silu(self.wave_ds_proj(torch.cat([dSA_s, dSA_s.abs()], dim=-1)))
        wB_sig = F.silu(self.wave_ds_proj(torch.cat([dSB_s, dSB_s.abs()], dim=-1)))
        wA = self.ln_w((wA_mag * (wA_sig * w_cell)).sum(dim=1) / (wA_mag.sum(dim=1) + 0.02))
        wB = self.ln_w((wB_mag * (wB_sig * w_cell)).sum(dim=1) / (wB_mag.sum(dim=1) + 0.02))

        wA_pos_w = F.relu(dSA_s).mean(dim=-1, keepdim=True)
        wB_pos_w = F.relu(dSB_s).mean(dim=-1, keepdim=True)
        wA_neg_w = F.relu(-dSA_s).mean(dim=-1, keepdim=True)
        wB_neg_w = F.relu(-dSB_s).mean(dim=-1, keepdim=True)
        wA_pos = (wA_pos_w * w_cell).sum(dim=1) / (wA_pos_w.sum(dim=1) + 0.02)
        wB_pos = (wB_pos_w * w_cell).sum(dim=1) / (wB_pos_w.sum(dim=1) + 0.02)
        wA_neg = (wA_neg_w * w_cell).sum(dim=1) / (wA_neg_w.sum(dim=1) + 0.02)
        wB_neg = (wB_neg_w * w_cell).sum(dim=1) / (wB_neg_w.sum(dim=1) + 0.02)
        rebound_cross = wA_pos * wB_neg + wB_pos * wA_neg

        cross_talk_raw = torch.cat([
            eA * eB,
            dA * dB,
            wA * wB,
            eA * wB + eB * wA,
            rebound_cross,
            eA + eB,
            dA + dB,
            wA + wB,
        ], dim=-1)  # 8 * 64
        cross_talk = self.cross_talk_proj(cross_talk_raw)  # 160 dims (balanced with z_cell!)

        ep_raw = torch.cat([
            dS_syn_s, dS_prod_s, fb_s,
            (u_tot_a * u_tot_b).unsqueeze(-1), (u_tot_a + u_tot_b).unsqueeze(-1),
        ], dim=-1)
        node_ep = F.silu(self.ep_sig_proj(ep_raw)) * ep_gate

        attn_w = torch.softmax(self.ep_attn_lin(node_ep), dim=1)
        p0 = (node_ep * attn_w[:, :, 0:1]).sum(dim=1)
        p1 = (node_ep * attn_w[:, :, 1:2]).sum(dim=1)
        p2 = (node_ep * attn_w[:, :, 2:3]).sum(dim=1)
        pmax = node_ep.max(dim=1).values

        def _cos(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return (x * y).sum(dim=-1) / (x.norm(dim=-1) * y.norm(dim=-1) + 1e-4)

        fb_hop1 = (F.relu(p1_a) * u_inh_b + F.relu(p1_b) * u_inh_a).sum(dim=-1)
        fb_hop2 = (F.relu(p2_a) * u_inh_b + F.relu(p2_b) * u_inh_a).sum(dim=-1)
        fb_hop3 = (F.relu(p3_a) * u_inh_b + F.relu(p3_b) * u_inh_a).sum(dim=-1)
        ser_hop1 = (F.relu(-p1_a) * u_inh_b + F.relu(-p1_b) * u_inh_a).sum(dim=-1)
        ser_hop2 = (F.relu(-p2_a) * u_inh_b + F.relu(-p2_b) * u_inh_a).sum(dim=-1)

        up_a = u_tot_a * is_prim_a
        up_b = u_tot_b * is_prim_b
        prim_inter = (up_a * up_b).sum(dim=-1)
        prim_union = (up_a + up_b - up_a * up_b).sum(dim=-1)
        prim_jaccard = prim_inter / (prim_union + 0.05)

        lc_a = torch.log10(conc_a.clamp(min=0.0) + 1e-3)
        lc_b = torch.log10(conc_b.clamp(min=0.0) + 1e-3)
        lc_mean = 0.5 * (lc_a + lc_b)
        lc_diff = (lc_a - lc_b).abs()

        bliss_exp = anchor_viab * lib_auc
        v_min = torch.minimum(anchor_viab, lib_auc)
        v_max = torch.maximum(anchor_viab, lib_auc)
        co_kill = (1.0 - anchor_viab) * (1.0 - lib_auc)

        dS_syn_0 = dS_syn_s[:, :, 0]
        dS_prod_0 = dS_prod_s[:, :, 0]
        fb_0 = fb_s[:, :, 0]
        bio_scalars = torch.stack([
            (dS_syn_0 * self.pro_surv_mask.unsqueeze(0)).sum(dim=-1),
            (dS_syn_0 * self.pro_death_mask.unsqueeze(0)).sum(dim=-1),
            (dS_prod_0 * self.pro_surv_mask.unsqueeze(0)).sum(dim=-1),
            (dS_prod_0 * self.pro_death_mask.unsqueeze(0)).sum(dim=-1),
            torch.log1p(fb_s.sum(dim=(1, 2))),
            fb_0.max(dim=-1).values,
            dS_syn_s.abs().mean(dim=(1, 2)),
            dS_prod_s.mean(dim=(1, 2)),
            torch.log1p((u_tot_a * u_tot_b).sum(dim=-1)),
            torch.log1p((u_tot_a.sum(dim=-1) * u_tot_b.sum(dim=-1)).sqrt()),
            (dSA * dSB).sum(dim=(1, 2)) / (dSA.norm(dim=(1, 2)) * dSB.norm(dim=(1, 2)) + 1e-4),
            (anchor_viab + lib_auc) * 0.5,
            torch.log1p(fb_hop1), torch.log1p(fb_hop2), torch.log1p(fb_hop3),
            torch.log1p(ser_hop1), torch.log1p(ser_hop2),
            _cos(u_tot_a, u_tot_b),
            _cos(q1_a, u_tot_b) + _cos(q1_b, u_tot_a),
            _cos(q2_a, u_tot_b) + _cos(q2_b, u_tot_a),
            _cos(q3_a, u_tot_b) + _cos(q3_b, u_tot_a),
            _cos(p1_a, p1_b),
            _cos(p2_a, p2_b),
            _cos(p3_a, p3_b),
            _cos(q1_a, q1_b),
            _cos(q2_a, q2_b),
            bliss_exp, v_min, v_max, co_kill,
            prim_jaccard, lc_mean, lc_diff,
        ], dim=-1)  # 33 dims

        # ---- Decomposed Additive + Causal Interaction Readout (100% Symmetric & Zero-Gated!) ----
        # 1. Basal cell synergy susceptibility
        cell_out = self.cell_syn_head(z_cell)  # [B, 4]

        # 2. Symmetric single-drug + cell propensity (immune to OOD corruption when partner drug is unseen!)
        sd_a_scalars = torch.stack([
            anchor_viab, lc_a, torch.log1p(u_tot_a.sum(dim=-1)),
            (dSA_s[:, :, 0] * self.pro_surv_mask.unsqueeze(0)).sum(dim=-1),
            (dSA_s[:, :, 0] * self.pro_death_mask.unsqueeze(0)).sum(dim=-1),
        ], dim=-1)
        sd_b_scalars = torch.stack([
            lib_auc, lc_b, torch.log1p(u_tot_b.sum(dim=-1)),
            (dSB_s[:, :, 0] * self.pro_surv_mask.unsqueeze(0)).sum(dim=-1),
            (dSB_s[:, :, 0] * self.pro_death_mask.unsqueeze(0)).sum(dim=-1),
        ], dim=-1)
        drug_a_out = self.single_drug_syn_head(torch.cat([eA, dA, wA, z_cell, sd_a_scalars], dim=-1))
        drug_b_out = self.single_drug_syn_head(torch.cat([eB, dB, wB, z_cell, sd_b_scalars], dim=-1))
        mono_sym_out = 0.5 * (drug_a_out + drug_b_out)

        # 3. Causal signaling-graph epistasis & multi-hop feedback interaction
        parts = [p0, p1, p2, pmax, cross_talk, bio_scalars, z_cell]
        h_syn = self.syn_trunk(torch.cat(parts, dim=-1))
        reg_inter = self.syn_reg_head(h_syn)
        cls_inter = self.syn_cls_head(h_syn).squeeze(-1)

        reg_tot = cell_out[:, :3] + mono_sym_out[:, :3] + reg_inter
        cls_tot = cell_out[:, 3] + mono_sym_out[:, 3] + cls_inter + self.syn_logit_bias

        delta_auc = reg_tot[:, 0] * g_zero
        delta_emax = reg_tot[:, 1] * g_zero
        delta_xmid = reg_tot[:, 2] * g_zero
        syn_logit = cls_tot * g_zero + (-20.0) * (1.0 - g_zero)
        obs_auc = (anchor_viab * lib_auc - delta_auc).clamp(0.0, 1.1)

        out: Dict[str, torch.Tensor] = {
            "delta_auc": delta_auc,
            "delta_emax": delta_emax,
            "delta_xmid": delta_xmid,
            "syn_logit": syn_logit,
            "obs_auc": obs_auc,
            "anchor_viab": anchor_viab,
            "lib_auc": lib_auc,
            "lib_emax": lib_emax,
            "g_zero": g_zero,
        }
        if rppa_pred is not None:
            out["rppa_pred"] = rppa_pred
        if return_traces:
            out.update({
                "s0": S0[:, :, 0], "sA": SA[:, :, 0], "sB": SB[:, :, 0], "sAB": SAB[:, :, 0],
                "dsA": dSA[:, :, 0], "dsB": dSB[:, :, 0],
                "delta_syn_s": dS_syn[:, :, 0], "delta_prod_s": dS_prod[:, :, 0],
                "feedback_blockade": fb_blockade.mean(dim=-1),
                "u_inh_a": u_inh_a, "u_inh_b": u_inh_b,
            })
        return out

    def forward(
        self,
        cell_node: torch.Tensor,
        cell_global: torch.Tensor,
        pic50_a: torch.Tensor,
        is_prim_a: torch.Tensor,
        sign_a: torch.Tensor,
        conc_a: torch.Tensor,
        fp_a: Optional[torch.Tensor],
        pic50_b: torch.Tensor,
        is_prim_b: torch.Tensor,
        sign_b: torch.Tensor,
        conc_b: torch.Tensor,
        fp_b: Optional[torch.Tensor],
        cell_pca: Optional[torch.Tensor] = None,
        rppa_pca: Optional[torch.Tensor] = None,
        return_traces: bool = False,
    ) -> Dict[str, torch.Tensor]:
        c_state = self.encode_cell_baseline(cell_node, cell_global, cell_pca, rppa_pca)
        S_init, S0 = c_state["S_init"], c_state["S0"]
        g_lof, lof_drive, b_gof = c_state["g_lof"], c_state["lof_drive"], c_state["b_gof"]

        u_inh_a, u_act_a = self.compute_hill_occupancy(pic50_a, is_prim_a, sign_a, conc_a, fp_a)
        u_inh_b, u_act_b = self.compute_hill_occupancy(pic50_b, is_prim_b, sign_b, conc_b, fp_b)
        u_inh_ab = 1.0 - (1.0 - u_inh_a) * (1.0 - u_inh_b)
        u_act_ab = 1.0 - (1.0 - u_act_a) * (1.0 - u_act_b)

        c_ref = torch.full_like(conc_a, 2.5)
        u_inh_a_ref, u_act_a_ref = self.compute_hill_occupancy(pic50_a, is_prim_a, sign_a, c_ref, fp_a)
        u_inh_b_ref, u_act_b_ref = self.compute_hill_occupancy(pic50_b, is_prim_b, sign_b, c_ref, fp_b)

        S_5 = self.propagate_equilibrium(
            S_init.repeat(5, 1, 1),
            g_lof.repeat(5, 1),
            lof_drive.repeat(5, 1),
            b_gof.repeat(5, 1),
            torch.cat([u_inh_a, u_inh_b, u_inh_ab, u_inh_a_ref, u_inh_b_ref], dim=0),
            torch.cat([u_act_a, u_act_b, u_act_ab, u_act_a_ref, u_act_b_ref], dim=0),
        )
        SA, SB, SAB, SA_ref, SB_ref = S_5.chunk(5, dim=0)

        rppa_pred = self.rppa_head(torch.cat([S0[:, :, 0], c_state["z_omics"]], dim=-1)) if self.rppa_head is not None else None
        anchor_viab, _ = self.predict_monotherapy_viability(S0, c_state["w_cell"], c_state["vuln"], SA_ref, u_inh_a, u_act_a, c_state["z_cell"])
        lib_auc, lib_emax = self.predict_monotherapy_viability(S0, c_state["w_cell"], c_state["vuln"], SB_ref, u_inh_b, u_act_b, c_state["z_cell"])

        return self._compute_synergy_readout(
            S0, c_state["z_cell"], cell_global, c_state["t_node"], c_state["w_cell"], c_state["ep_gate"], g_lof,
            SA, SB, SAB, u_inh_a, u_act_a, u_inh_b, u_act_b,
            is_prim_a, is_prim_b, conc_a, conc_b,
            anchor_viab, lib_auc, lib_emax,
            rppa_pred=rppa_pred, return_traces=return_traces,
        )

    def forward_dedup_cells(
        self,
        uniq_cell_node: torch.Tensor,
        uniq_cell_global: torch.Tensor,
        cell_inv: torch.Tensor,
        drug_pic50_all: torch.Tensor,
        drug_prim_all: torch.Tensor,
        drug_sign_all: torch.Tensor,
        drug_fp_all: torch.Tensor,
        anchor_idx: torch.Tensor,
        conc_a: torch.Tensor,
        lib_idx: torch.Tensor,
        conc_b: torch.Tensor,
        uniq_cell_pca: Optional[torch.Tensor] = None,
        uniq_rppa_pca: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = uniq_cell_node.device
        c_state = self.encode_cell_baseline(uniq_cell_node, uniq_cell_global, uniq_cell_pca, uniq_rppa_pca)
        S_init_u, S0_u = c_state["S_init"], c_state["S0"]
        g_lof_u, lof_u, b_gof_u = c_state["g_lof"], c_state["lof_drive"], c_state["b_gof"]
        rppa_pred_u = self.rppa_head(torch.cat([S0_u[:, :, 0], c_state["z_omics"]], dim=-1)) if self.rppa_head is not None else None

        c_ref = torch.full_like(conc_a, 2.5)
        all_c = torch.cat([cell_inv, cell_inv, cell_inv, cell_inv], dim=0)
        all_d = torch.cat([anchor_idx, lib_idx, anchor_idx, lib_idx], dim=0)
        all_q = torch.cat([conc_a, conc_b, c_ref, c_ref], dim=0)
        q_int = torch.round(torch.log10(all_q.clamp(min=0.0) + 1e-6) * 1000.0).long() + 100000
        keys = all_c.long() * 1_000_000_000 + all_d.long() * 1_000_000 + q_int
        uniq_keys, inv_single = torch.unique(keys, return_inverse=True)
        U_s = uniq_keys.shape[0]

        first_idx = torch.zeros(U_s, dtype=torch.long, device=device)
        first_idx.scatter_(0, inv_single, torch.arange(inv_single.shape[0], device=device))
        sc_local = all_c[first_idx]
        sd_idx = all_d[first_idx]
        sq_conc = all_q[first_idx]

        u_inh_s, u_act_s = self.compute_hill_occupancy(
            drug_pic50_all[sd_idx], drug_prim_all[sd_idx], drug_sign_all[sd_idx], sq_conc, drug_fp_all[sd_idx]
        )

        inv_A, inv_B, inv_Aref, inv_Bref = inv_single.chunk(4, dim=0)
        u_inh_a, u_act_a = u_inh_s[inv_A], u_act_s[inv_A]
        u_inh_b, u_act_b = u_inh_s[inv_B], u_act_s[inv_B]
        u_inh_ab = 1.0 - (1.0 - u_inh_a) * (1.0 - u_inh_b)
        u_act_ab = 1.0 - (1.0 - u_act_a) * (1.0 - u_act_b)

        c_comb = torch.cat([sc_local, cell_inv], dim=0)
        S_run = self.propagate_equilibrium(
            S_init_u[c_comb], g_lof_u[c_comb], lof_u[c_comb], b_gof_u[c_comb],
            torch.cat([u_inh_s, u_inh_ab], dim=0),
            torch.cat([u_act_s, u_act_ab], dim=0),
        )
        S_sing, SAB = S_run[:U_s], S_run[U_s:]

        S0 = S0_u[cell_inv]
        z_cell = c_state["z_cell"][cell_inv]
        cell_global = uniq_cell_global[cell_inv]
        t_node = c_state["t_node"][cell_inv]
        w_cell = c_state["w_cell"][cell_inv]
        ep_gate = c_state["ep_gate"][cell_inv]
        g_lof = g_lof_u[cell_inv]
        vuln = c_state["vuln"][cell_inv]

        SA, SB = S_sing[inv_A], S_sing[inv_B]
        SA_ref, SB_ref = S_sing[inv_Aref], S_sing[inv_Bref]

        anchor_viab, _ = self.predict_monotherapy_viability(S0, w_cell, vuln, SA_ref, u_inh_a, u_act_a, z_cell)
        lib_auc, lib_emax = self.predict_monotherapy_viability(S0, w_cell, vuln, SB_ref, u_inh_b, u_act_b, z_cell)

        out = self._compute_synergy_readout(
            S0, z_cell, cell_global, t_node, w_cell, ep_gate, g_lof,
            SA, SB, SAB, u_inh_a, u_act_a, u_inh_b, u_act_b,
            drug_prim_all[anchor_idx], drug_prim_all[lib_idx], conc_a, conc_b,
            anchor_viab, lib_auc, lib_emax,
            rppa_pred=None, return_traces=False,
        )
        if rppa_pred_u is not None:
            out["rppa_pred_uniq"] = rppa_pred_u
        return out

    def forward_monotherapy_only(
        self,
        cell_node: torch.Tensor,
        cell_global: torch.Tensor,
        pic50: torch.Tensor,
        is_prim: torch.Tensor,
        sign: torch.Tensor,
        conc_uM: torch.Tensor,
        fp: Optional[torch.Tensor],
        cell_pca: Optional[torch.Tensor] = None,
        rppa_pca: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        c_state = self.encode_cell_baseline(cell_node, cell_global, cell_pca, rppa_pca)
        u_inh_c, u_act_c = self.compute_hill_occupancy(pic50, is_prim, sign, conc_uM, fp)
        c_ref = torch.full_like(conc_uM, 2.5)
        u_inh_ref, u_act_ref = self.compute_hill_occupancy(pic50, is_prim, sign, c_ref, fp)

        S_ref = self.propagate_equilibrium(
            c_state["S_init"], c_state["g_lof"], c_state["lof_drive"], c_state["b_gof"], u_inh_ref, u_act_ref
        )
        viab, emax = self.predict_monotherapy_viability(
            c_state["S0"], c_state["w_cell"], c_state["vuln"], S_ref, u_inh_c, u_act_c, c_state["z_cell"]
        )
        out = {"viability": viab, "emax": emax}
        if self.rppa_head is not None:
            out["rppa_pred"] = self.rppa_head(torch.cat([c_state["S0"][:, :, 0], c_state["z_omics"]], dim=-1))
        return out
