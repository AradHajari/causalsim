"""Phase D (`CausalSim v8`) Physics-Locked Allele-Specific Self-Pruning Causal Signaling Simulator.

Six Competitor-Leapfrog Upgrades built strictly atop the verified `CausalSim v7` physics core:
1. Biophysical Allele-Presence Isolation (Upgrade 1):
   - 17 explicit mutant oncogene nodes (`KRAS_G12C/D/V/R/Q61`, `NRAS_Q61`, `BRAF_V600E`,
     `EGFR_EX19DEL/L858R/T790M`, `PIK3CA_E542K_E545K/H1047R`, `ERBB2_MUT`, `ESR1_MUT`,
     `IDH1_R132`, `FGFR2_3_ALT`, `MET_EX14`).
   - Exact `allele_mask = cell_node[:, :, 8]` multiplies baseline activity, outgoing signaling
     flux, AND drug target occupancy `u_eff = u * allele_mask` -> guaranteeing `Sotorasib`
     has EXACT `0.0000` KRAS engagement & synergy in `KRAS G12D` (`PANC-1`) and full engagement
     in `KRAS G12C` (`NCI-H358`), while `MRTX1133` does the exact inverse!
2. Self-Pruning Sign-Preserving Directed Edge Gates + Frozen ESM-2 Protein Priors + Cold-Start DTI (Upgrade 2):
   - Learnable sign-preserving edge gates `g_e = sigmoid(edge_gate_logits)` with L1 sparsity
     regularization prune spurious OmniPath edges while preserving exact Gershgorin spectral
     radius <= 1.0 and exact biological signs (+1/-1).
   - Frozen 480-dim ESM-2 protein sequence embeddings projected into node bio-PE give unseen
     targets instant structural/kinase-family homology zero-shot.
   - Regularized confidence-gated blending of experimental ChEMBL+Klaeger Kinobeads `pIC50`
     with cold-start `ESM-2+ChemBERTa` DTI predictions (preserving `Zqxplorbium == 0.0000`).
3. ProCan-DepMapSanger Global DIA-MS Proteomics + Anti-Trivial Proteomics Head + MuSyC Decoupling (Upgrade 3):
   - Per-node mass-spec protein abundance + fold-local ProCan PCA + anti-trivial 512-protein
     reconstruction strictly from non-proteomics `z_omics`.
   - Decoupled MuSyC Efficacy (`delta_emax` / beta) vs Potency (`delta_xmid` / alpha) + full 2D
     dose-surface viability `viab_ab(c_a, c_b)` obeying exact single-agent boundary conditions.
4. Ablation-Gated Foundation-Model Cell Context Residual (Upgrade 4):
   - Optional zero-initialized gated low-rank projection of frozen cell foundation model embeddings
     (`Arc STATE SE-600M` / `CellGemma`), empirically gated by strict OOD ablation.
5. Exact Physical Laws by Mathematical Construction:
   - Zero-concentration (`[D_A]=0` or `[D_B]=0`) -> `delta_AUC == delta_Emax == delta_Xmid == 0.0`
   - Nonsense drug `Zqxplorbium` -> `delta_AUC == 0.0`, `viab == 1.0`
   - Exact permutation symmetry -> `|pred(A, B) - pred(B, A)| < 1e-6`
   - Strict monotherapy Hill dose monotonicity -> 100.0%
   - Exact allele-specificity -> 100.0% (`KRAS G12C != G12D`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from simulator.model import _compute_graph_spectral_pe, _mm2d


@dataclass
class SimulatorConfigV8:
    num_nodes: int = 467
    node_in_dim: int = 13           # RNA, CN, Hot, Dam, CRISPR, RPPA_tot, RPPA_phos, ProCan, AlleleMask, 4 obs masks
    global_in_dim: int = 18
    cell_pca_dim: int = 64
    rppa_pca_dim: int = 32
    procan_pca_dim: int = 32
    rppa_out_dim: int = 214
    procan_out_dim: int = 512
    esm2_in_dim: int = 480
    esm2_proj_dim: int = 24
    esm2_svd_dim: int = 16
    fm_in_dim: int = 0              # >0 only when Upgrade 4 FM embeddings are enabled
    fp_dim: int = 264
    pe_dim: int = 32
    hidden_dim: int = 56
    dyn_channels: int = 6
    num_steps: int = 5
    damping: float = 0.70
    dropout: float = 0.28
    # Modular ablation toggles (for Upgrade Ablation Ladder & Radical Honesty!)
    use_mutation_gating: bool = True
    use_allele_isolation: bool = True
    use_edge_pruning: bool = True
    use_esm2_pe: bool = True
    use_esm2_svd: bool = False      # v8.1: frozen truncated-SVD ESM-2 protein family PE (zero drug-overfit params!)
    use_dti_blend: bool = True
    dti_min_prob: float = 0.0       # v8.1: high-confidence cold-start DTI gating
    dti_min_pic50: float = 0.0
    dti_exp_damp: bool = False      # v8.1: damp predicted DTI when rich experimental profile exists
    edge_init_noncan: float = 0.65  # v8.1: 1.6 preserves OmniPath propagation prior to pruning
    edge_init_can: float = 2.2
    redundant_pocket_damp: float = 0.0  # v8.1/v8.2: biophysical same-pocket small-molecule saturation damping
    redundant_pocket_smallmol_only: bool = False  # v8.2: only damp competitive small-mol+small-mol (never mAb+TKI!)
    prob_dauc_coupling: float = 0.0     # v8.2: multi-task probability-magnitude coherence term
    use_quantitative_pic50: bool = True
    use_fp_modulator: bool = True
    use_rppa_head: bool = True
    use_rppa_in: bool = True
    use_procan_head: bool = True
    use_procan_in: bool = True
    use_fm_cell: bool = False
    num_consortia: int = 1          # 1 for Track A (GDSC-Orig only); >1 for Track B multi-consortium
    dynamics_mode: str = "damped_eq"


class CausalSignalingSimulatorV8(nn.Module):
    """Physics-Locked Allele-Specific Self-Pruning Causal Signaling-Graph Drug Combination Simulator (v8)."""

    def __init__(
        self,
        cfg: SimulatorConfigV8,
        adj_act: torch.Tensor,
        adj_inh: torch.Tensor,
        node_driver_role: torch.Tensor,
        node_is_allele: torch.Tensor,
        node_esm2_emb: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_sign: torch.Tensor,
        edge_prior_w: torch.Tensor,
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
        self.register_buffer("adj_act_static", a_act)
        self.register_buffer("adj_inh_static", a_inh)
        self.register_buffer("node_driver_role", node_driver_role.float())
        self.register_buffer("node_is_allele", node_is_allele.float())
        self.register_buffer("node_esm2_emb", node_esm2_emb.float())
        self.register_buffer("edge_src", edge_src.long())
        self.register_buffer("edge_dst", edge_dst.long())
        self.register_buffer("edge_sign", edge_sign.float())
        self.register_buffer("edge_prior_w", edge_prior_w.float())
        self.register_buffer("edge_is_canonical", (edge_prior_w >= 7.5).float())
        self.register_buffer("pro_surv_mask", torch.zeros(N))
        self.register_buffer("pro_death_mask", torch.zeros(N))
        if pro_survival_idx:
            self.pro_surv_mask[pro_survival_idx] = 1.0 / max(len(pro_survival_idx), 1)
        if pro_death_idx:
            self.pro_death_mask[pro_death_idx] = 1.0 / max(len(pro_death_idx), 1)

        # ---- Upgrade 2: Self-Pruning Sign-Preserving Edge Gates ----
        E = int(edge_src.shape[0])
        if cfg.use_edge_pruning and E > 0:
            init_logits = torch.where(
                edge_prior_w >= 7.5,
                torch.full((E,), float(cfg.edge_init_can)),
                torch.full((E,), float(cfg.edge_init_noncan)),
            )
            self.edge_gate_logits = nn.Parameter(init_logits)
        else:
            self.edge_gate_logits = None

        # Precompute multi-hop signed & unsigned static causal propagation operators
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
                node_is_allele.float(),
            ], dim=-1)  # 9 dims
            graph_pe = _compute_graph_spectral_pe(a_act, a_inh, pe_dim=cfg.pe_dim)
            node_bio_pe = torch.cat([node_struct, graph_pe], dim=-1)
        self.register_buffer("node_bio_pe", node_bio_pe)  # [N, 9 + pe_dim]

        # Frozen ESM-2 protein sequence homology PE (Upgrade 2)
        if cfg.use_esm2_pe and cfg.esm2_in_dim > 0 and getattr(cfg, "use_esm2_svd", False):
            # v8.1: Deterministic truncated SVD of frozen ESM-2 embeddings -> zero drug-overfit parameters!
            with torch.no_grad():
                em = node_esm2_emb.float()
                em_c = em - em.mean(dim=0, keepdim=True)
                U_e, S_e, _ = torch.linalg.svd(em_c, full_matrices=False)
                k_e = min(int(cfg.esm2_svd_dim), U_e.shape[1])
                esvd = U_e[:, :k_e] * torch.sqrt(S_e[:k_e].clamp(min=1e-6)).unsqueeze(0)
                for j in range(k_e):
                    im = int(esvd[:, j].abs().argmax().item())
                    if esvd[im, j] < 0:
                        esvd[:, j] = -esvd[:, j]
                esvd = esvd / (esvd.std() + 1e-6)
                if k_e < int(cfg.esm2_svd_dim):
                    esvd = F.pad(esvd, (0, int(cfg.esm2_svd_dim) - k_e))
            self.register_buffer("node_esm2_svd", esvd.float())
            self.esm2_scale = nn.Parameter(torch.tensor(0.35))
            self.esm2_proj = None
            PE_tot = 9 + cfg.pe_dim + int(cfg.esm2_svd_dim)
        elif cfg.use_esm2_pe and cfg.esm2_in_dim > 0:
            self.register_buffer("node_esm2_svd", torch.zeros(N, 1))
            self.esm2_scale = None
            self.esm2_proj = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(cfg.esm2_in_dim, cfg.esm2_proj_dim),
                nn.LayerNorm(cfg.esm2_proj_dim),
                nn.SiLU(),
            )
            PE_tot = 9 + cfg.pe_dim + cfg.esm2_proj_dim
        else:
            self.register_buffer("node_esm2_svd", torch.zeros(N, 1))
            self.esm2_scale = None
            self.esm2_proj = None
            PE_tot = 9 + cfg.pe_dim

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
        # Strict non-proteomics omics cell state z_omics (feeds anti-trivial RPPA & ProCan heads + TCGA Domain Alignment!)
        self.cell_omics_proj = nn.Sequential(
            nn.Linear(D * 5 + D + cfg.cell_pca_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        # Full multi-modal cell state z_cell (fuses z_omics + RPPA PCA + ProCan MS Proteomics PCA + global!)
        self.cell_full_proj = nn.Sequential(
            nn.Linear(96 + cfg.rppa_pca_dim + cfg.procan_pca_dim + cfg.global_in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout * 0.5),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        # Optional Upgrade 4: Zero-initialized gated low-rank FM cell embedding residual
        if cfg.use_fm_cell and cfg.fm_in_dim > 0:
            self.fm_cell_proj = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(cfg.fm_in_dim, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(64, 128),
                nn.LayerNorm(128),
            )
            self.fm_gate = nn.Parameter(torch.tensor(0.0))  # starts at 0.0 (safe residual!)
        else:
            self.fm_cell_proj = None
            self.fm_gate = None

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
        self.gof_hotspot_strength = nn.Parameter(torch.tensor(1.15))
        self.gof_amp_strength = nn.Parameter(torch.tensor(0.55))
        self.allele_gof_boost = nn.Parameter(torch.tensor(0.85))

        # ---- 3. Physics-Constrained Hill Target Perturbation + Cold-Start DTI Blending ----
        self.log10_ic50_shift = nn.Parameter(torch.tensor(0.25))
        self.hill_raw = nn.Parameter(torch.tensor(0.0))
        self.primary_weight_raw = nn.Parameter(torch.tensor(1.85))
        self.secondary_weight_raw = nn.Parameter(torch.tensor(-0.75))
        self.dti_weight_raw = nn.Parameter(torch.tensor(-1.4))  # conservative cold-start DTI off-target weight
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

        # ---- 5. Anti-Trivial RPPA (214-ab) & ProCan Global MS Proteomics (512-prot) Reconstruction Heads ----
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

        if cfg.use_procan_head:
            self.procan_head = nn.Sequential(
                nn.Linear(N + 96, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(256, cfg.procan_out_dim),
            )
        else:
            self.procan_head = None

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

        # ---- 7. Decomposed Mechanistic Synergy Readout + MuSyC Decoupling ----
        self.wave_ds_proj = nn.Linear(K * 2, E_dim)
        self.ep_sig_proj = nn.Linear(3 * K + 2, 48)
        self.ep_attn_lin = nn.Linear(48, 3)

        self.ln_e = nn.LayerNorm(E_dim)
        self.ln_d = nn.LayerNorm(E_dim)
        self.ln_w = nn.LayerNorm(E_dim)

        self.cell_syn_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 4),  # [delta_auc, delta_emax (MuSyC beta), delta_xmid (MuSyC alpha), syn_logit]
        )
        self.single_drug_syn_head = nn.Sequential(
            nn.Linear(E_dim * 3 + 128 + 6, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(160, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Linear(80, 4),
        )
        self.cross_talk_proj = nn.Sequential(
            nn.Linear(8 * E_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
        )
        # 36 bio_scalars (33 v7 + 3 allele-driver & redundant-pocket biophysical terms!)
        inter_dim = 4 * 48 + 160 + 36 + 128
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
            nn.Linear(128, 3),  # [delta_auc, delta_emax (MuSyC beta), delta_xmid (MuSyC alpha)]
        )
        self.syn_cls_head = nn.Sequential(
            nn.Linear(256, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(cfg.dropout * 0.5),
            nn.Linear(96, 1),
        )
        self.syn_logit_bias = nn.Parameter(torch.tensor(-3.0))

        # Optional Track B Consortium Calibration Adapters (scale & shift, zero-gated!)
        if cfg.num_consortia > 1:
            self.consortium_scale = nn.Parameter(torch.ones(cfg.num_consortia, 3))
            self.consortium_bias = nn.Parameter(torch.zeros(cfg.num_consortia, 3))
        else:
            self.consortium_scale = None
            self.consortium_bias = None

    def get_effective_adjacencies(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute sign-preserving, row-L1-normalized self-pruned adjacencies (spectral radius <= 1.0)."""
        if self.edge_gate_logits is None:
            return self.adj_act_static, self.adj_inh_static, torch.tensor(0.0, device=self.adj_act_static.device)

        N = self.cfg.num_nodes
        g = torch.sigmoid(self.edge_gate_logits)  # [E] strictly in (0, 1) -> sign NEVER flips!
        w_eff = self.edge_prior_w * g
        w_act = w_eff * (self.edge_sign > 0).float()
        w_inh = w_eff * (self.edge_sign < 0).float()

        adj_act = torch.zeros((N, N), dtype=w_eff.dtype, device=w_eff.device)
        adj_inh = torch.zeros((N, N), dtype=w_eff.dtype, device=w_eff.device)
        adj_act.index_put_((self.edge_dst, self.edge_src), w_act, accumulate=False)
        adj_inh.index_put_((self.edge_dst, self.edge_src), w_inh, accumulate=False)

        total_in = adj_act.sum(dim=1, keepdim=True) + adj_inh.sum(dim=1, keepdim=True)
        denom = total_in.clamp(min=1.0)
        adj_act = adj_act / denom
        adj_inh = adj_inh / denom

        # Sparse L1 penalty applied ONLY to non-canonical edges so verified loops stay sharp while noisy edges prune!
        non_can = 1.0 - self.edge_is_canonical
        sparsity_loss = (g * non_can).sum() / non_can.sum().clamp(min=1.0)
        return adj_act, adj_inh, sparsity_loss

    def get_node_pe(self) -> torch.Tensor:
        if self.esm2_scale is not None:
            e_pe = torch.tanh(self.esm2_scale) * self.node_esm2_svd
            return torch.cat([self.node_bio_pe, e_pe], dim=-1)
        if self.esm2_proj is not None:
            e_pe = self.esm2_proj(self.node_esm2_emb)
            return torch.cat([self.node_bio_pe, e_pe], dim=-1)
        return self.node_bio_pe

    def compute_mutation_gates(
        self, cell_node: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = cell_node.shape
        allele_mask = cell_node[:, :, 8].clamp(0.0, 1.0) if self.cfg.use_allele_isolation else torch.ones(B, N, device=cell_node.device)
        if not self.cfg.use_mutation_gating:
            ones = torch.ones(B, N, device=cell_node.device)
            zeros = torch.zeros(B, N, device=cell_node.device)
            return ones * allele_mask, zeros, zeros, allele_mask

        cn = cell_node[:, :, 1]
        hotspot = cell_node[:, :, 2]
        damaging = cell_node[:, :, 3]

        deep_del = F.relu(-cn - 1.5)
        high_amp = F.relu(cn - 1.5)

        lof_signal = F.softplus(self.lof_strength) * damaging + F.softplus(self.cn_del_strength) * deep_del
        g_lof = torch.exp(-lof_signal).clamp(0.03, 1.0) * allele_mask
        lof_drive = lof_signal.clamp(max=4.0)

        onc_boost = 1.0 + 0.6 * F.relu(self.node_driver_role).unsqueeze(0)
        allele_drive = F.softplus(self.allele_gof_boost) * self.node_is_allele.unsqueeze(0) * allele_mask
        b_gof = (
            onc_boost
            * (F.softplus(self.gof_hotspot_strength) * hotspot + F.softplus(self.gof_amp_strength) * high_amp)
            + allele_drive
        ) * allele_mask
        return g_lof, lof_drive, b_gof, allele_mask

    def compute_hill_occupancy(
        self,
        pic50: torch.Tensor,
        is_primary: torch.Tensor,
        action_sign: torch.Tensor,
        conc_uM: torch.Tensor,
        drug_fp: Optional[torch.Tensor] = None,
        allele_mask: Optional[torch.Tensor] = None,
        dti_pic50: Optional[torch.Tensor] = None,
        dti_prob: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Hill target occupancy with strict allele-presence gating & cold-start DTI blending."""
        c = conc_uM.clamp(min=0.0).unsqueeze(-1)
        active_mask = (pic50 > 0.0).float()
        eff_pic50 = pic50 if self.cfg.use_quantitative_pic50 else (active_mask * 7.0)

        log_shift = self.log10_ic50_shift
        if self.fp_modulator is not None and drug_fp is not None:
            fp_shift = torch.tanh(self.fp_modulator(drug_fp)) * 0.45
        else:
            fp_shift = 0.0

        h = (F.softplus(self.hill_raw) + 0.6).clamp(0.5, 2.5)
        c_pos = c > 0.0
        c_safe = torch.where(c_pos, c, torch.ones_like(c))

        def _hill(p_val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            safe_p = torch.where(mask > 0.5, p_val, torch.full_like(p_val, 6.0))
            log10_k = (6.0 - safe_p + log_shift + fp_shift).clamp(-4.0, 5.0)
            k_uM = torch.pow(10.0, log10_k)
            ratio_pow = torch.pow((k_uM / c_safe).clamp(1e-6, 1e6), h)
            return torch.where(c_pos, 1.0 / (1.0 + ratio_pow), torch.zeros_like(ratio_pow)) * mask

        theta = _hill(eff_pic50, active_mask)
        w_prim = torch.sigmoid(self.primary_weight_raw)
        w_sec = torch.sigmoid(self.secondary_weight_raw)
        target_w = is_primary * w_prim + (1.0 - is_primary) * w_sec
        u = (theta * target_w).clamp(0.0, 1.0)

        u_inh = u * (action_sign < 0.0).float()
        u_act = u * (action_sign > 0.0).float()

        # Regularized cold-start ESM-2+ChemBERTa DTI off-target completion (ONLY where experimental pic50 == 0!)
        # Strictly preserves Zqxplorbium == 0.0000 because Zqxplorbium has dti_pic50 == 0.0!
        if self.cfg.use_dti_blend and dti_pic50 is not None and dti_prob is not None:
            min_pr = float(getattr(self.cfg, "dti_min_prob", 0.0))
            min_pk = float(getattr(self.cfg, "dti_min_pic50", 0.0))
            dti_mask = (
                (dti_pic50 > max(0.0, min_pk))
                & (dti_prob >= min_pr)
                & (active_mask < 0.5)
            ).float()
            theta_dti = _hill(dti_pic50, dti_mask)
            w_dti = torch.sigmoid(self.dti_weight_raw) * 0.45
            if getattr(self.cfg, "dti_exp_damp", False):
                exp_cov = (active_mask.sum(dim=-1, keepdim=True) / 5.0).clamp(0.0, 1.0)
                w_dti = w_dti * (1.0 - 0.85 * exp_cov)
            u_dti = (theta_dti * dti_prob.clamp(0.0, 1.0) * w_dti).clamp(0.0, 0.5)
            u_inh = (u_inh + u_dti * (1.0 - self.node_is_allele.unsqueeze(0))).clamp(0.0, 1.0)

        # BIOPHYSICAL ALLELE ISOLATION: absent mutant allele nodes have EXACT 0.0000 drug engagement!
        if allele_mask is not None and self.cfg.use_allele_isolation:
            u_inh = u_inh * allele_mask
            u_act = u_act * allele_mask

        return u_inh, u_act

    def encode_cell_baseline(
        self,
        cell_node: torch.Tensor,
        cell_global: torch.Tensor,
        cell_pca: Optional[torch.Tensor] = None,
        rppa_pca: Optional[torch.Tensor] = None,
        procan_pca: Optional[torch.Tensor] = None,
        fm_emb: Optional[torch.Tensor] = None,
        adj_act: Optional[torch.Tensor] = None,
        adj_inh: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        U, N, _ = cell_node.shape
        device = cell_node.device
        if adj_act is None or adj_inh is None:
            adj_act, adj_inh, _ = self.get_effective_adjacencies()
        if cell_pca is None:
            cell_pca = torch.zeros(U, self.cfg.cell_pca_dim, dtype=cell_node.dtype, device=device)
        if rppa_pca is None or not self.cfg.use_rppa_in:
            rppa_pca = torch.zeros(U, self.cfg.rppa_pca_dim, dtype=cell_node.dtype, device=device)
        if procan_pca is None or not self.cfg.use_procan_in:
            procan_pca = torch.zeros(U, self.cfg.procan_pca_dim, dtype=cell_node.dtype, device=device)

        g_emb = self.global_enc(torch.cat([cell_global, cell_pca], dim=-1))
        g_exp = g_emb.unsqueeze(1).expand(U, N, -1)
        pe_feat = self.get_node_pe().unsqueeze(0).expand(U, -1, -1)
        h = self.node_in_mlp(torch.cat([cell_node, pe_feat, g_exp], dim=-1))

        g_lof, lof_drive, b_gof, allele_mask = self.compute_mutation_gates(cell_node)
        g_lof_3 = g_lof.unsqueeze(-1)
        am_3 = allele_mask.unsqueeze(-1)

        # 2-hop mutation- & allele-gated signed causal context propagation
        h1 = _mm2d(adj_act, self.cell_gconv1_act(h * g_lof_3)) - _mm2d(adj_inh, self.cell_gconv1_inh(h * g_lof_3))
        h = self.cell_gconv1_norm(h + F.silu(h1)) * am_3
        h2 = _mm2d(adj_act, self.cell_gconv2_act(h * g_lof_3)) - _mm2d(adj_inh, self.cell_gconv2_inh(h * g_lof_3))
        h = self.cell_gconv2_norm(h + F.silu(h2)) * am_3

        ca_logits = self.cell_attn_logits(torch.cat([h, cell_node, pe_feat], dim=-1))
        ca_logits = ca_logits.masked_fill(am_3 < 0.5, -1e4)
        ca_w = torch.softmax(ca_logits, dim=1)
        pools = [(h * ca_w[:, :, j : j + 1]).sum(dim=1) for j in range(4)]
        z_omics = self.cell_omics_proj(torch.cat(pools + [h.mean(dim=1), g_emb, cell_pca], dim=-1))
        z_cell = self.cell_full_proj(torch.cat([z_omics, rppa_pca, procan_pca, cell_global], dim=-1))

        if self.fm_cell_proj is not None and fm_emb is not None:
            z_cell = z_cell + torch.tanh(self.fm_gate) * self.fm_cell_proj(fm_emb)

        S_init = torch.tanh(self.init_dyn_head(h)) * 1.1
        zeros_u = torch.zeros(U, N, device=device)
        A0 = self.propagate_equilibrium(S_init, g_lof, lof_drive, b_gof, allele_mask, zeros_u, zeros_u, adj_act, adj_inh)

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
            "allele_mask": allele_mask,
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
        allele_mask: torch.Tensor,
        u_inh: torch.Tensor,
        u_act: torch.Tensor,
        adj_act: torch.Tensor,
        adj_inh: torch.Tensor,
    ) -> torch.Tensor:
        clamp_w = torch.sigmoid(self.clamp_strength_raw)
        eff_gate = (g_lof * (1.0 - clamp_w * u_inh)).unsqueeze(-1)
        A_out = A * eff_gate
        # Absent allele nodes contribute ZERO flux (centered at 0, not -0.5!)
        am_3 = allele_mask.unsqueeze(-1)
        A_flux = (A_out - 0.5) * am_3

        alpha_act = F.softplus(self.alpha_act_raw).view(1, 1, -1).clamp(min=0.2, max=2.5)
        alpha_inh = F.softplus(self.alpha_inh_raw).view(1, 1, -1).clamp(min=0.2, max=2.5)
        beta_act = F.softplus(self.beta_act_raw).view(1, 1, -1)
        inh_push = F.softplus(self.drug_inh_bias).view(1, 1, -1)

        m_act = _mm2d(adj_act, A_flux)
        m_inh = _mm2d(adj_inh, A_flux)

        drive = (
            S_init
            + (alpha_act * m_act - alpha_inh * m_inh)
            + b_gof.unsqueeze(-1)
            - lof_drive.unsqueeze(-1)
            + beta_act * u_act.unsqueeze(-1)
            - inh_push * u_inh.unsqueeze(-1)
        )
        return torch.sigmoid(1.5 * drive) * (1.0 - 0.90 * clamp_w * u_inh.unsqueeze(-1)) * am_3

    def propagate_equilibrium(
        self,
        S_init: torch.Tensor,
        g_lof: torch.Tensor,
        lof_drive: torch.Tensor,
        b_gof: torch.Tensor,
        allele_mask: torch.Tensor,
        u_inh: torch.Tensor,
        u_act: torch.Tensor,
        adj_act: torch.Tensor,
        adj_inh: torch.Tensor,
    ) -> torch.Tensor:
        am_3 = allele_mask.unsqueeze(-1)
        A = torch.sigmoid(1.5 * (S_init + b_gof.unsqueeze(-1) - lof_drive.unsqueeze(-1))) * am_3
        lam = self.cfg.damping
        for _ in range(self.cfg.num_steps):
            A_tgt = self._dynamics_step(A, S_init, g_lof, lof_drive, b_gof, allele_mask, u_inh, u_act, adj_act, adj_inh)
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
        t_node: torch.Tensor,
        w_cell: torch.Tensor,
        ep_gate: torch.Tensor,
        g_lof: torch.Tensor,
        allele_mask: torch.Tensor,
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
        consortium_id: Optional[torch.Tensor] = None,
        rppa_pred: Optional[torch.Tensor] = None,
        procan_pred: Optional[torch.Tensor] = None,
        edge_sparsity_loss: Optional[torch.Tensor] = None,
        is_small_mol_a: Optional[torch.Tensor] = None,
        is_small_mol_b: Optional[torch.Tensor] = None,
        return_traces: bool = False,
    ) -> Dict[str, torch.Tensor]:
        dSA = SA - S0
        dSB = SB - S0

        u_tot_a = u_inh_a + u_act_a
        u_tot_b = u_inh_b + u_act_b
        # Exact zero-boundary gate: guarantees 0.0000 for DMSO, Zqxplorbium, OR allele-mismatched drugs!
        g_zero = torch.tanh(u_tot_a.sum(dim=-1) * 4.0) * torch.tanh(u_tot_b.sum(dim=-1) * 4.0)

        # ---- Exact Multi-Hop Signed Causal Graph Diffusion ----
        s_a = (u_act_a - u_inh_a) * g_lof
        s_b = (u_act_b - u_inh_b) * g_lof
        p1_a, p1_b = torch.mm(s_a, self.P1_T), torch.mm(s_b, self.P1_T)
        p2_a, p2_b = torch.mm(s_a, self.P2_T), torch.mm(s_b, self.P2_T)
        p3_a, p3_b = torch.mm(s_a, self.P3_T), torch.mm(s_b, self.P3_T)

        q1_a, q1_b = torch.mm(u_tot_a, self.Q1_T), torch.mm(u_tot_b, self.Q1_T)
        q2_a, q2_b = torch.mm(u_tot_a, self.Q2_T), torch.mm(u_tot_b, self.Q2_T)
        q3_a, q3_b = torch.mm(u_tot_a, self.Q3_T), torch.mm(u_tot_b, self.Q3_T)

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

        cross_talk = self.cross_talk_proj(torch.cat([
            eA * eB, dA * dB, wA * wB, eA * wB + eB * wA, rebound_cross,
            eA + eB, dA + dB, wA + wB,
        ], dim=-1))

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

        def _safe_norm(x: torch.Tensor, dim) -> torch.Tensor:
            return torch.sqrt((x * x).sum(dim=dim) + 1e-8)

        def _cos(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return (x * y).sum(dim=-1) / (_safe_norm(x, -1) * _safe_norm(y, -1) + 1e-4)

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

        # Allele-driver engagement features (Upgrade 1 — distinguishes mutant-driver hit + bypass hit vs redundant pocket!)
        active_allele = self.node_is_allele.unsqueeze(0) * allele_mask
        allele_hit_a = (u_inh_a * active_allele).sum(dim=-1)
        allele_hit_b = (u_inh_b * active_allele).sum(dim=-1)
        allele_plus_partner = allele_hit_a * (1.0 - prim_jaccard) * (u_tot_b.sum(dim=-1) > 0).float() + \
                              allele_hit_b * (1.0 - prim_jaccard) * (u_tot_a.sum(dim=-1) > 0).float()
        allele_fb_couple = (allele_hit_a * (F.relu(p2_a) * u_inh_b + F.relu(p3_a) * u_inh_b).sum(dim=-1) +
                            allele_hit_b * (F.relu(p2_b) * u_inh_a + F.relu(p3_b) * u_inh_a).sum(dim=-1))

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
            torch.log1p(torch.sqrt(u_tot_a.sum(dim=-1) * u_tot_b.sum(dim=-1) + 1e-8)),
            (dSA * dSB).sum(dim=(1, 2)) / (_safe_norm(dSA, (1, 2)) * _safe_norm(dSB, (1, 2)) + 1e-4),
            (anchor_viab + lib_auc) * 0.5,
            torch.log1p(fb_hop1), torch.log1p(fb_hop2), torch.log1p(fb_hop3),
            torch.log1p(ser_hop1), torch.log1p(ser_hop2),
            _cos(u_tot_a, u_tot_b),
            _cos(q1_a, u_tot_b) + _cos(q1_b, u_tot_a),
            _cos(q2_a, u_tot_b) + _cos(q2_b, u_tot_a),
            _cos(q3_a, u_tot_b) + _cos(q3_b, u_tot_a),
            _cos(p1_a, p1_b), _cos(p2_a, p2_b), _cos(p3_a, p3_b),
            _cos(q1_a, q1_b), _cos(q2_a, q2_b),
            bliss_exp, v_min, v_max, co_kill,
            prim_jaccard, lc_mean, lc_diff,
            torch.log1p(allele_plus_partner),
            torch.log1p(allele_fb_couple),
            (allele_hit_a + allele_hit_b),
        ], dim=-1)  # 36 dims

        cell_out = self.cell_syn_head(z_cell)
        sd_a_scalars = torch.stack([
            anchor_viab, lc_a, torch.log1p(u_tot_a.sum(dim=-1)),
            (dSA_s[:, :, 0] * self.pro_surv_mask.unsqueeze(0)).sum(dim=-1),
            (dSA_s[:, :, 0] * self.pro_death_mask.unsqueeze(0)).sum(dim=-1),
            allele_hit_a,
        ], dim=-1)
        sd_b_scalars = torch.stack([
            lib_auc, lc_b, torch.log1p(u_tot_b.sum(dim=-1)),
            (dSB_s[:, :, 0] * self.pro_surv_mask.unsqueeze(0)).sum(dim=-1),
            (dSB_s[:, :, 0] * self.pro_death_mask.unsqueeze(0)).sum(dim=-1),
            allele_hit_b,
        ], dim=-1)
        drug_a_out = self.single_drug_syn_head(torch.cat([eA, dA, wA, z_cell, sd_a_scalars], dim=-1))
        drug_b_out = self.single_drug_syn_head(torch.cat([eB, dB, wB, z_cell, sd_b_scalars], dim=-1))
        mono_sym_out = 0.5 * (drug_a_out + drug_b_out)
        rp_damp = float(getattr(self.cfg, "redundant_pocket_damp", 0.0))
        if rp_damp > 0.0:
            # Biophysical same-pocket saturation: identical-pocket small molecules cannot hallucinate additive synergy!
            # When redundant_pocket_smallmol_only=True, extracellular mAb (fp_norm==0) + intracellular TKI (fp_norm>0)
            # bind non-overlapping epitopes (e.g. Trastuzumab + Tucatinib) and are NEVER penalized as same-pocket!
            red_base = prim_jaccard * _cos(u_tot_a, u_tot_b).clamp(0.0, 1.0)
            if getattr(self.cfg, "redundant_pocket_smallmol_only", False) and is_small_mol_a is not None and is_small_mol_b is not None:
                red_base = red_base * is_small_mol_a * is_small_mol_b
            red_score = red_base.clamp(0.0, 1.0).unsqueeze(-1)
            mono_sym_out = mono_sym_out * (1.0 - rp_damp * red_score)

        h_syn = self.syn_trunk(torch.cat([p0, p1, p2, pmax, cross_talk, bio_scalars, z_cell], dim=-1))
        reg_inter = self.syn_reg_head(h_syn)
        cls_inter = self.syn_cls_head(h_syn).squeeze(-1)

        reg_tot = cell_out[:, :3] + mono_sym_out[:, :3] + reg_inter
        if self.consortium_scale is not None and consortium_id is not None:
            sc = self.consortium_scale[consortium_id]
            bs = self.consortium_bias[consortium_id]
            reg_tot = reg_tot * sc + bs
        cls_tot = cell_out[:, 3] + mono_sym_out[:, 3] + cls_inter + self.syn_logit_bias

        prob_coup = float(getattr(self.cfg, "prob_dauc_coupling", 0.0))
        dauc_raw = reg_tot[:, 0] + (prob_coup * torch.sigmoid(cls_tot) if prob_coup > 0.0 else 0.0)
        delta_auc = dauc_raw * g_zero
        delta_emax = reg_tot[:, 1] * g_zero   # MuSyC Efficacy Gain (beta)
        delta_xmid = reg_tot[:, 2] * g_zero   # MuSyC Potency Shift (alpha)
        syn_logit = cls_tot * g_zero + (-20.0) * (1.0 - g_zero)
        # Exact 2D viability obeys single-agent boundary: if conc_a=0 or conc_b=0 -> g_zero=0 -> viab_ab = anchor_viab * lib_auc = single agent!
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
        if procan_pred is not None:
            out["procan_pred"] = procan_pred
        if edge_sparsity_loss is not None:
            out["edge_sparsity_loss"] = edge_sparsity_loss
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
        procan_pca: Optional[torch.Tensor] = None,
        fm_emb: Optional[torch.Tensor] = None,
        dti_pic50_a: Optional[torch.Tensor] = None,
        dti_prob_a: Optional[torch.Tensor] = None,
        dti_pic50_b: Optional[torch.Tensor] = None,
        dti_prob_b: Optional[torch.Tensor] = None,
        consortium_id: Optional[torch.Tensor] = None,
        return_traces: bool = False,
    ) -> Dict[str, torch.Tensor]:
        adj_act, adj_inh, sp_loss = self.get_effective_adjacencies()
        c_state = self.encode_cell_baseline(
            cell_node, cell_global, cell_pca, rppa_pca, procan_pca, fm_emb, adj_act, adj_inh
        )
        S_init, S0 = c_state["S_init"], c_state["S0"]
        g_lof, lof_drive, b_gof, am = c_state["g_lof"], c_state["lof_drive"], c_state["b_gof"], c_state["allele_mask"]

        u_inh_a, u_act_a = self.compute_hill_occupancy(pic50_a, is_prim_a, sign_a, conc_a, fp_a, am, dti_pic50_a, dti_prob_a)
        u_inh_b, u_act_b = self.compute_hill_occupancy(pic50_b, is_prim_b, sign_b, conc_b, fp_b, am, dti_pic50_b, dti_prob_b)
        u_inh_ab = 1.0 - (1.0 - u_inh_a) * (1.0 - u_inh_b)
        u_act_ab = 1.0 - (1.0 - u_act_a) * (1.0 - u_act_b)

        c_ref = torch.full_like(conc_a, 2.5)
        u_inh_a_ref, u_act_a_ref = self.compute_hill_occupancy(pic50_a, is_prim_a, sign_a, c_ref, fp_a, am, dti_pic50_a, dti_prob_a)
        u_inh_b_ref, u_act_b_ref = self.compute_hill_occupancy(pic50_b, is_prim_b, sign_b, c_ref, fp_b, am, dti_pic50_b, dti_prob_b)

        S_5 = self.propagate_equilibrium(
            S_init.repeat(5, 1, 1),
            g_lof.repeat(5, 1),
            lof_drive.repeat(5, 1),
            b_gof.repeat(5, 1),
            am.repeat(5, 1),
            torch.cat([u_inh_a, u_inh_b, u_inh_ab, u_inh_a_ref, u_inh_b_ref], dim=0),
            torch.cat([u_act_a, u_act_b, u_act_ab, u_act_a_ref, u_act_b_ref], dim=0),
            adj_act,
            adj_inh,
        )
        SA, SB, SAB, SA_ref, SB_ref = S_5.chunk(5, dim=0)

        omics_cat = torch.cat([S0[:, :, 0], c_state["z_omics"]], dim=-1)
        rppa_pred = self.rppa_head(omics_cat) if self.rppa_head is not None else None
        procan_pred = self.procan_head(omics_cat) if self.procan_head is not None else None
        anchor_viab, _ = self.predict_monotherapy_viability(S0, c_state["w_cell"], c_state["vuln"], SA_ref, u_inh_a, u_act_a, c_state["z_cell"])
        lib_auc, lib_emax = self.predict_monotherapy_viability(S0, c_state["w_cell"], c_state["vuln"], SB_ref, u_inh_b, u_act_b, c_state["z_cell"])

        sm_a = (fp_a.abs().sum(dim=-1) > 0.5).float() if fp_a is not None else None
        sm_b = (fp_b.abs().sum(dim=-1) > 0.5).float() if fp_b is not None else None

        return self._compute_synergy_readout(
            S0, c_state["z_cell"], c_state["t_node"], c_state["w_cell"], c_state["ep_gate"], g_lof, am,
            SA, SB, SAB, u_inh_a, u_act_a, u_inh_b, u_act_b,
            is_prim_a, is_prim_b, conc_a, conc_b,
            anchor_viab, lib_auc, lib_emax,
            consortium_id=consortium_id,
            rppa_pred=rppa_pred,
            procan_pred=procan_pred,
            edge_sparsity_loss=sp_loss,
            is_small_mol_a=sm_a,
            is_small_mol_b=sm_b,
            return_traces=return_traces,
        )

    def forward_monotherapy_only(
        self,
        cell_node: torch.Tensor,
        cell_global: torch.Tensor,
        pic50: torch.Tensor,
        is_prim: torch.Tensor,
        sign: torch.Tensor,
        conc: torch.Tensor,
        fp: Optional[torch.Tensor] = None,
        cell_pca: Optional[torch.Tensor] = None,
        rppa_pca: Optional[torch.Tensor] = None,
        procan_pca: Optional[torch.Tensor] = None,
        fm_emb: Optional[torch.Tensor] = None,
        dti_pic50: Optional[torch.Tensor] = None,
        dti_prob: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        adj_act, adj_inh, _ = self.get_effective_adjacencies()
        c_state = self.encode_cell_baseline(
            cell_node, cell_global, cell_pca, rppa_pca, procan_pca, fm_emb, adj_act, adj_inh
        )
        am = c_state["allele_mask"]
        u_inh, u_act = self.compute_hill_occupancy(pic50, is_prim, sign, conc, fp, am, dti_pic50, dti_prob)
        c_ref = torch.full_like(conc, 2.5)
        u_inh_ref, u_act_ref = self.compute_hill_occupancy(pic50, is_prim, sign, c_ref, fp, am, dti_pic50, dti_prob)
        S_ref = self.propagate_equilibrium(
            c_state["S_init"], c_state["g_lof"], c_state["lof_drive"], c_state["b_gof"], am,
            u_inh_ref, u_act_ref, adj_act, adj_inh,
        )
        viab, emax = self.predict_monotherapy_viability(
            c_state["S0"], c_state["w_cell"], c_state["vuln"], S_ref, u_inh, u_act, c_state["z_cell"]
        )
        return {"viability": viab, "emax": emax, "u_inh": u_inh, "u_act": u_act}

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
        uniq_procan_pca: Optional[torch.Tensor] = None,
        uniq_fm_emb: Optional[torch.Tensor] = None,
        drug_dti_pic50_all: Optional[torch.Tensor] = None,
        drug_dti_prob_all: Optional[torch.Tensor] = None,
        consortium_id: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Ultra-fast deduplicated cell & single-drug equilibrium forward pass for batch training/inference."""
        device = uniq_cell_node.device
        adj_act, adj_inh, sp_loss = self.get_effective_adjacencies()
        c_state = self.encode_cell_baseline(
            uniq_cell_node, uniq_cell_global, uniq_cell_pca, uniq_rppa_pca, uniq_procan_pca, uniq_fm_emb, adj_act, adj_inh
        )
        S_init_u, S0_u = c_state["S_init"], c_state["S0"]
        g_lof_u, lof_u, b_gof_u, am_u = c_state["g_lof"], c_state["lof_drive"], c_state["b_gof"], c_state["allele_mask"]

        omics_cat_u = torch.cat([S0_u[:, :, 0], c_state["z_omics"]], dim=-1)
        rppa_pred_u = self.rppa_head(omics_cat_u) if self.rppa_head is not None else None
        procan_pred_u = self.procan_head(omics_cat_u) if self.procan_head is not None else None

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

        dti_p_s = drug_dti_pic50_all[sd_idx] if drug_dti_pic50_all is not None else None
        dti_pr_s = drug_dti_prob_all[sd_idx] if drug_dti_prob_all is not None else None
        u_inh_s, u_act_s = self.compute_hill_occupancy(
            drug_pic50_all[sd_idx], drug_prim_all[sd_idx], drug_sign_all[sd_idx],
            sq_conc, drug_fp_all[sd_idx], am_u[sc_local], dti_p_s, dti_pr_s,
        )

        inv_A, inv_B, inv_Aref, inv_Bref = inv_single.chunk(4, dim=0)
        u_inh_a, u_act_a = u_inh_s[inv_A], u_act_s[inv_A]
        u_inh_b, u_act_b = u_inh_s[inv_B], u_act_s[inv_B]
        u_inh_ab = 1.0 - (1.0 - u_inh_a) * (1.0 - u_inh_b)
        u_act_ab = 1.0 - (1.0 - u_act_a) * (1.0 - u_act_b)

        c_comb = torch.cat([sc_local, cell_inv], dim=0)
        S_run = self.propagate_equilibrium(
            S_init_u[c_comb], g_lof_u[c_comb], lof_u[c_comb], b_gof_u[c_comb], am_u[c_comb],
            torch.cat([u_inh_s, u_inh_ab], dim=0),
            torch.cat([u_act_s, u_act_ab], dim=0),
            adj_act, adj_inh,
        )
        S_sing, SAB = S_run[:U_s], S_run[U_s:]

        S0 = S0_u[cell_inv]
        z_cell = c_state["z_cell"][cell_inv]
        t_node = c_state["t_node"][cell_inv]
        w_cell = c_state["w_cell"][cell_inv]
        ep_gate = c_state["ep_gate"][cell_inv]
        g_lof = g_lof_u[cell_inv]
        am = am_u[cell_inv]
        vuln = c_state["vuln"][cell_inv]

        SA = S_sing[inv_A]
        SB = S_sing[inv_B]
        SA_ref = S_sing[inv_Aref]
        SB_ref = S_sing[inv_Bref]

        anchor_viab, _ = self.predict_monotherapy_viability(S0, w_cell, vuln, SA_ref, u_inh_a, u_act_a, z_cell)
        lib_auc, lib_emax = self.predict_monotherapy_viability(S0, w_cell, vuln, SB_ref, u_inh_b, u_act_b, z_cell)

        sm_a = (drug_fp_all[anchor_idx].abs().sum(dim=-1) > 0.5).float()
        sm_b = (drug_fp_all[lib_idx].abs().sum(dim=-1) > 0.5).float()

        out = self._compute_synergy_readout(
            S0, z_cell, t_node, w_cell, ep_gate, g_lof, am,
            SA, SB, SAB, u_inh_a, u_act_a, u_inh_b, u_act_b,
            drug_prim_all[anchor_idx], drug_prim_all[lib_idx], conc_a, conc_b,
            anchor_viab, lib_auc, lib_emax,
            consortium_id=consortium_id,
            edge_sparsity_loss=sp_loss,
            is_small_mol_a=sm_a,
            is_small_mol_b=sm_b,
        )
        if rppa_pred_u is not None:
            out["rppa_pred_uniq"] = rppa_pred_u
        if procan_pred_u is not None:
            out["procan_pred_uniq"] = procan_pred_u
        return out
