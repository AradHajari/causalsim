"""CausalGym: GPU/MPS-Vectorized, Differentiable, Physics-Constrained Oncology RL Environment.

"Isaac Gym for Cancer Biology" — wraps the verified 5-seed `CausalSim v8.2` production ensemble
in a batched, Gymnasium-style PyTorch environment capable of executing thousands of parallel
virtual patient-drug experiments per second on Apple Silicon MPS / CUDA / CPU, with:

1. Pre-staged cohort tensors & cached baseline signaling encodings (`encode_cell_baseline`) across
   all 3,417 CORAL-aligned TCGA patients (8 indications) or 2,105 DepMap cell lines.
2. Vectorized `step_batch` / `step` supporting catalog drugs, cold-start SMILES (`ColdStartKinomeDTI`),
   monotherapy baselines, and exact batched Virtual CRISPR KO / OE interventions.
3. Built-in anti-reward-hacking Sim-to-Real guardrails:
   - Split-conformal 90% lower bound (`conformal_lo90`)
   - 5-seed epistemic uncertainty penalty (`sigma_epi`)
   - Live Jurkat lymphoid off-target toxicity counter-screen
   - Verified human unbound clinical plasma `C_max,free` feasibility bounds
4. Differentiable continuous-dose optimizer (`optimize_dose_autograd`) that backpropagates
   directly through the frozen 5-seed causal ODE ensemble w.r.t. `(log_conc_a, log_conc_b)`
   under exact clinical free `C_max` constraints.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from simulator.interpret_v8 import (
    drug_tensors_v8,
    resolve_cell_idx_v8,
    resolve_drug_name_v8,
)
from simulator.oracle_v8 import CausalSimOracleV8, get_oracle_v8


TCGA_COHORTS: Tuple[str, ...] = (
    "PAAD",
    "LUAD",
    "BRCA",
    "COADREAD",
    "OV",
    "UCEC",
    "GBM",
    "SKCM",
)


@dataclass
class RewardConfig:
    """Anti-reward-hacking Conservative Sim-to-Real Reward weights."""

    alpha_orr: float = 0.25
    lambda_epi: float = 1.50
    lambda_tox: float = 1.80
    tau_tox: float = 0.055
    lambda_cmax: float = 0.50
    responder_dauc_thresh: float = 0.055
    responder_prob_thresh: float = 0.45
    responder_viab_thresh: float = 0.72
    combo_deep_viab_thresh: float = 0.50
    combo_syn_viab_thresh: float = 0.58
    combo_syn_dauc_thresh: float = 0.025
    combo_strong_syn_viab_thresh: float = 0.62


def compute_preclinical_responder_mask(
    viab_mono: np.ndarray,
    viab_combo: Optional[np.ndarray] = None,
    delta_auc: Optional[np.ndarray] = None,
    baseline_resp_mask: Optional[np.ndarray] = None,
    cfg: Optional[RewardConfig] = None,
) -> np.ndarray:
    """Unified preclinical 72h AUC viability response classifier (NOT clinical RECIST ORR).

    - Monotherapy responder: 72h AUC viability <= 0.72 (>=28% viability reduction).
    - Combination responder: baseline responder OR deep >=50% viability reduction (viab <= 0.50)
      OR synergistic conversion (viab <= 0.58 with Bliss dAUC >= +0.025, or viab <= 0.62 with
      strong Bliss dAUC >= +0.055). Prevents purely additive cytotoxic/pan-mTOR monotherapy potency
      from inflating rescue conversion to an unrealistic 100%.
    """
    rcfg = cfg if cfg is not None else RewardConfig()
    base = (
        np.asarray(baseline_resp_mask, dtype=bool)
        if baseline_resp_mask is not None
        else (np.asarray(viab_mono, dtype=np.float64) <= rcfg.responder_viab_thresh)
    )
    if viab_combo is None or delta_auc is None:
        return base
    vab = np.asarray(viab_combo, dtype=np.float64)
    dm = np.asarray(delta_auc, dtype=np.float64)
    return (
        base
        | (vab <= rcfg.combo_deep_viab_thresh)
        | ((vab <= rcfg.combo_syn_viab_thresh) & (dm >= rcfg.combo_syn_dauc_thresh))
        | ((vab <= rcfg.combo_strong_syn_viab_thresh) & (dm >= rcfg.responder_dauc_thresh))
    )


@dataclass
class CausalGymAction:
    """Single virtual oncology experiment action in CausalGym."""

    drug_a: Optional[str] = None
    conc_a_uM: float = 1.0
    drug_b: Optional[str] = None
    conc_b_uM: float = 0.0
    custom_smiles_a: Optional[str] = None
    custom_smiles_b: Optional[str] = None
    known_targets_a: Optional[Dict[str, float]] = None
    known_targets_b: Optional[Dict[str, float]] = None
    crispr_interventions: Optional[List[Tuple[str, str]]] = None
    label: Optional[str] = None


class CausalGym:
    """GPU/MPS-Vectorized Differentiable Oncology Simulation Environment."""

    def __init__(
        self,
        cohort: str = "PAAD",
        max_patients: Optional[int] = None,
        device: Optional[str] = None,
        use_all_seeds: bool = True,
        oracle: Optional[CausalSimOracleV8] = None,
        patient_indices: Optional[Sequence[int]] = None,
        cell_lines: Optional[Sequence[str]] = None,
        reward_cfg: Optional[RewardConfig] = None,
    ) -> None:
        self.oracle: CausalSimOracleV8 = oracle if oracle is not None else get_oracle_v8()
        self.bundle = self.oracle.bundle
        self.device = torch.device(device) if device is not None else self.oracle.device
        self.use_all_seeds = bool(use_all_seeds)
        self.reward_cfg = reward_cfg if reward_cfg is not None else RewardConfig()

        # Bind models on requested device (zero-copy when matching oracle.device.type)
        from simulator.train_v8 import build_model_from_bundle_v8

        all_models = self.oracle.models if self.use_all_seeds else self.oracle.models[:1]
        all_preps = self.oracle.prep_states if self.use_all_seeds else self.oracle.prep_states[:1]
        self.models: List[torch.nn.Module] = []
        self.prep_states: List[Dict[str, Any]] = []
        for m, ps in zip(all_models, all_preps):
            m_dev = next(m.parameters()).device
            if m_dev.type != self.device.type:
                m_copy = build_model_from_bundle_v8(self.bundle, m.cfg, device=self.device)
                m_copy.load_state_dict(m.state_dict())
                m_copy.to(self.device)
                m_copy.eval()
                self.models.append(m_copy)
            else:
                self.device = m_dev
                m.eval()
                self.models.append(m)
            self.prep_states.append(ps)
        self.n_seeds = len(self.models)

        # Precompute ADME CYP mask & cached drug catalog tensors on device
        adme_np = np.array(
            [0.0 if str(g).startswith("CYP") else 1.0 for g in self.bundle.graph.nodes],
            dtype=np.float32,
        )
        self._adme_mask_np = adme_np
        self._drug_pic50_all = torch.tensor(self.bundle.drug_pic50 * adme_np[None, :], dtype=torch.float32, device=self.device)
        self._drug_prim_all = torch.tensor(self.bundle.drug_is_primary * adme_np[None, :], dtype=torch.float32, device=self.device)
        self._drug_sign_all = torch.tensor(self.bundle.drug_action_sign, dtype=torch.float32, device=self.device)
        self._drug_fp_all = torch.tensor(self.bundle.drug_fp, dtype=torch.float32, device=self.device)
        self._drug_dti_p_all = torch.tensor(self.bundle.drug_dti_pic50 * adme_np[None, :], dtype=torch.float32, device=self.device)
        self._drug_dti_pr_all = torch.tensor(self.bundle.drug_dti_prob * adme_np[None, :], dtype=torch.float32, device=self.device)
        self._smiles_cache: Dict[str, Tuple[torch.Tensor, ...]] = {}

        # Pre-stage PCA projection matrices per seed on device for fast batched CRISPR PCA updates
        self._pca_mats: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        for ps in self.prep_states:
            pst = ps.get("pca_state")
            if pst and "V_k" in pst:
                self._pca_mats.append((
                    torch.tensor(pst["mean"], dtype=torch.float32, device=self.device),
                    torch.tensor(pst["V_k"], dtype=torch.float32, device=self.device),
                    torch.tensor(pst["pc_std"], dtype=torch.float32, device=self.device),
                ))
            else:
                self._pca_mats.append(None)

        # Pre-stage effective adjacencies & Jurkat counter-screen baseline per seed
        self._adj_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._jurkat_state_cache: List[Dict[str, torch.Tensor]] = []
        self._init_static_caches()

        # Cohort state (initialized by reset)
        self.cohort: str = cohort
        self.n_patients: int = 0
        self.patient_ids: List[str] = []
        self.patient_meta: Any = None
        self.is_tcga: bool = True
        self._cell_node: Optional[torch.Tensor] = None
        self._cell_global: Optional[torch.Tensor] = None
        self._cell_pca_per_seed: List[Optional[torch.Tensor]] = []
        self._rppa_pca_per_seed: List[Optional[torch.Tensor]] = []
        self._procan_pca_per_seed: List[Optional[torch.Tensor]] = []
        self._fm_emb_per_seed: List[Optional[torch.Tensor]] = []
        self._baseline_state_cache: List[Dict[str, torch.Tensor]] = []

        self._total_evals_counter: int = 0
        self.reset(cohort=cohort, max_patients=max_patients, patient_indices=patient_indices, cell_lines=cell_lines)

    @torch.no_grad()
    def _init_static_caches(self) -> None:
        ji = resolve_cell_idx_v8(self.bundle, "JURKAT")
        self.jurkat_idx = ji
        j_glob = torch.tensor(self.bundle.cell_global[ji : ji + 1], dtype=torch.float32, device=self.device)
        for m, ps in zip(self.models, self.prep_states):
            adj_act, adj_inh, _ = m.get_effective_adjacencies()
            self._adj_cache.append((adj_act.detach(), adj_inh.detach()))
            j_node = torch.tensor(ps["X_std"][ji : ji + 1], dtype=torch.float32, device=self.device)
            j_cp = torch.tensor(ps["C_pca"][ji : ji + 1], dtype=torch.float32, device=self.device) if ps.get("C_pca") is not None else None
            j_rp = torch.tensor(ps["R_pca"][ji : ji + 1], dtype=torch.float32, device=self.device) if ps.get("R_pca") is not None else None
            j_pp = torch.tensor(ps["P_pca"][ji : ji + 1], dtype=torch.float32, device=self.device) if ps.get("P_pca") is not None else None
            j_fm = torch.tensor(ps["FM_std"][ji : ji + 1], dtype=torch.float32, device=self.device) if ps.get("FM_std") is not None else None
            st = m.encode_cell_baseline(j_node, j_glob, j_cp, j_rp, j_pp, j_fm, adj_act, adj_inh)
            self._jurkat_state_cache.append({k: v.detach() for k, v in st.items()})

    @torch.no_grad()
    def reset(
        self,
        cohort: Optional[str] = None,
        max_patients: Optional[int] = None,
        patient_indices: Optional[Sequence[int]] = None,
        cell_lines: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Stage a virtual patient/cell cohort onto device and precompute baseline signaling states."""
        t0 = time.perf_counter()
        if cohort is not None:
            self.cohort = cohort
        coh = self.cohort.strip()

        self._cell_pca_per_seed = []
        self._rppa_pca_per_seed = []
        self._procan_pca_per_seed = []
        self._fm_emb_per_seed = []

        if cell_lines is not None:
            self.is_tcga = False
            idxs = [resolve_cell_idx_v8(self.bundle, c) for c in cell_lines]
            if max_patients is not None:
                idxs = idxs[: int(max_patients)]
            arr_idx = np.array(idxs, dtype=np.int64)
            self.patient_meta = self.bundle.cell_meta.iloc[arr_idx].reset_index(drop=True)
            self.patient_ids = [str(x) for x in self.patient_meta["CellLineName"].tolist()]
            self._cell_node = torch.tensor(self.prep_states[0]["X_std"][arr_idx], dtype=torch.float32, device=self.device)
            self._cell_global = torch.tensor(self.bundle.cell_global[arr_idx], dtype=torch.float32, device=self.device)
            for ps in self.prep_states:
                self._cell_pca_per_seed.append(
                    torch.tensor(ps["C_pca"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("C_pca") is not None else None
                )
                self._rppa_pca_per_seed.append(
                    torch.tensor(ps["R_pca"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("R_pca") is not None else None
                )
                self._procan_pca_per_seed.append(
                    torch.tensor(ps["P_pca"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("P_pca") is not None else None
                )
                self._fm_emb_per_seed.append(
                    torch.tensor(ps["FM_std"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("FM_std") is not None else None
                )
        elif coh.upper().startswith("DEPMAP:"):
            self.is_tcga = False
            lin_q = coh.split(":", 1)[1].strip()
            meta = self.bundle.cell_meta
            if lin_q.upper() == "ALL":
                arr_idx = np.arange(len(meta), dtype=np.int64)
            else:
                mask = meta["OncotreeLineage"].astype(str).str.lower() == lin_q.lower()
                arr_idx = np.where(mask.to_numpy())[0].astype(np.int64)
                if len(arr_idx) == 0:
                    raise ValueError(f"No DepMap cell lines found for lineage '{lin_q}'.")
            if patient_indices is not None:
                arr_idx = arr_idx[np.asarray(patient_indices, dtype=np.int64)]
            if max_patients is not None:
                arr_idx = arr_idx[: int(max_patients)]
            self.patient_meta = meta.iloc[arr_idx].reset_index(drop=True)
            self.patient_ids = [str(x) for x in self.patient_meta["CellLineName"].tolist()]
            self._cell_node = torch.tensor(self.prep_states[0]["X_std"][arr_idx], dtype=torch.float32, device=self.device)
            self._cell_global = torch.tensor(self.bundle.cell_global[arr_idx], dtype=torch.float32, device=self.device)
            for ps in self.prep_states:
                self._cell_pca_per_seed.append(
                    torch.tensor(ps["C_pca"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("C_pca") is not None else None
                )
                self._rppa_pca_per_seed.append(
                    torch.tensor(ps["R_pca"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("R_pca") is not None else None
                )
                self._procan_pca_per_seed.append(
                    torch.tensor(ps["P_pca"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("P_pca") is not None else None
                )
                self._fm_emb_per_seed.append(
                    torch.tensor(ps["FM_std"][arr_idx], dtype=torch.float32, device=self.device) if ps.get("FM_std") is not None else None
                )
        else:
            # Real CORAL-aligned TCGA PanCancer cohort
            self.is_tcga = True
            self.oracle._ensure_tcga()
            meta = self.oracle._tcga_meta
            if coh.upper() in ("ALL_TCGA", "ALL", "PANCANCER"):
                arr_idx = np.arange(len(meta), dtype=np.int64)
            else:
                mask = meta["cancer_type"].astype(str).str.upper() == coh.upper()
                arr_idx = np.where(mask.to_numpy())[0].astype(np.int64)
                if len(arr_idx) == 0:
                    raise ValueError(f"Unknown TCGA cohort '{coh}'. Valid cohorts: {TCGA_COHORTS} or 'ALL_TCGA'.")
            if patient_indices is not None:
                arr_idx = arr_idx[np.asarray(patient_indices, dtype=np.int64)]
            if max_patients is not None:
                arr_idx = arr_idx[: int(max_patients)]
            self.patient_meta = meta.iloc[arr_idx].reset_index(drop=True)
            self.patient_ids = [str(x) for x in self.patient_meta["sample_id"].tolist()]
            x_np = self.oracle._tcga_X_aligned[arr_idx]
            g_np = self.oracle._tcga_G[arr_idx]
            self._cell_node = torch.tensor(x_np, dtype=torch.float32, device=self.device)
            self._cell_global = torch.tensor(g_np, dtype=torch.float32, device=self.device)
            for s_idx in range(self.n_seeds):
                cp = self._project_pca_tensor(self._cell_node, self._cell_global, s_idx)
                self._cell_pca_per_seed.append(cp)
                self._rppa_pca_per_seed.append(None)
                self._procan_pca_per_seed.append(None)
                self._fm_emb_per_seed.append(None)

        self.n_patients = int(self._cell_node.shape[0])

        # Precompute baseline signaling equilibrium A0 & cell embeddings once per seed!
        self._baseline_state_cache = []
        for s_idx, m in enumerate(self.models):
            adj_act, adj_inh = self._adj_cache[s_idx]
            # Chunk baseline encoding if cohort is huge (e.g., 3,417 patients) to keep memory tidy
            chunk = 512
            if self.n_patients <= chunk:
                st = m.encode_cell_baseline(
                    self._cell_node,
                    self._cell_global,
                    self._cell_pca_per_seed[s_idx],
                    self._rppa_pca_per_seed[s_idx],
                    self._procan_pca_per_seed[s_idx],
                    self._fm_emb_per_seed[s_idx],
                    adj_act,
                    adj_inh,
                )
                self._baseline_state_cache.append({k: v.detach() for k, v in st.items()})
            else:
                parts: Dict[str, List[torch.Tensor]] = {}
                for i0 in range(0, self.n_patients, chunk):
                    i1 = min(i0 + chunk, self.n_patients)
                    cp_c = self._cell_pca_per_seed[s_idx][i0:i1] if self._cell_pca_per_seed[s_idx] is not None else None
                    rp_c = self._rppa_pca_per_seed[s_idx][i0:i1] if self._rppa_pca_per_seed[s_idx] is not None else None
                    pp_c = self._procan_pca_per_seed[s_idx][i0:i1] if self._procan_pca_per_seed[s_idx] is not None else None
                    fm_c = self._fm_emb_per_seed[s_idx][i0:i1] if self._fm_emb_per_seed[s_idx] is not None else None
                    st_c = m.encode_cell_baseline(
                        self._cell_node[i0:i1], self._cell_global[i0:i1],
                        cp_c, rp_c, pp_c, fm_c, adj_act, adj_inh,
                    )
                    for k, v in st_c.items():
                        parts.setdefault(k, []).append(v.detach())
                self._baseline_state_cache.append({k: torch.cat(vs, dim=0) for k, vs in parts.items()})

        return {
            "cohort": self.cohort,
            "n_patients": self.n_patients,
            "is_tcga": self.is_tcga,
            "n_seeds": self.n_seeds,
            "device": str(self.device),
            "reset_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _project_pca_tensor(
        self, x_node: torch.Tensor, c_glob: torch.Tensor, seed_idx: int
    ) -> Optional[torch.Tensor]:
        pmat = self._pca_mats[seed_idx]
        if pmat is None:
            return None
        mean_t, vk_t, std_t = pmat
        flat = torch.cat([x_node[:, :, :5].reshape(x_node.shape[0], -1), c_glob], dim=-1)
        if flat.shape[1] != mean_t.shape[1]:
            return None
        proj = ((flat - mean_t) @ vk_t) / std_t
        return proj.clamp(-5.0, 5.0)

    def _resolve_drug_tensors(
        self,
        drug_name: Optional[str],
        custom_smiles: Optional[str],
        known_targets: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, str]:
        """Return (pic50, is_prim, sign, fp, dti_p, dti_pr, cmax_uM, label) each shaped [1, ...]."""
        n = self.bundle.graph.num_nodes
        fp_dim = self.bundle.drug_fp.shape[1]
        if custom_smiles:
            smi_clean = custom_smiles.strip()
            kt_key = tuple(sorted((str(k).upper(), round(float(v), 4)) for k, v in (known_targets or {}).items()))
            cache_key = f"{smi_clean}||{kt_key}"
            if cache_key not in self._smiles_cache:
                tup = self.oracle._project_custom_smiles(smi_clean, known_targets=known_targets)
                self._smiles_cache[cache_key] = tuple(t.to(self.device) for t in tup)
            t = self._smiles_cache[cache_key]
            return t[0], t[1], t[2], t[3], t[4], t[5], 1.0, f"SMILES:{smi_clean[:20]}"

        if drug_name is None or str(drug_name).strip() == "" or str(drug_name).lower() == "none":
            z_n = torch.zeros(1, n, dtype=torch.float32, device=self.device)
            z_fp = torch.zeros(1, fp_dim, dtype=torch.float32, device=self.device)
            return z_n, z_n, z_n, z_fp, z_n, z_n, 1.0, "None"

        if str(drug_name).lower() == "zqxplorbium":
            z_n = torch.zeros(1, n, dtype=torch.float32, device=self.device)
            z_fp = torch.zeros(1, fp_dim, dtype=torch.float32, device=self.device)
            return z_n, z_n, z_n, z_fp, z_n, z_n, 10.0, "Zqxplorbium"

        canon = resolve_drug_name_v8(self.bundle, str(drug_name))
        di = self.bundle.drug_to_idx[canon]
        cmax_uM, _ = self.oracle.get_clinical_cmax_uM(canon)
        return (
            self._drug_pic50_all[di : di + 1],
            self._drug_prim_all[di : di + 1],
            self._drug_sign_all[di : di + 1],
            self._drug_fp_all[di : di + 1],
            self._drug_dti_p_all[di : di + 1],
            self._drug_dti_pr_all[di : di + 1],
            float(cmax_uM),
            canon,
        )

    def _apply_crispr_tensor(
        self,
        x_base: torch.Tensor,
        interventions: Sequence[Tuple[str, str]],
    ) -> torch.Tensor:
        """Apply exact Virtual CRISPR KO / OE semantics to a batched (N, 472, 13) node tensor."""
        x = x_base.clone()
        n2i = self.bundle.graph.node_to_idx
        for gene, mode in interventions:
            if gene not in n2i:
                raise KeyError(f"CRISPR target gene '{gene}' not found in 472-node signaling graph.")
            gi = n2i[gene]
            is_allele = bool(self.bundle.node_is_allele[gi] > 0.5)
            m = str(mode).lower()
            if m == "ko":
                if is_allele:
                    x[:, gi, 8] = 0.0
                    x[:, gi, 2] = 0.0
                else:
                    x[:, gi, 0] = -3.0
                    x[:, gi, 1] = -3.0
                    x[:, gi, 2] = 0.0
                    x[:, gi, 3] = 1.0
                    x[:, gi, 5] = -3.0
                    x[:, gi, 6] = -3.0
                    x[:, gi, 7] = -3.0
            elif m in ("oe", "activate", "gof"):
                if is_allele:
                    x[:, gi, 8] = 1.0
                    x[:, gi, 2] = 1.0
                else:
                    x[:, gi, 0] = 3.0
                    x[:, gi, 1] = 3.0
                    x[:, gi, 2] = 1.0
                    x[:, gi, 3] = 0.0
                    x[:, gi, 5] = 3.0
                    x[:, gi, 6] = 3.0
                    x[:, gi, 7] = 3.0
            else:
                raise ValueError(f"Unsupported CRISPR mode '{mode}'; use 'ko' or 'oe'/'activate'.")
        return x

    def _forward_from_cached_state(
        self,
        model: torch.nn.Module,
        c_state: Dict[str, torch.Tensor],
        adj_act: torch.Tensor,
        adj_inh: torch.Tensor,
        pa: torch.Tensor,
        pra: torch.Tensor,
        sga: torch.Tensor,
        ca: torch.Tensor,
        fpa: torch.Tensor,
        dtia_p: torch.Tensor,
        dtia_pr: torch.Tensor,
        pb: torch.Tensor,
        prb: torch.Tensor,
        sgb: torch.Tensor,
        cb: torch.Tensor,
        fpb: torch.Tensor,
        dtib_p: torch.Tensor,
        dtib_pr: torch.Tensor,
        return_traces: bool = False,
        sa_ref_override: Optional[torch.Tensor] = None,
        sb_ref_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact fast forward pass reusing pre-encoded cell baseline state `c_state`."""
        S_init, S0 = c_state["S_init"], c_state["S0"]
        g_lof, lof_drive, b_gof, am = c_state["g_lof"], c_state["lof_drive"], c_state["b_gof"], c_state["allele_mask"]

        u_inh_a, u_act_a = model.compute_hill_occupancy(pa, pra, sga, ca, fpa, am, dtia_p, dtia_pr)
        u_inh_b, u_act_b = model.compute_hill_occupancy(pb, prb, sgb, cb, fpb, am, dtib_p, dtib_pr)
        u_inh_ab = 1.0 - (1.0 - u_inh_a) * (1.0 - u_inh_b)
        u_act_ab = 1.0 - (1.0 - u_act_a) * (1.0 - u_act_b)

        if sa_ref_override is not None and sb_ref_override is not None:
            S_3 = model.propagate_equilibrium(
                S_init.repeat(3, 1, 1),
                g_lof.repeat(3, 1),
                lof_drive.repeat(3, 1),
                b_gof.repeat(3, 1),
                am.repeat(3, 1),
                torch.cat([u_inh_a, u_inh_b, u_inh_ab], dim=0),
                torch.cat([u_act_a, u_act_b, u_act_ab], dim=0),
                adj_act,
                adj_inh,
            )
            SA, SB, SAB = S_3.chunk(3, dim=0)
            SA_ref, SB_ref = sa_ref_override, sb_ref_override
        else:
            c_ref = torch.full_like(ca, 2.5)
            u_inh_a_ref, u_act_a_ref = model.compute_hill_occupancy(pa, pra, sga, c_ref, fpa, am, dtia_p, dtia_pr)
            u_inh_b_ref, u_act_b_ref = model.compute_hill_occupancy(pb, prb, sgb, c_ref, fpb, am, dtib_p, dtib_pr)
            S_5 = model.propagate_equilibrium(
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

        anchor_viab, _ = model.predict_monotherapy_viability(
            S0, c_state["w_cell"], c_state["vuln"], SA_ref, u_inh_a, u_act_a, c_state["z_cell"]
        )
        lib_auc, lib_emax = model.predict_monotherapy_viability(
            S0, c_state["w_cell"], c_state["vuln"], SB_ref, u_inh_b, u_act_b, c_state["z_cell"]
        )
        sm_a = (fpa.abs().sum(dim=-1) > 0.5).float()
        sm_b = (fpb.abs().sum(dim=-1) > 0.5).float()
        cid = torch.zeros((ca.shape[0],), dtype=torch.long, device=ca.device) if model.cfg.num_consortia > 1 else None

        return model._compute_synergy_readout(
            S0, c_state["z_cell"], c_state["t_node"], c_state["w_cell"], c_state["ep_gate"], g_lof, am,
            SA, SB, SAB, u_inh_a, u_act_a, u_inh_b, u_act_b,
            pra, prb, ca, cb,
            anchor_viab, lib_auc, lib_emax,
            consortium_id=cid,
            is_small_mol_a=sm_a,
            is_small_mol_b=sm_b,
            return_traces=return_traces,
        )

    def _normalize_action(self, action: Union[CausalGymAction, Dict[str, Any]]) -> CausalGymAction:
        if isinstance(action, CausalGymAction):
            return action
        return CausalGymAction(
            drug_a=action.get("drug_a"),
            conc_a_uM=float(action.get("conc_a_uM", 1.0)),
            drug_b=action.get("drug_b"),
            conc_b_uM=float(action.get("conc_b_uM", 0.0 if action.get("drug_b") is None else 1.0)),
            custom_smiles_a=action.get("custom_smiles_a"),
            custom_smiles_b=action.get("custom_smiles_b"),
            known_targets_a=action.get("known_targets_a"),
            known_targets_b=action.get("known_targets_b"),
            crispr_interventions=action.get("crispr_interventions"),
            label=action.get("label"),
        )

    @torch.no_grad()
    def step_batch(
        self,
        actions: Sequence[Union[CausalGymAction, Dict[str, Any]]],
        baseline_orr: float = 0.0,
        compute_jurkat: bool = True,
        chunk_size: int = 1024,
        return_per_patient: bool = True,
        reward_cfg: Optional[RewardConfig] = None,
    ) -> Dict[str, Any]:
        """Execute a batch of M virtual oncology actions across all N staged patients on GPU/MPS.

        Returns per-action cohort metrics, conservative Sim-to-Real rewards, Jurkat safety scores,
        clinical C_max compliance, optional per-patient arrays, and exact throughput telemetry.
        """
        t0 = time.perf_counter()
        rcfg = reward_cfg if reward_cfg is not None else self.reward_cfg
        acts = [self._normalize_action(a) for a in actions]
        M = len(acts)
        if M == 0:
            return {"results": [], "elapsed_ms": 0.0, "total_patient_evals": 0, "evals_per_sec": 0.0}

        N = self.n_patients
        S = self.n_seeds

        # Resolve drug tensors for all M actions
        pa_l, pra_l, sga_l, fpa_l, dtia_p_l, dtia_pr_l = [], [], [], [], [], []
        pb_l, prb_l, sgb_l, fpb_l, dtib_p_l, dtib_pr_l = [], [], [], [], [], []
        ca_l, cb_l, cmax_a_l, cmax_b_l, lbl_a_l, lbl_b_l = [], [], [], [], [], []
        has_crispr_any = False

        for act in acts:
            pa, pra, sga, fpa, dap, dapr, cma, la = self._resolve_drug_tensors(act.drug_a, act.custom_smiles_a, act.known_targets_a)
            pb, prb, sgb, fpb, dbp, dbpr, cmb, lb = self._resolve_drug_tensors(act.drug_b, act.custom_smiles_b, act.known_targets_b)
            pa_l.append(pa); pra_l.append(pra); sga_l.append(sga); fpa_l.append(fpa)
            dtia_p_l.append(dap); dtia_pr_l.append(dapr)
            pb_l.append(pb); prb_l.append(prb); sgb_l.append(sgb); fpb_l.append(fpb)
            dtib_p_l.append(dbp); dtib_pr_l.append(dbpr)
            ca_l.append(float(act.conc_a_uM))
            cb_l.append(0.0 if (act.drug_b is None and act.custom_smiles_b is None) else float(act.conc_b_uM))
            cmax_a_l.append(cma)
            cmax_b_l.append(cmb)
            lbl_a_l.append(la)
            lbl_b_l.append(lb)
            if act.crispr_interventions:
                has_crispr_any = True

        pa_m = torch.cat(pa_l, dim=0)        # [M, 472]
        pra_m = torch.cat(pra_l, dim=0)
        sga_m = torch.cat(sga_l, dim=0)
        fpa_m = torch.cat(fpa_l, dim=0)
        dtia_p_m = torch.cat(dtia_p_l, dim=0)
        dtia_pr_m = torch.cat(dtia_pr_l, dim=0)
        pb_m = torch.cat(pb_l, dim=0)
        prb_m = torch.cat(prb_l, dim=0)
        sgb_m = torch.cat(sgb_l, dim=0)
        fpb_m = torch.cat(fpb_l, dim=0)
        dtib_p_m = torch.cat(dtib_p_l, dim=0)
        dtib_pr_m = torch.cat(dtib_pr_l, dim=0)
        ca_m = torch.tensor(ca_l, dtype=torch.float32, device=self.device)
        cb_m = torch.tensor(cb_l, dtype=torch.float32, device=self.device)

        # Allocate outputs across (S, M, N)
        dauc_smn = np.zeros((S, M, N), dtype=np.float32)
        prob_smn = np.zeros((S, M, N), dtype=np.float32)
        va_smn = np.zeros((S, M, N), dtype=np.float32)
        vb_smn = np.zeros((S, M, N), dtype=np.float32)
        vab_smn = np.zeros((S, M, N), dtype=np.float32)
        beta_smn = np.zeros((S, M, N), dtype=np.float32)
        alpha_smn = np.zeros((S, M, N), dtype=np.float32)

        # Jurkat outputs (S, M)
        jurkat_dauc_sm = np.zeros((S, M), dtype=np.float32)
        jurkat_vab_sm = np.ones((S, M), dtype=np.float32)

        # ---- Fast Path A: No CRISPR interventions -> fully cached cell states & large GPU chunks! ----
        if not has_crispr_any:
            total_pairs = M * N
            act_idx_all = torch.arange(M, device=self.device).repeat_interleave(N)
            pat_idx_all = torch.arange(N, device=self.device).repeat(M)

            for s_idx, m in enumerate(self.models):
                adj_act, adj_inh = self._adj_cache[s_idx]
                base_st = self._baseline_state_cache[s_idx]

                out_dauc_s = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
                out_prob_s = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
                out_va_s = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
                out_vb_s = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
                out_vab_s = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
                out_beta_s = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
                out_alpha_s = torch.empty(total_pairs, dtype=torch.float32, device=self.device)

                for i0 in range(0, total_pairs, chunk_size):
                    i1 = min(i0 + chunk_size, total_pairs)
                    ai = act_idx_all[i0:i1]
                    pi = pat_idx_all[i0:i1]
                    c_sub = {k: v[pi] for k, v in base_st.items()}
                    out = self._forward_from_cached_state(
                        m, c_sub, adj_act, adj_inh,
                        pa_m[ai], pra_m[ai], sga_m[ai], ca_m[ai], fpa_m[ai], dtia_p_m[ai], dtia_pr_m[ai],
                        pb_m[ai], prb_m[ai], sgb_m[ai], cb_m[ai], fpb_m[ai], dtib_p_m[ai], dtib_pr_m[ai],
                    )
                    out_dauc_s[i0:i1] = out["delta_auc"]
                    out_prob_s[i0:i1] = torch.sigmoid(out["syn_logit"])
                    out_va_s[i0:i1] = out["anchor_viab"]
                    out_vb_s[i0:i1] = out["lib_auc"]
                    out_vab_s[i0:i1] = out["obs_auc"]
                    out_beta_s[i0:i1] = out["delta_emax"]
                    out_alpha_s[i0:i1] = out["delta_xmid"]

                dauc_smn[s_idx] = out_dauc_s.cpu().numpy().reshape(M, N)
                prob_smn[s_idx] = out_prob_s.cpu().numpy().reshape(M, N)
                va_smn[s_idx] = out_va_s.cpu().numpy().reshape(M, N)
                vb_smn[s_idx] = out_vb_s.cpu().numpy().reshape(M, N)
                vab_smn[s_idx] = out_vab_s.cpu().numpy().reshape(M, N)
                beta_smn[s_idx] = out_beta_s.cpu().numpy().reshape(M, N)
                alpha_smn[s_idx] = out_alpha_s.cpu().numpy().reshape(M, N)
        else:
            # ---- Path B: Batched Virtual CRISPR interventions ----
            # Group actions by identical intervention signature to maximize batch parallelism!
            sig_to_indices: Dict[Tuple[Tuple[str, str], ...], List[int]] = {}
            for m_i, act in enumerate(acts):
                sig = tuple((g, str(md).lower()) for g, md in (act.crispr_interventions or []))
                sig_to_indices.setdefault(sig, []).append(m_i)

            # Batch unique CRISPR-perturbed cell tensors in chunks across interventions!
            sigs = list(sig_to_indices.keys())
            for s_idx, m in enumerate(self.models):
                adj_act, adj_inh = self._adj_cache[s_idx]
                # Batch multiple CRISPR interventions together up to chunk_size!
                # Each unique sig has N patients; pack B_sig = max(1, chunk_size // max(N, 1)) sigs per encode!
                b_sig = max(1, chunk_size // max(N, 1))
                for k0 in range(0, len(sigs), b_sig):
                    sub_sigs = sigs[k0 : k0 + b_sig]
                    # Build perturbed cell tensors for this batch of interventions
                    x_list, g_list, cp_list, rp_list, pp_list, fm_list = [], [], [], [], [], []
                    for sig in sub_sigs:
                        if len(sig) == 0:
                            x_p = self._cell_node
                            cp_p = self._cell_pca_per_seed[s_idx]
                        else:
                            x_p = self._apply_crispr_tensor(self._cell_node, sig)
                            cp_p = self._project_pca_tensor(x_p, self._cell_global, s_idx)
                        x_list.append(x_p)
                        g_list.append(self._cell_global)
                        if cp_p is not None:
                            cp_list.append(cp_p)
                        if self._rppa_pca_per_seed[s_idx] is not None:
                            rp_list.append(self._rppa_pca_per_seed[s_idx])
                        if self._procan_pca_per_seed[s_idx] is not None:
                            pp_list.append(self._procan_pca_per_seed[s_idx])
                        if self._fm_emb_per_seed[s_idx] is not None:
                            fm_list.append(self._fm_emb_per_seed[s_idx])

                    x_cat = torch.cat(x_list, dim=0)
                    g_cat = torch.cat(g_list, dim=0)
                    cp_cat = torch.cat(cp_list, dim=0) if len(cp_list) == len(sub_sigs) else None
                    rp_cat = torch.cat(rp_list, dim=0) if len(rp_list) == len(sub_sigs) else None
                    pp_cat = torch.cat(pp_list, dim=0) if len(pp_list) == len(sub_sigs) else None
                    fm_cat = torch.cat(fm_list, dim=0) if len(fm_list) == len(sub_sigs) else None

                    enc_cat = m.encode_cell_baseline(x_cat, g_cat, cp_cat, rp_cat, pp_cat, fm_cat, adj_act, adj_inh)

                    # Now map actions belonging to sub_sigs into a single forward batch
                    pair_act_idx = []
                    pair_cell_row = []
                    for loc_i, sig in enumerate(sub_sigs):
                        base_row = loc_i * N
                        for act_i in sig_to_indices[sig]:
                            pair_act_idx.extend([act_i] * N)
                            pair_cell_row.extend(range(base_row, base_row + N))

                    ai_t = torch.tensor(pair_act_idx, dtype=torch.long, device=self.device)
                    cr_t = torch.tensor(pair_cell_row, dtype=torch.long, device=self.device)
                    c_sub = {k: v[cr_t] for k, v in enc_cat.items()}
                    out = self._forward_from_cached_state(
                        m, c_sub, adj_act, adj_inh,
                        pa_m[ai_t], pra_m[ai_t], sga_m[ai_t], ca_m[ai_t], fpa_m[ai_t], dtia_p_m[ai_t], dtia_pr_m[ai_t],
                        pb_m[ai_t], prb_m[ai_t], sgb_m[ai_t], cb_m[ai_t], fpb_m[ai_t], dtib_p_m[ai_t], dtib_pr_m[ai_t],
                    )
                    d_np = out["delta_auc"].cpu().numpy()
                    p_np = torch.sigmoid(out["syn_logit"]).cpu().numpy()
                    va_np = out["anchor_viab"].cpu().numpy()
                    vb_np = out["lib_auc"].cpu().numpy()
                    vab_np = out["obs_auc"].cpu().numpy()
                    b_np = out["delta_emax"].cpu().numpy()
                    a_np = out["delta_xmid"].cpu().numpy()

                    cursor = 0
                    for sig in sub_sigs:
                        for act_i in sig_to_indices[sig]:
                            dauc_smn[s_idx, act_i] = d_np[cursor : cursor + N]
                            prob_smn[s_idx, act_i] = p_np[cursor : cursor + N]
                            va_smn[s_idx, act_i] = va_np[cursor : cursor + N]
                            vb_smn[s_idx, act_i] = vb_np[cursor : cursor + N]
                            vab_smn[s_idx, act_i] = vab_np[cursor : cursor + N]
                            beta_smn[s_idx, act_i] = b_np[cursor : cursor + N]
                            alpha_smn[s_idx, act_i] = a_np[cursor : cursor + N]
                            cursor += N

        # ---- Jurkat off-target lymphoid toxicity counter-screen (single tiny batch of size M per seed!) ----
        if compute_jurkat:
            j_idx = torch.zeros(M, dtype=torch.long, device=self.device)
            for s_idx, m in enumerate(self.models):
                adj_act, adj_inh = self._adj_cache[s_idx]
                j_st = {k: v[j_idx] for k, v in self._jurkat_state_cache[s_idx].items()}
                j_out = self._forward_from_cached_state(
                    m, j_st, adj_act, adj_inh,
                    pa_m, pra_m, sga_m, ca_m, fpa_m, dtia_p_m, dtia_pr_m,
                    pb_m, prb_m, sgb_m, cb_m, fpb_m, dtib_p_m, dtib_pr_m,
                )
                jurkat_dauc_sm[s_idx] = j_out["delta_auc"].cpu().numpy()
                jurkat_vab_sm[s_idx] = j_out["obs_auc"].cpu().numpy()

        # Synchronize MPS for honest wall-clock throughput telemetry!
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        total_patient_evals = int(M * N * S + (M * S if compute_jurkat else 0))
        self._total_evals_counter += total_patient_evals

        # Aggregate across seeds & compute conservative Sim-to-Real rewards
        q90 = float(self.oracle.conformal_q90)
        dauc_mean = dauc_smn.mean(axis=0)    # [M, N]
        dauc_std = dauc_smn.std(axis=0)      # [M, N]
        prob_raw_mean = prob_smn.mean(axis=0)
        va_mean = va_smn.mean(axis=0)
        vb_mean = vb_smn.mean(axis=0)
        vab_mean = vab_smn.mean(axis=0)
        beta_mean = beta_smn.mean(axis=0)
        alpha_mean = alpha_smn.mean(axis=0)

        jurkat_dauc_mean = jurkat_dauc_sm.mean(axis=0)  # [M]
        jurkat_vab_mean = jurkat_vab_sm.mean(axis=0)    # [M]

        # Vectorized Platt calibration on raw probs
        from simulator.calibration_v8 import apply_platt_calibrator
        prob_cal_all = apply_platt_calibrator(prob_raw_mean, self.oracle.prob_platt_a, self.oracle.prob_platt_b)
        exact_null_mask = (np.abs(dauc_mean) < 1e-6) & (dauc_std < 1e-6)
        prob_cal_all = np.where(exact_null_mask, 0.0, prob_cal_all)

        hw_all = np.where(exact_null_mask, 0.0, np.maximum(q90, 1.645 * dauc_std))
        lo90_all = dauc_mean - hw_all
        hi90_all = dauc_mean + hw_all

        results: List[Dict[str, Any]] = []
        for i in range(M):
            act = acts[i]
            is_mono = (act.drug_b is None and act.custom_smiles_b is None) or cb_l[i] <= 0.0
            dm = dauc_mean[i]
            ds = dauc_std[i]
            lo = lo90_all[i]
            hi = hi90_all[i]
            pc = prob_cal_all[i]
            va = va_mean[i]
            vb = vb_mean[i]
            vab = vab_mean[i]

            if is_mono:
                # Monotherapy preclinical response: substantial 72h AUC viability reduction (<= 0.72)
                resp_mask = compute_preclinical_responder_mask(va, cfg=rcfg)
            else:
                # Unified deep / synergistic preclinical combination response (prevents additive 100% inflation)
                resp_mask = compute_preclinical_responder_mask(va, viab_combo=vab, delta_auc=dm, cfg=rcfg)

            orr = float(resp_mask.mean()) if N > 0 else 0.0
            delta_orr = orr - float(baseline_orr)
            mean_lo90 = float(lo.mean()) if N > 0 else 0.0
            mean_dauc = float(dm.mean()) if N > 0 else 0.0
            mean_std = float(ds.mean()) if N > 0 else 0.0

            cma = cmax_a_l[i]
            cmb = cmax_b_l[i]
            viol_a = max(0.0, (ca_l[i] - cma) / max(cma, 1e-4)) if ca_l[i] > 0 else 0.0
            viol_b = max(0.0, (cb_l[i] - cmb) / max(cmb, 1e-4)) if (not is_mono and cb_l[i] > 0) else 0.0
            cmax_viol = float(viol_a + viol_b)
            within_cmax = bool(viol_a <= 1e-4 and viol_b <= 1e-4)

            j_dauc = float(jurkat_dauc_mean[i]) if compute_jurkat else 0.0
            j_vab = float(jurkat_vab_mean[i]) if compute_jurkat else 1.0
            # Off-target Jurkat toxicity metric combines synergy-excess in lymphoid T-cells + severe non-specific killing
            j_tox = float(max(0.0, j_dauc) + 0.15 * max(0.0, 0.55 - j_vab)) if compute_jurkat else 0.0
            safety_pass = bool(j_tox <= rcfg.tau_tox)

            # Exact Conservative Sim-to-Real Reward decomposition
            term_lo90 = mean_lo90
            term_orr = rcfg.alpha_orr * delta_orr
            pen_epi = rcfg.lambda_epi * mean_std
            pen_tox = rcfg.lambda_tox * max(0.0, j_tox - rcfg.tau_tox)
            pen_cmax = rcfg.lambda_cmax * cmax_viol
            r_safe = float(term_lo90 + term_orr - pen_epi - pen_tox - pen_cmax)

            # Overlapping clinical DLT check
            dlt_a = set(self.oracle.get_drug_dlt_flags(lbl_a_l[i])) if act.drug_a else set()
            dlt_b = set(self.oracle.get_drug_dlt_flags(lbl_b_l[i])) if act.drug_b else set()
            overlap_dlt = sorted(dlt_a.intersection(dlt_b))

            rec: Dict[str, Any] = {
                "label": act.label or (f"{lbl_a_l[i]} (mono)" if is_mono else f"{lbl_a_l[i]} + {lbl_b_l[i]}"),
                "drug_a": lbl_a_l[i],
                "drug_b": None if is_mono else lbl_b_l[i],
                "conc_a_uM": round(ca_l[i], 5),
                "conc_b_uM": round(cb_l[i], 5),
                "cmax_a_uM": round(cma, 5),
                "cmax_b_uM": round(cmb, 5),
                "within_cmax": within_cmax,
                "cmax_violation": round(cmax_viol, 5),
                "is_monotherapy": is_mono,
                "crispr_interventions": list(act.crispr_interventions or []),
                "mean_delta_auc": round(mean_dauc, 5),
                "median_delta_auc": round(float(np.median(dm)), 5) if N > 0 else 0.0,
                "p90_delta_auc": round(float(np.percentile(dm, 90)), 5) if N > 0 else 0.0,
                "mean_epistemic_std": round(mean_std, 5),
                "mean_conformal_lo90": round(mean_lo90, 5),
                "mean_conformal_hi90": round(float(hi.mean()), 5) if N > 0 else 0.0,
                "mean_syn_prob_cal": round(float(pc.mean()), 4) if N > 0 else 0.0,
                "mean_viab_a": round(float(va.mean()), 4) if N > 0 else 1.0,
                "mean_viab_b": round(float(vb.mean()), 4) if N > 0 else 1.0,
                "mean_combo_viab": round(float(vab.mean()), 4) if N > 0 else 1.0,
                "mean_musyc_beta": round(float(beta_mean[i].mean()), 5) if N > 0 else 0.0,
                "mean_musyc_alpha": round(float(alpha_mean[i].mean()), 5) if N > 0 else 0.0,
                "responder_rate": round(orr, 4),
                "n_responders": int(resp_mask.sum()),
                "n_patients": N,
                "jurkat_delta_auc": round(j_dauc, 5),
                "jurkat_combo_viab": round(j_vab, 4),
                "jurkat_tox_score": round(j_tox, 5),
                "safety_pass": safety_pass,
                "overlapping_dlts": overlap_dlt,
                "conservative_reward": round(r_safe, 5),
                "reward_breakdown": {
                    "term_conformal_lo90": round(term_lo90, 5),
                    "term_orr_lift": round(term_orr, 5),
                    "penalty_epistemic": round(-pen_epi, 5),
                    "penalty_jurkat_tox": round(-pen_tox, 5),
                    "penalty_cmax": round(-pen_cmax, 5),
                    "total_safe_reward": round(r_safe, 5),
                },
            }
            if return_per_patient:
                rec["per_patient"] = {
                    "delta_auc_mean": np.round(dm, 5),
                    "delta_auc_std": np.round(ds, 5),
                    "conformal_lo90": np.round(lo, 5),
                    "conformal_hi90": np.round(hi, 5),
                    "syn_prob_cal": np.round(pc, 4),
                    "viab_a": np.round(va, 4),
                    "viab_b": np.round(vb, 4),
                    "combo_viab": np.round(vab, 4),
                    "responder": resp_mask,
                }
            results.append(rec)

        return {
            "cohort": self.cohort,
            "n_actions": M,
            "n_patients": N,
            "n_seeds": S,
            "device": str(self.device),
            "elapsed_ms": round(elapsed_s * 1000.0, 2),
            "total_patient_evals": total_patient_evals,
            "evals_per_sec": round(total_patient_evals / elapsed_s, 1),
            "results": results,
        }

    def step(
        self,
        action: Union[CausalGymAction, Dict[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Single-action convenience wrapper around `step_batch`."""
        batch_out = self.step_batch([action], **kwargs)
        res = batch_out["results"][0]
        res["elapsed_ms"] = batch_out["elapsed_ms"]
        res["total_patient_evals"] = batch_out["total_patient_evals"]
        res["evals_per_sec"] = batch_out["evals_per_sec"]
        return res

    def optimize_dose_autograd(
        self,
        drug_a: Optional[str] = None,
        drug_b: Optional[str] = None,
        custom_smiles_a: Optional[str] = None,
        custom_smiles_b: Optional[str] = None,
        known_targets_a: Optional[Dict[str, float]] = None,
        known_targets_b: Optional[Dict[str, float]] = None,
        patient_subset: Optional[Sequence[int]] = None,
        n_steps: int = 24,
        lr: float = 0.28,
        min_conc_uM: float = 0.005,
        max_cap_uM: float = 3.0,
        lock_cmax: bool = True,
        init_frac_a: float = 0.90,
        init_frac_b: float = 0.90,
        lambda_epi: float = 1.50,
        lambda_tox: float = 2.00,
        tau_tox: float = 0.045,
        lambda_dose_parsimony: float = 0.004,
    ) -> Dict[str, Any]:
        """Differentiable continuous-dose optimization via PyTorch autograd through the 5-seed ODE ensemble.

        Optimizes continuous `(conc_a_uM, conc_b_uM)` strictly inside `[min_conc_uM, min(C_max, max_cap_uM)]`
        maximizing the conservative Sim-to-Real objective (Cohort Synergy Lower Bound - Epistemic Variance
        - Jurkat Off-Target Toxicity - Dose Parsimony) across the target responder sub-cohort!
        """
        t0 = time.perf_counter()
        pa, pra, sga, fpa, dtia_p, dtia_pr, cma, lbl_a = self._resolve_drug_tensors(drug_a, custom_smiles_a, known_targets_a)
        pb, prb, sgb, fpb, dtib_p, dtib_pr, cmb, lbl_b = self._resolve_drug_tensors(drug_b, custom_smiles_b, known_targets_b)

        max_a = float(min(cma, max_cap_uM)) if lock_cmax else float(max_cap_uM)
        max_b = float(min(cmb, max_cap_uM)) if lock_cmax else float(max_cap_uM)
        min_a = float(min(min_conc_uM, max_a * 0.1))
        min_b = float(min(min_conc_uM, max_b * 0.1))

        # Select target sub-cohort (cap at 64 representative patients for sub-second autograd speed)
        if patient_subset is not None and len(patient_subset) > 0:
            sub_idx = np.asarray(patient_subset, dtype=np.int64)[:64]
        else:
            step = max(1, self.n_patients // 64)
            sub_idx = np.arange(0, self.n_patients, step, dtype=np.int64)[:64]
        sub_t = torch.tensor(sub_idx, dtype=torch.long, device=self.device)
        B = int(sub_t.shape[0])

        # Pre-expand drug tensors & precompute constant c_ref=2.5 states (SA_ref, SB_ref) once!
        pa_b = pa.expand(B, -1); pra_b = pra.expand(B, -1); sga_b = sga.expand(B, -1); fpa_b = fpa.expand(B, -1)
        dtia_p_b = dtia_p.expand(B, -1); dtia_pr_b = dtia_pr.expand(B, -1)
        pb_b = pb.expand(B, -1); prb_b = prb.expand(B, -1); sgb_b = sgb.expand(B, -1); fpb_b = fpb.expand(B, -1)
        dtib_p_b = dtib_p.expand(B, -1); dtib_pr_b = dtib_pr.expand(B, -1)

        sub_states: List[Dict[str, torch.Tensor]] = []
        sa_refs: List[torch.Tensor] = []
        sb_refs: List[torch.Tensor] = []
        j_sa_refs: List[torch.Tensor] = []
        j_sb_refs: List[torch.Tensor] = []

        with torch.no_grad():
            c_ref_b = torch.full((B,), 2.5, dtype=torch.float32, device=self.device)
            c_ref_1 = torch.full((1,), 2.5, dtype=torch.float32, device=self.device)
            for s_idx, m in enumerate(self.models):
                adj_act, adj_inh = self._adj_cache[s_idx]
                cst = {k: v[sub_t].detach() for k, v in self._baseline_state_cache[s_idx].items()}
                sub_states.append(cst)
                ua_r, uaa_r = m.compute_hill_occupancy(pa_b, pra_b, sga_b, c_ref_b, fpa_b, cst["allele_mask"], dtia_p_b, dtia_pr_b)
                ub_r, uba_r = m.compute_hill_occupancy(pb_b, prb_b, sgb_b, c_ref_b, fpb_b, cst["allele_mask"], dtib_p_b, dtib_pr_b)
                s_ref_2 = m.propagate_equilibrium(
                    cst["S_init"].repeat(2, 1, 1), cst["g_lof"].repeat(2, 1), cst["lof_drive"].repeat(2, 1),
                    cst["b_gof"].repeat(2, 1), cst["allele_mask"].repeat(2, 1),
                    torch.cat([ua_r, ub_r], dim=0), torch.cat([uaa_r, uba_r], dim=0), adj_act, adj_inh,
                )
                sr_a, sr_b = s_ref_2.chunk(2, dim=0)
                sa_refs.append(sr_a.detach())
                sb_refs.append(sr_b.detach())

                jst = self._jurkat_state_cache[s_idx]
                jua_r, juaa_r = m.compute_hill_occupancy(pa, pra, sga, c_ref_1, fpa, jst["allele_mask"], dtia_p, dtia_pr)
                jub_r, juba_r = m.compute_hill_occupancy(pb, prb, sgb, c_ref_1, fpb, jst["allele_mask"], dtib_p, dtib_pr)
                js_ref_2 = m.propagate_equilibrium(
                    jst["S_init"].repeat(2, 1, 1), jst["g_lof"].repeat(2, 1), jst["lof_drive"].repeat(2, 1),
                    jst["b_gof"].repeat(2, 1), jst["allele_mask"].repeat(2, 1),
                    torch.cat([jua_r, jub_r], dim=0), torch.cat([juaa_r, juba_r], dim=0), adj_act, adj_inh,
                )
                jsr_a, jsr_b = js_ref_2.chunk(2, dim=0)
                j_sa_refs.append(jsr_a.detach())
                j_sb_refs.append(jsr_b.detach())

        # Smooth log-space sigmoid reparameterization guaranteeing exact box constraints [min_conc, max_conc]
        lo_la, hi_la = math.log(min_a), math.log(max(max_a, min_a * 1.05))
        lo_lb, hi_lb = math.log(min_b), math.log(max(max_b, min_b * 1.05))

        def _logit_clip(frac: float) -> float:
            f = min(max(frac, 0.05), 0.95)
            return math.log(f / (1.0 - f))

        # Freeze model weights so autograd computes gradients ONLY w.r.t. (z_a, z_b)!
        orig_req = [[p.requires_grad for p in m.parameters()] for m in self.models]
        for m in self.models:
            for p in m.parameters():
                p.requires_grad_(False)

        z_a = torch.tensor(_logit_clip(init_frac_a), dtype=torch.float32, device=self.device, requires_grad=True)
        z_b = torch.tensor(_logit_clip(init_frac_b), dtype=torch.float32, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([z_a, z_b], lr=lr)

        trajectory: List[Dict[str, Any]] = []
        best_obj = -1e9
        best_pt: Optional[Dict[str, Any]] = None

        try:
            for step_i in range(n_steps):
                opt.zero_grad()
                log_ca = lo_la + (hi_la - lo_la) * torch.sigmoid(z_a)
                log_cb = lo_lb + (hi_lb - lo_lb) * torch.sigmoid(z_b)
                ca_s = torch.exp(log_ca)
                cb_s = torch.exp(log_cb)
                ca_vec = ca_s.expand(B)
                cb_vec = cb_s.expand(B)
                ca_1 = ca_s.unsqueeze(0)
                cb_1 = cb_s.unsqueeze(0)

                seed_daucs = []
                seed_vabs = []
                seed_jdaucs = []
                seed_jvabs = []
                for s_idx, m in enumerate(self.models):
                    adj_act, adj_inh = self._adj_cache[s_idx]
                    out = self._forward_from_cached_state(
                        m, sub_states[s_idx], adj_act, adj_inh,
                        pa_b, pra_b, sga_b, ca_vec, fpa_b, dtia_p_b, dtia_pr_b,
                        pb_b, prb_b, sgb_b, cb_vec, fpb_b, dtib_p_b, dtib_pr_b,
                        sa_ref_override=sa_refs[s_idx], sb_ref_override=sb_refs[s_idx],
                    )
                    seed_daucs.append(out["delta_auc"])
                    seed_vabs.append(out["obs_auc"])

                    j_out = self._forward_from_cached_state(
                        m, self._jurkat_state_cache[s_idx], adj_act, adj_inh,
                        pa, pra, sga, ca_1, fpa, dtia_p, dtia_pr,
                        pb, prb, sgb, cb_1, fpb, dtib_p, dtib_pr,
                        sa_ref_override=j_sa_refs[s_idx], sb_ref_override=j_sb_refs[s_idx],
                    )
                    seed_jdaucs.append(j_out["delta_auc"].squeeze(0))
                    seed_jvabs.append(j_out["obs_auc"].squeeze(0))

                d_stack = torch.stack(seed_daucs, dim=0)     # [S, B]
                v_stack = torch.stack(seed_vabs, dim=0)      # [S, B]
                d_mean = d_stack.mean(dim=0)
                d_std = torch.sqrt(d_stack.var(dim=0, unbiased=False) + 1e-8) if self.n_seeds > 1 else torch.zeros_like(d_mean)
                v_mean = v_stack.mean(dim=0)

                jd_mean = torch.stack(seed_jdaucs, dim=0).mean()
                jv_mean = torch.stack(seed_jvabs, dim=0).mean()
                j_tox = F.relu(jd_mean) + 0.15 * F.relu(0.55 - jv_mean)

                # Differentiable conservative Sim-to-Real reward objective
                dose_frac_pen = lambda_dose_parsimony * (ca_s / max(max_a, 1e-4) + cb_s / max(max_b, 1e-4))
                obj = (
                    d_mean.mean()
                    + 0.06 * (1.0 - v_mean).mean()
                    - lambda_epi * d_std.mean()
                    - lambda_tox * F.relu(j_tox - tau_tox)
                    - dose_frac_pen
                )
                loss = -obj
                loss.backward()

                g_norm = float(torch.sqrt(z_a.grad.detach() ** 2 + z_b.grad.detach() ** 2 + 1e-12).item())
                pt = {
                    "iteration": step_i,
                    "conc_a_uM": round(float(ca_s.item()), 5),
                    "conc_b_uM": round(float(cb_s.item()), 5),
                    "frac_cmax_a": round(float(ca_s.item() / max(cma, 1e-6)), 4),
                    "frac_cmax_b": round(float(cb_s.item() / max(cmb, 1e-6)), 4),
                    "reward": round(float(obj.item()), 5),
                    "cohort_delta_auc": round(float(d_mean.mean().item()), 5),
                    "cohort_combo_viab": round(float(v_mean.mean().item()), 4),
                    "epistemic_std": round(float(d_std.mean().item()), 5),
                    "jurkat_tox": round(float(j_tox.item()), 5),
                    "grad_norm": round(g_norm, 5),
                }
                trajectory.append(pt)
                if float(obj.item()) > best_obj:
                    best_obj = float(obj.item())
                    best_pt = dict(pt)

                opt.step()
        finally:
            for m, flags in zip(self.models, orig_req):
                for p, fl in zip(m.parameters(), flags):
                    p.requires_grad_(fl)

        if self.device.type == "mps":
            torch.mps.synchronize()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_evals = int(n_steps * (B + 1) * self.n_seeds)
        self._total_evals_counter += total_evals

        return {
            "cohort": self.cohort,
            "n_patients_optimized": B,
            "drug_a": lbl_a,
            "drug_b": lbl_b,
            "cmax_a_uM": round(cma, 5),
            "cmax_b_uM": round(cmb, 5),
            "bound_max_a_uM": round(max_a, 5),
            "bound_max_b_uM": round(max_b, 5),
            "lock_cmax": lock_cmax,
            "initial_point": trajectory[0],
            "optimal_point": best_pt,
            "reward_gain": round(float(best_pt["reward"] - trajectory[0]["reward"]), 5),
            "trajectory": trajectory,
            "total_patient_evals": total_evals,
            "elapsed_ms": elapsed_ms,
        }

    @torch.no_grad()
    def compute_cohort_dose_surface(
        self,
        drug_a: Optional[str] = None,
        drug_b: Optional[str] = None,
        custom_smiles_a: Optional[str] = None,
        custom_smiles_b: Optional[str] = None,
        known_targets_a: Optional[Dict[str, float]] = None,
        known_targets_b: Optional[Dict[str, float]] = None,
        n_grid: int = 6,
        lock_cmax: bool = True,
        max_cap_uM: float = 3.0,
    ) -> Dict[str, Any]:
        """Compute cohort-averaged 6x6 dose-response Bliss synergy & viability surface via `step_batch`."""
        _, _, _, _, _, _, cma, lbl_a = self._resolve_drug_tensors(drug_a, custom_smiles_a, known_targets_a)
        _, _, _, _, _, _, cmb, lbl_b = self._resolve_drug_tensors(drug_b, custom_smiles_b, known_targets_b)
        top_a = min(cma, max_cap_uM) if lock_cmax else max(cma * 1.4, 1.0)
        top_b = min(cmb, max_cap_uM) if lock_cmax else max(cmb * 1.4, 1.0)
        fracs = [0.0, 0.05, 0.15, 0.35, 0.70, 1.0] if n_grid == 6 else np.linspace(0.0, 1.0, n_grid).tolist()
        doses_a = [round(top_a * f, 5) for f in fracs]
        doses_b = [round(top_b * f, 5) for f in fracs]

        actions = [
            CausalGymAction(
                drug_a=drug_a, conc_a_uM=ca,
                drug_b=drug_b, conc_b_uM=cb,
                custom_smiles_a=custom_smiles_a, custom_smiles_b=custom_smiles_b,
                known_targets_a=known_targets_a, known_targets_b=known_targets_b,
            )
            for ca in doses_a
            for cb in doses_b
        ]
        out = self.step_batch(actions, compute_jurkat=True, return_per_patient=False)
        res = out["results"]
        bliss_grid = np.zeros((n_grid, n_grid), dtype=np.float64)
        viab_grid = np.zeros((n_grid, n_grid), dtype=np.float64)
        epi_grid = np.zeros((n_grid, n_grid), dtype=np.float64)
        jtox_grid = np.zeros((n_grid, n_grid), dtype=np.float64)
        for idx, r in enumerate(res):
            i, j = divmod(idx, n_grid)
            bliss_grid[i, j] = r["mean_delta_auc"]
            viab_grid[i, j] = r["mean_combo_viab"]
            epi_grid[i, j] = r["mean_epistemic_std"]
            jtox_grid[i, j] = r["jurkat_tox_score"]
        bi, bj = np.unravel_index(int(np.argmax(bliss_grid)), bliss_grid.shape)
        return {
            "cohort": self.cohort,
            "n_patients": self.n_patients,
            "drug_a": lbl_a,
            "drug_b": lbl_b,
            "cmax_a_uM": round(cma, 5),
            "cmax_b_uM": round(cmb, 5),
            "doses_a_uM": doses_a,
            "doses_b_uM": doses_b,
            "bliss_excess_grid": np.round(bliss_grid, 5).tolist(),
            "viability_grid": np.round(viab_grid, 4).tolist(),
            "epistemic_std_grid": np.round(epi_grid, 5).tolist(),
            "jurkat_tox_grid": np.round(jtox_grid, 5).tolist(),
            "peak_bliss": round(float(bliss_grid[bi, bj]), 5),
            "peak_dose_a_uM": doses_a[int(bi)],
            "peak_dose_b_uM": doses_b[int(bj)],
            "boundary_zero_max_abs": round(float(max(np.abs(bliss_grid[0, :]).max(), np.abs(bliss_grid[:, 0]).max())), 7),
            "elapsed_ms": out["elapsed_ms"],
            "evals_per_sec": out["evals_per_sec"],
            "total_patient_evals": out["total_patient_evals"],
        }

    @torch.no_grad()
    def probe_single_node_targets(
        self,
        anchor_drug: Optional[str],
        conc_a_uM: float,
        target_genes: Sequence[str],
        custom_smiles_a: Optional[str] = None,
        known_targets_a: Optional[Dict[str, float]] = None,
        probe_pic50: float = 8.5,
        probe_conc_uM: float = 1.0,
        chunk_size: int = 1024,
    ) -> Dict[str, Any]:
        """Fast batched monospecific single-node ablation probes (for both druggable & undrugged targets).

        Simulates an idealized monospecific inhibitor/PROTAC hitting ONLY `gene` paired with `anchor_drug`
        across all N staged patients, returning exact `delta_auc_sl`, `epistemic_std`, and `combo_viab_sl`.
        """
        t0 = time.perf_counter()
        pa, pra, sga, fpa, dtia_p, dtia_pr, _, lbl_a = self._resolve_drug_tensors(anchor_drug, custom_smiles_a, known_targets_a)
        n_nodes = self.bundle.graph.num_nodes
        fp_dim = self.bundle.drug_fp.shape[1]
        n2i = self.bundle.graph.node_to_idx

        valid_genes = [g for g in target_genes if g in n2i]
        M = len(valid_genes)
        N = self.n_patients
        S = self.n_seeds
        if M == 0 or N == 0:
            return {"results": [], "elapsed_ms": 0.0, "total_patient_evals": 0, "evals_per_sec": 0.0}

        pb_m = torch.zeros((M, n_nodes), dtype=torch.float32, device=self.device)
        prb_m = torch.zeros((M, n_nodes), dtype=torch.float32, device=self.device)
        sgb_m = -torch.ones((M, n_nodes), dtype=torch.float32, device=self.device)
        fpb_m = torch.zeros((M, fp_dim), dtype=torch.float32, device=self.device)
        dtib_z = torch.zeros((M, n_nodes), dtype=torch.float32, device=self.device)
        for i, g in enumerate(valid_genes):
            gi = n2i[g]
            pb_m[i, gi] = float(probe_pic50)
            prb_m[i, gi] = 1.0

        pa_m = pa.expand(M, -1)
        pra_m = pra.expand(M, -1)
        sga_m = sga.expand(M, -1)
        fpa_m = fpa.expand(M, -1)
        dtia_p_m = dtia_p.expand(M, -1)
        dtia_pr_m = dtia_pr.expand(M, -1)
        ca_m = torch.full((M,), float(conc_a_uM), dtype=torch.float32, device=self.device)
        cb_m = torch.full((M,), float(probe_conc_uM), dtype=torch.float32, device=self.device)

        total_pairs = M * N
        act_idx_all = torch.arange(M, device=self.device).repeat_interleave(N)
        pat_idx_all = torch.arange(N, device=self.device).repeat(M)

        dauc_smn = np.zeros((S, M, N), dtype=np.float32)
        vab_smn = np.zeros((S, M, N), dtype=np.float32)
        for s_idx, m in enumerate(self.models):
            adj_act, adj_inh = self._adj_cache[s_idx]
            base_st = self._baseline_state_cache[s_idx]
            out_d = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
            out_v = torch.empty(total_pairs, dtype=torch.float32, device=self.device)
            for i0 in range(0, total_pairs, chunk_size):
                i1 = min(i0 + chunk_size, total_pairs)
                ai = act_idx_all[i0:i1]
                pi = pat_idx_all[i0:i1]
                c_sub = {k: v[pi] for k, v in base_st.items()}
                out = self._forward_from_cached_state(
                    m, c_sub, adj_act, adj_inh,
                    pa_m[ai], pra_m[ai], sga_m[ai], ca_m[ai], fpa_m[ai], dtia_p_m[ai], dtia_pr_m[ai],
                    pb_m[ai], prb_m[ai], sgb_m[ai], cb_m[ai], fpb_m[ai], dtib_z[ai], dtib_z[ai],
                )
                out_d[i0:i1] = out["delta_auc"]
                out_v[i0:i1] = out["obs_auc"]
            dauc_smn[s_idx] = out_d.cpu().numpy().reshape(M, N)
            vab_smn[s_idx] = out_v.cpu().numpy().reshape(M, N)

        if self.device.type == "mps":
            torch.mps.synchronize()
        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        total_evals = int(M * N * S)
        self._total_evals_counter += total_evals

        d_mean = dauc_smn.mean(axis=0)  # [M, N]
        d_std = dauc_smn.std(axis=0)
        v_mean = vab_smn.mean(axis=0)

        rows = []
        for i, g in enumerate(valid_genes):
            rows.append({
                "gene": g,
                "mean_delta_auc_sl": round(float(d_mean[i].mean()), 5),
                "p90_delta_auc_sl": round(float(np.percentile(d_mean[i], 90)), 5),
                "epistemic_std_sl": round(float(d_std[i].mean()), 5),
                "mean_combo_viab_sl": round(float(v_mean[i].mean()), 4),
            })
        return {
            "anchor": lbl_a,
            "n_genes": M,
            "n_patients": N,
            "elapsed_ms": round(elapsed_s * 1000.0, 2),
            "total_patient_evals": total_evals,
            "evals_per_sec": round(total_evals / elapsed_s, 1),
            "results": rows,
        }

    @torch.no_grad()
    def extract_cohort_rebound_trace(
        self,
        anchor_drug: Optional[str],
        conc_a_uM: float,
        partner_drug: Optional[str] = None,
        conc_b_uM: float = 0.0,
        custom_smiles_a: Optional[str] = None,
        known_targets_a: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Compute cohort-averaged 472-node ODE adaptive rebound (`sA - s0`) & feedback blockade."""
        pa, pra, sga, fpa, dtia_p, dtia_pr, _, lbl_a = self._resolve_drug_tensors(anchor_drug, custom_smiles_a, known_targets_a)
        pb, prb, sgb, fpb, dtib_p, dtib_pr, _, lbl_b = self._resolve_drug_tensors(partner_drug, None)
        N = self.n_patients
        ca = torch.full((N,), float(conc_a_uM), dtype=torch.float32, device=self.device)
        cb = torch.full((N,), float(conc_b_uM if partner_drug else 0.0), dtype=torch.float32, device=self.device)

        m = self.models[0]
        adj_act, adj_inh = self._adj_cache[0]
        out = self._forward_from_cached_state(
            m, self._baseline_state_cache[0], adj_act, adj_inh,
            pa.expand(N, -1), pra.expand(N, -1), sga.expand(N, -1), ca, fpa.expand(N, -1),
            dtia_p.expand(N, -1), dtia_pr.expand(N, -1),
            pb.expand(N, -1), prb.expand(N, -1), sgb.expand(N, -1), cb, fpb.expand(N, -1),
            dtib_p.expand(N, -1), dtib_pr.expand(N, -1),
            return_traces=True,
        )
        dsA_mean = out["dsA"].mean(dim=0).cpu().numpy()
        fb_mean = out["feedback_blockade"].mean(dim=0).cpu().numpy()
        uA_mean = out["u_inh_a"].mean(dim=0).cpu().numpy()
        uB_mean = out["u_inh_b"].mean(dim=0).cpu().numpy()
        s0_mean = out["s0"].mean(dim=0).cpu().numpy()
        sA_mean = out["sA"].mean(dim=0).cpu().numpy()

        nodes = self.bundle.graph.nodes
        return {
            "anchor": lbl_a,
            "partner": lbl_b if partner_drug else None,
            "dsA_by_gene": {nodes[i]: float(dsA_mean[i]) for i in range(len(nodes))},
            "fb_by_gene": {nodes[i]: float(fb_mean[i]) for i in range(len(nodes))},
            "uA_by_gene": {nodes[i]: float(uA_mean[i]) for i in range(len(nodes))},
            "uB_by_gene": {nodes[i]: float(uB_mean[i]) for i in range(len(nodes))},
            "s0_by_gene": {nodes[i]: float(s0_mean[i]) for i in range(len(nodes))},
            "sA_by_gene": {nodes[i]: float(sA_mean[i]) for i in range(len(nodes))},
        }

