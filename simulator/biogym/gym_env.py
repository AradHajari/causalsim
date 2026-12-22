"""Standard Gymnasium Multi-Task Drug Discovery RL SDK (`BioGymEnv`).

All 4 environments are strict `gymnasium.Env` subclasses passing
`gymnasium.utils.env_checker.check_env(env, skip_render_check=True)`:
  1. `ComboRescueGymEnv`  — Partner selection + continuous sub-Cmax dosing on TCGA cohorts (CausalGym)
  2. `SchedulePKPDGymEnv` — Multi-day sequential dosing schedule & holiday optimization (1–4 drugs)
  3. `DeNovoChemGymEnv`   — SMILES mutation/lead-optimization MDP (ColdStart-DTI v2 + ADMET-Gym v1 MPO)
  4. `PanDiseaseEnv`      — Multi-step pan-disease target-coverage & orthogonal dual-drug regimen builder
                            (Open Targets genetics/presets + ChEMBL + DTI v2 + ADMET + CYP DDI + CNS BBB+)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from simulator.autonomous_agent import _drug_target_index_map, get_cached_gym
from simulator.biogym.admet_engine import get_admet_engine
from simulator.biogym.chem_generator import TARGET_SEED_LIBRARY, _mutate_molecule
from simulator.biogym.dti_v2 import get_dti_v2_engine
from simulator.biogym.pandisease_engine import DISEASE_PRESETS, run_pandisease_discovery
from simulator.biogym.pkpd_engine import run_temporal_pkpd_simulation
from simulator.causalgym import CausalGymAction, RewardConfig
from simulator.oracle_v8 import get_oracle_v8


class ComboRescueGymEnv(gym.Env):
    """Episodic RL environment for rescuing failing oncology therapies inside `CausalGym`."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cohort: str = "PAAD",
        anchor_drug: str = "Daraxonrasib",
        max_steps: int = 10,
        safety_ceiling: float = 0.055,
    ) -> None:
        super().__init__()
        self.cohort = cohort.upper()
        self.anchor_drug = anchor_drug
        self.max_steps = int(max_steps)
        self.rcfg = RewardConfig(tau_tox=float(safety_ceiling))
        self.oracle = get_oracle_v8()
        self.env = get_cached_gym(self.cohort, use_all_seeds=True)
        _, cdrugs = _drug_target_index_map(primary_only=True, min_pic50=6.5)
        self.partner_catalog = [d for d in cdrugs if d.lower() != anchor_drug.lower()]
        self.cmax_a, _ = self.oracle.get_clinical_cmax_uM(anchor_drug)
        self._step_i = 0
        self._best_reward = -1e9
        self._base_orr = 0.0
        self._base_mono: Optional[Dict[str, Any]] = None

        self.action_space = spaces.Dict({
            "partner_idx": spaces.Discrete(max(1, len(self.partner_catalog))),
            "frac_cmax_a": spaces.Box(low=0.05, high=1.5, shape=(1,), dtype=np.float32),
            "frac_cmax_b": spaces.Box(low=0.05, high=1.5, shape=(1,), dtype=np.float32),
        })
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -2.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 2.0, 2.0, 2.0, 2.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._step_i = 0
        self._best_reward = -1e9
        if self._base_mono is None:
            self._base_mono = self.env.step(
                CausalGymAction(drug_a=self.anchor_drug, conc_a_uM=self.cmax_a),
                compute_jurkat=False,
                return_per_patient=False,
            )
        mono = self._base_mono
        self._base_orr = float(mono["responder_rate"])
        obs = np.array(
            [
                np.clip(self._base_orr, 0.0, 1.0),
                np.clip(float(mono["mean_viab_a"]), 0.0, 2.0),
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )
        return obs, {
            "cohort": self.cohort,
            "anchor": self.anchor_drug,
            "n_partners": len(self.partner_catalog),
            "baseline_resp": self._base_orr,
        }

    def step(self, action: Dict[str, Any]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Action dict matching `self.action_space` (also allows optional `'partner_drug'` string)."""
        self._step_i += 1
        if "partner_drug" in action and action["partner_drug"]:
            partner = str(action["partner_drug"])
        else:
            idx = int(np.asarray(action.get("partner_idx", 0)).item()) % len(self.partner_catalog)
            partner = self.partner_catalog[idx]
        cmax_b, _ = self.oracle.get_clinical_cmax_uM(partner)
        fa_raw = float(np.asarray(action.get("frac_cmax_a", 0.75)).reshape(-1)[0])
        fb_raw = float(np.asarray(action.get("frac_cmax_b", 0.75)).reshape(-1)[0])
        fa = float(np.clip(fa_raw, 0.05, 1.5))
        fb = float(np.clip(fb_raw, 0.05, 1.5))
        res = self.env.step(
            CausalGymAction(
                drug_a=self.anchor_drug,
                conc_a_uM=self.cmax_a * fa,
                drug_b=partner,
                conc_b_uM=cmax_b * fb,
            ),
            baseline_orr=self._base_orr,
            compute_jurkat=True,
            return_per_patient=False,
            reward_cfg=self.rcfg,
        )
        rew = float(res["conservative_reward"])
        self._best_reward = max(self._best_reward, rew)
        obs = np.array(
            [
                np.clip(float(res["responder_rate"]), 0.0, 1.0),
                np.clip(float(res["mean_combo_viab"]), 0.0, 2.0),
                np.clip(float(res["mean_delta_auc"]), -2.0, 2.0),
                np.clip(float(res["mean_epistemic_std"]), 0.0, 2.0),
                np.clip(float(res["jurkat_tox_score"]), 0.0, 2.0),
                np.clip(float(self._step_i) / self.max_steps, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        trunc = bool(self._step_i >= self.max_steps)
        det_res = {
            k: v
            for k, v in res.items()
            if not (k.endswith("_ms") or k.endswith("_sec") or k == "evals_per_sec")
        }
        return obs, rew, False, trunc, {
            "partner_drug": partner,
            "within_cmax": bool(res["within_cmax"]),
            "safety_pass": bool(res["safety_pass"]),
            "best_reward": round(self._best_reward, 5),
            "responder_rate": round(float(res["responder_rate"]), 5),
            "mean_delta_auc": round(float(res["mean_delta_auc"]), 5),
            "jurkat_tox_score": round(float(res["jurkat_tox_score"]), 5),
            "result": det_res,
        }


class DeNovoChemGymEnv(gym.Env):
    """Single-molecule lead-optimization RL environment (`step(action_idx)` mutates current SMILES)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        target_gene: str = "EGFR",
        seed_smiles: Optional[str] = None,
        require_bbb: bool = False,
        max_steps: int = 8,
        n_branches: int = 6,
    ) -> None:
        super().__init__()
        self.target_gene = target_gene.upper()
        self.seed_smiles = seed_smiles or TARGET_SEED_LIBRARY.get(self.target_gene, TARGET_SEED_LIBRARY["EGFR"])[1]
        self.require_bbb = bool(require_bbb)
        self.max_steps = int(max_steps)
        self.n_branches = int(n_branches)
        self.dti = get_dti_v2_engine()
        if self.target_gene not in self.dti.gene_to_idx:
            raise ValueError(f"Target '{self.target_gene}' not in ColdStart-DTI v2 vocabulary.")
        self.admet = get_admet_engine()
        self._cur = self.seed_smiles
        self._step_i = 0

        self.action_space = spaces.Discrete(self.n_branches)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([2.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _eval(self, smi: str) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        pm, am, asd = self.dti.score_matrix_batch([smi])
        ti = self.dti.gene_to_idx[self.target_gene]
        paff, pb, ps = float(am[0, ti]), float(pm[0, ti]), float(asd[0, ti])
        ad = self.admet.predict(smi, include_svg=False, include_novelty=False)
        saf = float(ad["composite_scores"]["safety_score"])
        dev = float(ad["composite_scores"]["developability_score"])
        bbb = float(ad["organ_safety"]["cns_bbb_prob"])
        qed = float(ad["medchem"]["qed"])
        sa = float(ad["medchem"]["sa_score"])
        rew = float(
            0.40 * np.clip((paff - 0.8 * ps - 5.2) / 3.8, 0.0, 1.0) * pb
            + 0.35 * saf
            + 0.25 * dev
            + (0.20 * bbb if self.require_bbb else 0.0)
        )
        obs = np.array(
            [
                np.clip(paff / 10.0, 0.0, 2.0),
                np.clip(pb, 0.0, 1.0),
                np.clip(ps, 0.0, 5.0),
                np.clip(saf, 0.0, 1.0),
                np.clip(dev, 0.0, 1.0),
                np.clip(bbb, 0.0, 1.0),
                np.clip(qed, 0.0, 1.0),
                np.clip(sa / 10.0, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        return obs, rew, {
            "smiles": smi,
            "pAff": round(paff, 2),
            "bind_prob": round(pb, 3),
            "safety": round(saf, 3),
            "qed": round(qed, 3),
            "sa": round(sa, 2),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._cur = self.seed_smiles
        self._step_i = 0
        obs, rew, info = self._eval(self._cur)
        info["reward"] = round(rew, 4)
        return obs, info

    def step(self, action: Any = 0) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Action is an integer `0..n_branches-1` (or explicit SMILES string for direct agent steering)."""
        self._step_i += 1
        op = "custom_smiles"
        if isinstance(action, str) and len(action) > 3:
            nxt = action.strip()
        else:
            kids = _mutate_molecule(self._cur, self.np_random, n_children=self.n_branches)
            if kids:
                nxt, op = kids[int(np.asarray(action).item()) % len(kids)]
            else:
                nxt, op = self._cur, "noop"
        self._cur = nxt
        obs, rew, info = self._eval(self._cur)
        info["mutation_op"] = op
        return obs, float(rew), False, bool(self._step_i >= self.max_steps), info


class SchedulePKPDGymEnv(gym.Env):
    """Multi-day dosing schedule RL environment optimizing tumor control vs organ toxicity."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cohort: str = "PAAD",
        drugs: Optional[List[str]] = None,
        horizon_days: int = 28,
        n_virtual_pop: int = 16,
        max_steps: int = 1,
    ) -> None:
        super().__init__()
        self.cohort = cohort.upper()
        self.drugs = list(drugs) if drugs else ["Daraxonrasib", "Everolimus"]
        self.horizon_days = int(horizon_days)
        self.n_virtual_pop = int(n_virtual_pop)
        self.max_steps = int(max_steps)
        self._step_i = 0
        self._seed = 42

        # Per drug: [dose_frac (0.2..1.2), on_days_frac (0.2..1.0), holiday_shift (0.0..1.0)]
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(len(self.drugs) * 3,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, -5.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([50.0, 2.0, 10.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _decode_action(self, action: Any) -> List[Dict[str, Any]]:
        if isinstance(action, list) and action and isinstance(action[0], dict):
            return action
        arr = np.clip(np.asarray(action, dtype=np.float32).reshape(len(self.drugs), 3), 0.0, 1.0)
        specs: List[Dict[str, Any]] = []
        for i, dname in enumerate(self.drugs):
            dose_frac = float(0.2 + 1.0 * arr[i, 0])
            cycle_days = int(round(7 + 7 * arr[i, 2]))  # 7..14 day cycle
            on_days = max(1, min(cycle_days, int(round(cycle_days * (0.25 + 0.75 * arr[i, 1])))))
            off_days = max(0, cycle_days - on_days)
            specs.append({
                "drug_name": dname,
                "dose_frac_cmax": round(dose_frac, 3),
                "days_on": on_days,
                "days_off": off_days,
                "start_day": 0 if i == 0 else int(round(arr[i, 2] * 7)),
            })
        return specs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._step_i = 0
        self._seed = int(self.np_random.integers(0, 2**31 - 1))
        obs = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return obs, {"cohort": self.cohort, "drugs": self.drugs, "horizon_days": self.horizon_days}

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_i += 1
        specs = self._decode_action(action)
        out = run_temporal_pkpd_simulation(
            cancer_type=self.cohort,
            drugs=specs,
            horizon_days=self.horizon_days,
            n_virtual_pop=self.n_virtual_pop,
            optimize_schedules=False,
            seed=self._seed,
        )
        sm = out["summary_metrics"]
        pk_tox = float(max(sm["peak_heme_tox"], sm["peak_liver_tox"], sm["peak_cardiac_tox"]))
        final_rel = float(sm["final_tumor_rel"])
        tgi = float(sm["tgi_pct"]) / 100.0
        pfs = float(sm["pop_pfs_end_pct"]) / 100.0
        rew = float((1.5 - final_rel) - 1.3 * pk_tox - 0.3 * (float(sm["final_resistant_pct"]) / 100.0))
        obs = np.array(
            [
                np.clip(final_rel, 0.0, 50.0),
                np.clip(tgi, -5.0, 2.0),
                np.clip(pk_tox, 0.0, 10.0),
                np.clip(pfs, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        terminated = bool(self._step_i >= self.max_steps)
        return obs, rew, terminated, False, {
            "schedule_specs": specs,
            "summary": sm,
            "ddi_warnings": int(out["ddi_audit"]["n_warnings"]),
        }


class PanDiseaseEnv(gym.Env):
    """Multi-step pan-disease drug repurposing & orthogonal regimen-selection RL environment.

    Given any human disease preset/query (e.g. `IPF`, `MASH`, `ALZHEIMERS`, `RHEUMATOID_ARTHRITIS`),
    builds a real pre-scored candidate pool using ChEMBL 37 bioassays, ColdStart-DTI v2, and
    ADMET-Gym v1 (23 endpoints + CNS BBB+ gating). At each step the agent selects a drug to add
    to the therapeutic regimen (up to `max_regimen_size`), receiving reward for marginal disease
    MPO & orthogonal target-family coverage minus real CYP3A4/2D6/2C9 DDI and duplicate penalties.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        disease_query: str = "IPF",
        pool_size: int = 24,
        max_regimen_size: int = 2,
        requires_bbb_override: Optional[bool] = None,
        run_live_novelty_audit: bool = False,
    ) -> None:
        super().__init__()
        self.disease_query = disease_query
        self.max_regimen_size = int(max(1, min(max_regimen_size, 4)))
        self.admet = get_admet_engine()
        disc = run_pandisease_discovery(
            disease_query=disease_query,
            requires_bbb_override=requires_bbb_override,
            top_k_leads=int(pool_size),
            run_live_novelty_audit=run_live_novelty_audit,
        )
        self.disease_info = disc["disease"]
        self.requires_bbb = bool(self.disease_info["requires_bbb"])
        self.candidates: List[Dict[str, Any]] = disc["top_drug_leads"]
        if not self.candidates:
            raise RuntimeError(f"No candidate drugs found for disease '{disease_query}'.")
        self.n_disease_targets = max(1, int(disc["n_targets_profiled"]))
        self._ddi_cache: Dict[Tuple[int, ...], Tuple[int, int]] = {}
        self._selected: List[int] = []
        self._prev_score: float = 0.0

        self.action_space = spaces.Discrete(len(self.candidates))
        # [regimen_frac, target_cov, family_cov, mean_mpo, mean_safety, mean_bbb,
        #  mean_herg, mean_dili, ddi_high_norm, ddi_mod_norm]
        self.observation_space = spaces.Box(
            low=np.zeros(10, dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _ddi_counts(self, idxs: List[int]) -> Tuple[int, int]:
        if len(idxs) < 2:
            return 0, 0
        key = tuple(sorted(set(idxs)))
        if len(key) < 2:
            return 0, 0
        if key not in self._ddi_cache:
            pairs = [(self.candidates[i]["name"], self.candidates[i]["smiles"]) for i in key]
            ddi = self.admet.check_multi_drug_ddi(pairs)
            n_hi = sum(1 for w in ddi["ddi_warnings"] if w.get("severity") == "HIGH")
            n_mod = sum(1 for w in ddi["ddi_warnings"] if w.get("severity") == "MODERATE")
            self._ddi_cache[key] = (int(n_hi), int(n_mod))
        return self._ddi_cache[key]

    def _regimen_state(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        if not self._selected:
            return np.zeros(10, dtype=np.float32), 0.0, {"regimen": [], "targets": [], "families": []}
        picks = [self.candidates[i] for i in self._selected]
        targets = sorted({p["primary_target"] for p in picks})
        families = sorted({p["target_family"] for p in picks})
        mean_mpo = float(np.mean([p["disease_mpo_score"] for p in picks]))
        mean_saf = float(np.mean([p["safety_score"] for p in picks]))
        mean_bbb = float(np.mean([p["bbb_prob"] for p in picks]))
        mean_herg = float(np.mean([p["herg_prob"] for p in picks]))
        mean_dili = float(np.mean([p["dili_prob"] for p in picks]))
        n_hi, n_mod = self._ddi_counts(self._selected)

        target_cov = float(len(targets)) / float(self.max_regimen_size)
        family_cov = float(len(families)) / float(self.max_regimen_size)
        dup_pen = 0.35 * float(len(self._selected) - len(set(self._selected)))
        same_tgt_pen = 0.15 * float(len(set(self._selected)) - len(targets))
        bbb_term = 0.15 * mean_bbb if self.requires_bbb else 0.0
        total_score = float(
            mean_mpo
            + 0.12 * family_cov
            + 0.08 * target_cov
            + bbb_term
            - 0.14 * n_hi
            - 0.05 * n_mod
            - dup_pen
            - same_tgt_pen
        )
        obs = np.array(
            [
                np.clip(len(self._selected) / float(self.max_regimen_size), 0.0, 1.0),
                np.clip(target_cov, 0.0, 1.0),
                np.clip(family_cov, 0.0, 1.0),
                np.clip(mean_mpo, 0.0, 2.0),
                np.clip(mean_saf, 0.0, 1.0),
                np.clip(mean_bbb, 0.0, 1.0),
                np.clip(mean_herg, 0.0, 1.0),
                np.clip(mean_dili, 0.0, 1.0),
                np.clip(float(n_hi), 0.0, 5.0),
                np.clip(float(n_mod), 0.0, 5.0),
            ],
            dtype=np.float32,
        )
        info = {
            "disease": self.disease_info["name"],
            "requires_bbb": self.requires_bbb,
            "regimen": [p["name"] for p in picks],
            "targets": targets,
            "families": families,
            "ddi_high": n_hi,
            "ddi_moderate": n_mod,
            "regimen_score": round(total_score, 4),
        }
        return obs, total_score, info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._selected = []
        self._prev_score = 0.0
        obs, _, info = self._regimen_state()
        info["pool_size"] = len(self.candidates)
        info["available_presets"] = sorted(DISEASE_PRESETS.keys())
        return obs, info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        idx = int(np.asarray(action).item()) % len(self.candidates)
        self._selected.append(idx)
        obs, total_score, info = self._regimen_state()
        reward = float(total_score - self._prev_score)
        self._prev_score = total_score
        terminated = bool(len(self._selected) >= self.max_regimen_size)
        return obs, reward, terminated, False, info


ENV_REGISTRY: Dict[str, type[gym.Env]] = {
    "BioGym/ComboRescue-v0": ComboRescueGymEnv,
    "BioGym/DeNovoChem-v0": DeNovoChemGymEnv,
    "BioGym/SchedulePKPD-v0": SchedulePKPDGymEnv,
    "BioGym/PanDisease-v0": PanDiseaseEnv,
}

for _env_id, _cls in ENV_REGISTRY.items():
    if _env_id not in gym.envs.registry:
        gym.register(id=_env_id, entry_point=f"simulator.biogym.gym_env:{_cls.__name__}")
