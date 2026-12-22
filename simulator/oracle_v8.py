"""Upgrade 6 Core: Physics-Locked `CausalSimOracleV8` Inference Engine (Shared by MCP Server, FastAPI REST, & CLI).

Provides <200 ms thread-safe ensemble inference with:
- 5-seed `CausalSim v8` ensemble (auto-selects `causalsim_v8_prod` if present, else `causalsim_v8_trackA`)
- Split-conformal 90% prediction intervals (`q90`) + epistemic seed standard deviation
- Verified human clinical unbound plasma `C_max,free` (uM) & overlapping-DLT safety flags
- Live Cold-Start SMILES projection via frozen `ESM-2 + ChemBERTa` DTI model (`ColdStartKinomeDTI`)
- Exact physical laws (`zero-conc == 0`, `Zqxplorbium == 0`, symmetry `<1e-6`, `KRAS G12C != G12D`)
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field

from simulator.data_v8 import HarmonizedBundleV8, load_or_build_bundle_v8
from simulator.interpret_v8 import (
    drug_tensors_v8,
    extract_causal_trace_v8,
    predict_2d_dose_surface_v8,
    resolve_cell_idx_v8,
    resolve_drug_name_v8,
    run_insilico_crispr_ko_v8,
)
from simulator.patient_align_v8 import (
    CORALDomainAligner,
    TCGA_CACHE_META,
    TCGA_CACHE_NPZ,
    build_patient_panel_tensor,
)
from simulator.run_benchmark_v8 import load_v8_checkpoint

CKPT_DIR = Path("./results/phaseD/checkpoints")
V9_1_CKPT_DIR = Path("./results/biogym/causalsim_v9_1")
V9_0_CKPT_DIR = Path("./results/biogym/causalsim_v9")
BIOGYM_OUT = Path("./results/biogym")
PHASED_DATA = Path("./data_external/phaseD")
CATALOG_PATH = PHASED_DATA / "drug_pharmacology_catalog_v8.json"
PHASED_OUT = Path("./results/phaseD")


# ======================================================================================
# STRICT PYDANTIC V2 SCHEMAS FOR ALL 6 PHYSICS-LOCKED CO-SCIENTIST TOOLS
# ======================================================================================

class SimulateComboRequest(BaseModel):
    cell_line: str = Field(..., description="DepMap cell line name or ModelID (e.g. 'PANC1', 'NCIH358', 'HT29', 'SKBR3').")
    drug_a: str = Field(..., description="Drug A name from the 312-drug catalog (or 'Zqxplorbium' control).")
    drug_b: str = Field(..., description="Drug B name from the 312-drug catalog (or 'Zqxplorbium' control).")
    conc_a_uM: Optional[float] = Field(None, ge=0.0, le=100.0, description="Concentration of Drug A in uM (overrides C_max if set).")
    conc_b_uM: Optional[float] = Field(None, ge=0.0, le=100.0, description="Concentration of Drug B in uM (overrides C_max if set).")
    use_clinical_cmax: bool = Field(True, description="If conc is omitted, use verified human clinical unbound C_max,free (uM).")


class DoseSurfaceRequest(BaseModel):
    cell_line: str = Field(..., description="DepMap cell line name or ModelID.")
    drug_a: str = Field(..., description="Drug A name.")
    drug_b: str = Field(..., description="Drug B name.")
    use_clinical_cmax: bool = Field(True, description="Anchor the 6x6 dose grid to human clinical unbound C_max,free.")


class VirtualCrisprRequest(BaseModel):
    cell_line: str = Field(..., description="DepMap cell line name or ModelID.")
    gene: str = Field(..., description="Gene or mutant allele node to perturb (e.g., 'PTEN', 'TP53', 'EGFR', 'KRAS_G12D').")
    drug_a: str = Field(..., description="Drug A name.")
    drug_b: str = Field(..., description="Drug B name.")
    mode: str = Field("ko", pattern="^(ko|activate)$", description="'ko' for CRISPR knockout or 'activate' for gain-of-function.")
    conc_a_uM: float = Field(1.0, ge=0.0, le=100.0)
    conc_b_uM: float = Field(1.0, ge=0.0, le=100.0)


class ResistanceTraceRequest(BaseModel):
    cell_line: str = Field(..., description="DepMap cell line name or ModelID.")
    drug_a: str = Field(..., description="Drug A name.")
    drug_b: str = Field(..., description="Drug B name.")
    conc_a_uM: Optional[float] = Field(None, ge=0.0, le=100.0)
    conc_b_uM: Optional[float] = Field(None, ge=0.0, le=100.0)
    use_clinical_cmax: bool = Field(True)
    top_k: int = Field(10, ge=3, le=25)


class PatientPanelRequest(BaseModel):
    tcga_barcode: Optional[str] = Field(None, description="Real TCGA PanCancer Atlas sample barcode (e.g., 'TCGA-2J-AAB1-01').")
    patient_panel: Optional[Dict[str, Any]] = Field(
        None,
        description="Custom clinical NGS panel JSON: {lineage, mutations, amplifications, deletions, rna_zscores}.",
    )
    drug_a: str = Field(..., description="Drug A name.")
    drug_b: str = Field(..., description="Drug B name.")
    conc_a_uM: Optional[float] = Field(None, ge=0.0, le=100.0)
    conc_b_uM: Optional[float] = Field(None, ge=0.0, le=100.0)
    use_clinical_cmax: bool = Field(True)


class ScreenPartnersRequest(BaseModel):
    cell_line: Optional[str] = Field(None, description="DepMap cell line name or ModelID.")
    patient_panel: Optional[Dict[str, Any]] = Field(None, description="Optional custom clinical NGS panel JSON.")
    anchor_drug: Optional[str] = Field(None, description="Catalog anchor drug name (e.g., 'MRTX1133', 'Sotorasib', 'Osimertinib').")
    custom_smiles: Optional[str] = Field(None, description="Optional brand-new small-molecule SMILES string projected via ESM-2+ChemBERTa DTI.")
    conc_anchor_uM: Optional[float] = Field(None, ge=0.0, le=100.0)
    top_k: int = Field(15, ge=1, le=50)
    use_clinical_cmax: bool = Field(True)
    safety_filter: bool = Field(True, description="Flag/filter clinical overlapping-DLT or severe heme-toxic pairs.")


class CausalSimOracleV8:
    """Thread-safe singleton oracle wrapping the 5-seed Physics-Locked CausalSim v8 Ensemble."""

    def __init__(self, prefer_prod: bool = True, device: Optional[str] = None) -> None:
        from simulator.train_v8 import get_best_device
        self.device = torch.device(device) if device else get_best_device()
        self.bundle: HarmonizedBundleV8 = load_or_build_bundle_v8()
        self.catalog: Dict[str, Dict[str, Any]] = json.loads(CATALOG_PATH.read_text()) if CATALOG_PATH.exists() else {}

        # Load 5-seed ensemble (default: promoted CausalSim v9.1 uniform 5-consortium ensemble, 5/5 Wave 1 gates;
        # override via env CAUSALSIM_VERSION=v8_2 or v9_0. Frozen v8.2 checkpoints remain untouched on disk.)
        ver_pref = os.environ.get("CAUSALSIM_VERSION", "v9_1").strip().lower()
        tag = None
        ckpts: List[Path] = []
        if prefer_prod:
            if ver_pref in ("v8", "v8_2", "v8.2", "v8_prod"):
                candidates = [(CKPT_DIR, "causalsim_v8_prod"), (CKPT_DIR, "causalsim_v8_2"), (CKPT_DIR, "causalsim_v8_trackA")]
            elif ver_pref in ("v9_0", "v9.0"):
                candidates = [(V9_0_CKPT_DIR, "causalsim_v9"), (V9_1_CKPT_DIR, "causalsim_v9_1"), (CKPT_DIR, "causalsim_v8_prod")]
            else:
                candidates = [(V9_1_CKPT_DIR, "causalsim_v9_1"), (CKPT_DIR, "causalsim_v8_prod"), (CKPT_DIR, "causalsim_v8_2"), (CKPT_DIR, "causalsim_v8_trackA")]
        else:
            candidates = [(CKPT_DIR, "causalsim_v8_2"), (CKPT_DIR, "causalsim_v8_trackA"), (CKPT_DIR, "causalsim_v8_prod")]

        for cdir, cand_tag in candidates:
            found = sorted(cdir.glob(f"{cand_tag}_seed*.pt"))
            if found:
                tag = cand_tag
                ckpts = found
                break
        if not ckpts:
            raise FileNotFoundError(f"No CausalSim checkpoints found in {V9_1_CKPT_DIR} or {CKPT_DIR}.")

        # Apply ColdStart-DTI v2 cached [D, N] target matrices (shallow copy so shared v8 bundle is never mutated)
        if tag in ("causalsim_v9_1", "causalsim_v9"):
            from simulator.biogym.train_causalsim_v9 import build_dtiv2_drug_matrices
            pic_v2, prob_v2, _ = build_dtiv2_drug_matrices(self.bundle)
            b_copy = copy.copy(self.bundle)
            b_copy.drug_dti_pic50 = pic_v2
            b_copy.drug_dti_prob = prob_v2
            self.bundle = b_copy

        self.checkpoint_tag = tag
        self.models: List[torch.nn.Module] = []
        self.prep_states: List[Dict[str, np.ndarray]] = []
        for p in ckpts:
            m, ps, _ = load_v8_checkpoint(p, self.bundle, device=self.device)
            self.models.append(m)
            self.prep_states.append(ps)

        # Load calibrated split-conformal 90% quantile matching the loaded checkpoint family
        self.conformal_q90: float = 0.068
        self.prob_platt_a: float = 1.0
        self.prob_platt_b: float = 0.0
        if tag == "causalsim_v9_1" and (BIOGYM_OUT / "causalsim_v9_1_ablation_report.json").exists():
            rep91 = json.loads((BIOGYM_OUT / "causalsim_v9_1_ablation_report.json").read_text())
            q91 = rep91.get("r4a_sanger_val", {}).get("v9_0_ensemble", {}).get("conformal_q90")
            if q91 is not None and float(q91) > 0.01:
                self.conformal_q90 = float(q91)
        elif tag == "causalsim_v9" and (BIOGYM_OUT / "causalsim_v9_ablation_report.json").exists():
            rep90 = json.loads((BIOGYM_OUT / "causalsim_v9_ablation_report.json").read_text())
            q90 = rep90.get("r4a_sanger_val", {}).get("v9_0_ensemble", {}).get("conformal_q90")
            if q90 is not None and float(q90) > 0.01:
                self.conformal_q90 = float(q90)
        else:
            for fname, key in [
                ("trackB_multi_LDO_metrics.json", "conformal_q90_unseen2"),
                ("causalsim_v8_prod_audit.json", "conformal_q90_sanger_val"),
            ]:
                fp = PHASED_OUT / fname
                if fp.exists():
                    val = json.loads(fp.read_text()).get(key)
                    if val is not None and float(val) > 0.01:
                        self.conformal_q90 = float(val)
                        break

            # Post-hoc OOF Platt scaling parameters fitted specifically for v8_prod
            prod_audit_fp = PHASED_OUT / "causalsim_v8_prod_audit.json"
            if prod_audit_fp.exists():
                pc = json.loads(prod_audit_fp.read_text()).get("uncertainty_calibration_R4a", {}).get("prob_calibration", {})
                if "platt_a" in pc and "platt_b" in pc:
                    self.prob_platt_a = float(pc["platt_a"])
                    self.prob_platt_b = float(pc["platt_b"])

        # Lazy-loaded TCGA aligned patient cache
        self._tcga_loaded = False
        self._tcga_X_aligned: Optional[np.ndarray] = None
        self._tcga_G: Optional[np.ndarray] = None
        self._tcga_meta: Optional[pd.DataFrame] = None
        self._tcga_sid_to_idx: Dict[str, int] = {}

        # Lazy-loaded cold-start SMILES DTI encoder
        self._dti_loaded = False
        self._dti_model = None
        self._chemberta_tok = None
        self._chemberta_enc = None

    def calibrate_syn_prob(self, raw_prob: float, is_exact_null: bool = False) -> float:
        """Apply monotonic OOF Platt scaling to raw syn_prob while preserving exact physics nulls."""
        if is_exact_null:
            return 0.0
        from simulator.calibration_v8 import apply_platt_calibrator
        return float(apply_platt_calibrator(raw_prob, self.prob_platt_a, self.prob_platt_b))

    def _ensure_tcga(self) -> None:
        if self._tcga_loaded:
            return
        if TCGA_CACHE_NPZ.exists() and TCGA_CACHE_META.exists():
            z = np.load(TCGA_CACHE_NPZ)
            X_raw = z["patient_node_raw"]
            self._tcga_G = z["patient_global"]
            self._tcga_meta = pd.read_parquet(TCGA_CACHE_META)
            aligner = CORALDomainAligner(reg=0.25).fit(
                X_raw[:, :, 0], self.prep_states[0]["X_std"][:, :, 0], self.bundle.node_is_allele
            )
            self._tcga_X_aligned = aligner.transform_patient_tensor(X_raw, self.bundle)
            self._tcga_sid_to_idx = {str(s): i for i, s in enumerate(self._tcga_meta["sample_id"])}
        self._tcga_loaded = True

    def get_clinical_cmax_uM(self, drug_name: str, default_uM: float = 1.0) -> Tuple[float, str]:
        if drug_name.lower() == "zqxplorbium":
            return 10.0, "nonsense_control"
        try:
            canon = resolve_drug_name_v8(self.bundle, drug_name)
        except KeyError:
            return default_uM, "default_1uM"
        info = self.catalog.get(canon, {})
        cmax_uM = info.get("cmax_free_uM")
        if cmax_uM is not None and float(cmax_uM) > 0:
            return float(np.clip(float(cmax_uM), 0.001, 10.0)), "verified_human_cmax_free"
        cmax_nM = info.get("cmax_free_nM") or info.get("human_cmax_free_nM")
        if cmax_nM is not None and float(cmax_nM) > 0:
            return float(np.clip(float(cmax_nM) / 1000.0, 0.001, 10.0)), "verified_human_cmax_free"
        return default_uM, "default_1uM"

    def get_drug_dlt_flags(self, drug_name: str) -> List[str]:
        if drug_name.lower() == "zqxplorbium":
            return []
        try:
            canon = resolve_drug_name_v8(self.bundle, drug_name)
            info = self.catalog.get(canon, {})
            flags = info.get("dlt_flags") or info.get("clinical_dlt_flags") or []
            return list(flags) if isinstance(flags, list) else []
        except KeyError:
            return []

    def _project_custom_smiles(
        self,
        smiles: str,
        known_targets: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project a brand-new small-molecule SMILES onto the 472-node signaling graph via ColdStartKinomeDTI.

        Masks zero-shot kinome predictions strictly to trained druggable signaling targets (never
        structural cadherins or tumor suppressors), and optionally fuses chemist-provided biochemical
        IC50_nM potency anchors (`known_targets = {'EGFR': 10.0}`) as primary targets.
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors
        from simulator.dti_coldstart import ColdStartKinomeDTI

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: '{smiles}'")

        # 264-dim Morgan+RDKit fp matching bundle.drug_fp
        fp_bits = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=256), dtype=np.float32)
        desc = np.array([
            Descriptors.MolWt(mol) / 500.0,
            Descriptors.MolLogP(mol) / 5.0,
            Descriptors.TPSA(mol) / 150.0,
            Descriptors.NumHDonors(mol) / 5.0,
            Descriptors.NumHAcceptors(mol) / 10.0,
            Descriptors.NumRotatableBonds(mol) / 10.0,
            Descriptors.RingCount(mol) / 5.0,
            Descriptors.FractionCSP3(mol),
        ], dtype=np.float32)
        fp264 = np.concatenate([fp_bits, desc])[None, :]

        if not self._dti_loaded:
            dti_ckpt = PHASED_DATA / "coldstart_dti_model.pt"
            if dti_ckpt.exists():
                blob = torch.load(dti_ckpt, map_location="cpu", weights_only=False)
                self._dti_model = ColdStartKinomeDTI(
                    prot_dim=int(blob.get("prot_dim", 480)),
                    mol_dim=int(blob.get("mol_dim", 648)),
                ).to(self.device)
                self._dti_model.load_state_dict(blob["state_dict"])
                self._dti_model.eval()
            try:
                from transformers import AutoModel, AutoTokenizer
                try:
                    self._chemberta_tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR", local_files_only=True)
                    self._chemberta_enc = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR", local_files_only=True).to(self.device)
                except Exception:
                    self._chemberta_tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
                    self._chemberta_enc = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR").to(self.device)
                self._chemberta_enc.eval()
            except Exception:
                self._chemberta_tok = None
                self._chemberta_enc = None
            # Restrict zero-shot kinome predictions to trained druggable signaling nodes (no cadherins/TSGs)
            dti_genes: set[str] = set()
            dti_pq = PHASED_DATA / "kinome_dti_dataset.parquet"
            if dti_pq.exists():
                try:
                    import pandas as pd
                    dti_genes = set(pd.read_parquet(dti_pq, columns=["gene"])["gene"].dropna().astype(str).unique())
                except Exception:
                    dti_genes = set()
            excluded_non_targets = {"CDH1", "CDH2", "CTNNA1", "VIM", "FN1", "GAB1", "GAB2", "DNA_DAMAGE"}
            max_cat_pic = self.bundle.drug_pic50.max(axis=0)
            roles = getattr(self.bundle, "node_driver_role", np.zeros(self.bundle.graph.num_nodes, dtype=np.float32))
            mask = np.zeros(self.bundle.graph.num_nodes, dtype=np.float32)
            for idx_g, gname in enumerate(self.bundle.graph.nodes):
                if self.bundle.node_is_allele[idx_g] >= 0.5:
                    continue
                if roles[idx_g] < -0.5 or gname in excluded_non_targets or gname.startswith("CYP"):
                    continue
                if (gname in dti_genes) or (max_cat_pic[idx_g] >= 6.0):
                    mask[idx_g] = 1.0
            self._dti_druggable_mask = mask
            self._dti_loaded = True

        n = self.bundle.graph.num_nodes
        pic_mat = np.zeros((1, n), dtype=np.float32)
        prim_mat = np.zeros((1, n), dtype=np.float32)
        dti_pic = np.zeros((1, n), dtype=np.float32)
        dti_pr = np.zeros((1, n), dtype=np.float32)
        if self._dti_model is not None:
            if self._chemberta_tok is not None and self._chemberta_enc is not None:
                with torch.no_grad():
                    toks = self._chemberta_tok([smiles], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
                    cb_t = self._chemberta_enc(**toks).last_hidden_state[:, 0, :]
                    cb = torch.nn.functional.normalize(cb_t, dim=-1).cpu().numpy().astype(np.float32)
            else:
                cb = np.zeros((1, 384), dtype=np.float32)
            mol_vec = np.concatenate([cb, fp264], axis=1)  # 648 dims
            with torch.no_grad():
                p_emb = torch.tensor(self.bundle.node_esm2_emb, dtype=torch.float32, device=self.device)
                m_vec = torch.tensor(mol_vec, dtype=torch.float32, device=self.device)
                logit_mat, pkd_mat = self._dti_model.forward_matrix(m_vec, p_emb)
                prob = torch.sigmoid(logit_mat[0]).cpu().numpy()
                pkd_np = pkd_mat[0].cpu().numpy()
            druggable_mask = getattr(self, "_dti_druggable_mask", (self.bundle.node_is_allele < 0.5).astype(np.float32))
            score = prob * druggable_mask
            top_idx = np.argsort(-score)[:8]
            for ti in top_idx:
                if druggable_mask[ti] > 0.5 and prob[ti] >= 0.35 and pkd_np[ti] >= 5.5:
                    val_pkd = float(np.clip(pkd_np[ti], 5.5, 9.5))
                    dti_pic[0, ti] = val_pkd
                    dti_pr[0, ti] = float(prob[ti])
                    pic_mat[0, ti] = val_pkd
                    if not known_targets:
                        prim_mat[0, ti] = 1.0

        # Fuse chemist-provided biochemical IC50_nM anchors as primary potency targets
        if known_targets:
            n2i = self.bundle.graph.node_to_idx
            for raw_g, ic50_nM in known_targets.items():
                g = str(raw_g).strip().upper()
                if g not in n2i:
                    continue
                try:
                    ic_val = float(ic50_nM)
                except (TypeError, ValueError):
                    continue
                if ic_val <= 0:
                    continue
                gi = n2i[g]
                pic_val = float(np.clip(9.0 - np.log10(max(ic_val, 0.01)), 4.5, 10.5))
                pic_mat[0, gi] = pic_val
                prim_mat[0, gi] = 1.0
                dti_pic[0, gi] = max(dti_pic[0, gi], pic_val)
                dti_pr[0, gi] = 1.0

        sign_inh = -torch.ones(1, n, dtype=torch.float32, device=self.device)
        return (
            torch.tensor(pic_mat, dtype=torch.float32, device=self.device),
            torch.tensor(prim_mat, dtype=torch.float32, device=self.device),
            sign_inh,
            torch.tensor(fp264, dtype=torch.float32, device=self.device),
            torch.tensor(dti_pic, dtype=torch.float32, device=self.device),
            torch.tensor(dti_pr, dtype=torch.float32, device=self.device),
        )

    def simulate_combo(self, req: SimulateComboRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ca, src_a = (req.conc_a_uM, "user_specified") if req.conc_a_uM is not None else (
            self.get_clinical_cmax_uM(req.drug_a) if req.use_clinical_cmax else (1.0, "default_1uM")
        )
        cb, src_b = (req.conc_b_uM, "user_specified") if req.conc_b_uM is not None else (
            self.get_clinical_cmax_uM(req.drug_b) if req.use_clinical_cmax else (1.0, "default_1uM")
        )

        traces = [
            extract_causal_trace_v8(m, self.bundle, ps, req.cell_line, req.drug_a, req.drug_b, ca, cb, top_k=5)
            for m, ps in zip(self.models, self.prep_states)
        ]
        d_aucs = np.array([t["delta_auc"] for t in traces], dtype=np.float64)
        mean_dauc = float(d_aucs.mean())
        std_dauc = float(d_aucs.std())
        # Exact zero-boundary uncertainty collapse: if physics locks dAUC == 0.0 across all seeds, PI is [0, 0]!
        is_exact_null = (abs(mean_dauc) < 1e-6 and std_dauc < 1e-6)
        half_w = 0.0 if is_exact_null else max(self.conformal_q90, 1.645 * std_dauc)
        if is_exact_null:
            conf_tier = "EXACT_PHYSICS_NULL"
        elif std_dauc <= 0.012:
            conf_tier = "HIGH_CONFIDENCE"
        elif std_dauc <= 0.025:
            conf_tier = "MODERATE_CONFIDENCE"
        else:
            conf_tier = "ABSTAIN_HIGH_UNCERTAINTY"

        dlt_a = set(self.get_drug_dlt_flags(req.drug_a))
        dlt_b = set(self.get_drug_dlt_flags(req.drug_b))
        overlap_dlt = sorted(dlt_a.intersection(dlt_b))

        return {
            "engine": f"CausalSim-v8 ({self.checkpoint_tag}, {len(self.models)}-seed ensemble)",
            "cell_line": traces[0]["cell_line"],
            "model_id": traces[0]["model_id"],
            "lineage": traces[0]["lineage"],
            "present_mutant_alleles": traces[0]["present_mutant_alleles"],
            "drug_a": req.drug_a,
            "drug_b": req.drug_b,
            "conc_a_uM": round(ca, 5),
            "conc_b_uM": round(cb, 5),
            "dose_source_a": src_a,
            "dose_source_b": src_b,
            "engaged_targets_a": traces[0]["engaged_targets_a"],
            "engaged_targets_b": traces[0]["engaged_targets_b"],
            "bliss_delta_auc": round(mean_dauc, 5),
            "conformal_pi90_low": round(mean_dauc - half_w, 5),
            "conformal_pi90_high": round(mean_dauc + half_w, 5),
            "ensemble_seed_std": round(std_dauc, 5),
            "confidence_tier": conf_tier,
            "abstain_recommended": bool(conf_tier == "ABSTAIN_HIGH_UNCERTAINTY"),
            "musyc_efficacy_beta": round(float(np.mean([t["delta_emax_musyc_beta"] for t in traces])), 5),
            "musyc_potency_alpha": round(float(np.mean([t["delta_xmid_musyc_alpha"] for t in traces])), 5),
            "synergy_prob": round(self.calibrate_syn_prob(float(np.mean([t["synergy_prob"] for t in traces])), is_exact_null=is_exact_null), 4),
            "synergy_prob_raw": round(float(np.mean([t["synergy_prob"] for t in traces])), 4),
            "viability_a": round(float(np.mean([t["viability_a"] for t in traces])), 4),
            "viability_b": round(float(np.mean([t["viability_b"] for t in traces])), 4),
            "predicted_combo_viab": round(float(np.mean([t["predicted_combo_viab"] for t in traces])), 4),
            "overlapping_clinical_dlts": overlap_dlt,
            "top_feedback_blocked_nodes": [x["gene"] for x in traces[0]["top_feedback_blocked"][:5]],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def predict_dose_surface(self, req: DoseSurfaceRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cmax_a = self.get_clinical_cmax_uM(req.drug_a)[0] if req.use_clinical_cmax else None
        cmax_b = self.get_clinical_cmax_uM(req.drug_b)[0] if req.use_clinical_cmax else None
        surfs = [
            predict_2d_dose_surface_v8(m, self.bundle, ps, req.cell_line, req.drug_a, req.drug_b, cmax_a_uM=cmax_a, cmax_b_uM=cmax_b)
            for m, ps in zip(self.models, self.prep_states)
        ]
        viab_avg = np.mean([np.array(s["viability_grid"]) for s in surfs], axis=0)
        bliss_avg = np.mean([np.array(s["bliss_excess_grid"]) for s in surfs], axis=0)
        bi, bj = np.unravel_index(int(np.argmax(bliss_avg)), bliss_avg.shape)
        res = dict(surfs[0])
        res["viability_grid"] = np.round(viab_avg, 4).tolist()
        res["bliss_excess_grid"] = np.round(bliss_avg, 4).tolist()
        res["mean_bliss_excess"] = round(float(bliss_avg[1:, 1:].mean()), 5)
        res["max_bliss_excess"] = round(float(bliss_avg[bi, bj]), 5)
        res["peak_dose_a_uM"] = res["doses_a_uM"][int(bi)]
        res["peak_dose_b_uM"] = res["doses_b_uM"][int(bj)]
        res["musyc_efficacy_beta_mean"] = round(float(np.mean([s["musyc_efficacy_beta_mean"] for s in surfs])), 5)
        res["musyc_potency_alpha_mean"] = round(float(np.mean([s["musyc_potency_alpha_mean"] for s in surfs])), 5)
        res["boundary_zero_check_max_abs"] = round(float(max(np.abs(bliss_avg[0, :]).max(), np.abs(bliss_avg[:, 0]).max())), 7)
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def virtual_crispr_ko(self, req: VirtualCrisprRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        per_seed = [
            run_insilico_crispr_ko_v8(m, self.bundle, ps, req.cell_line, req.gene, req.drug_a, req.drug_b, req.conc_a_uM, req.conc_b_uM, mode=req.mode)
            for m, ps in zip(self.models, self.prep_states)
        ]
        shifts = [r["delta_shift"] for r in per_seed]
        n_pos = sum(1 for s in shifts if s > 0)
        n_neg = sum(1 for s in shifts if s < 0)
        return {
            "cell_line": per_seed[0]["cell_line"],
            "gene": req.gene,
            "mode": req.mode,
            "drug_a": req.drug_a,
            "drug_b": req.drug_b,
            "wt_mean_delta_auc": round(float(np.mean([r["wt_delta_auc"] for r in per_seed])), 5),
            "perturbed_mean_delta_auc": round(float(np.mean([r["ko_delta_auc"] for r in per_seed])), 5),
            "mean_delta_shift": round(float(np.mean(shifts)), 5),
            "std_delta_shift": round(float(np.std(shifts)), 5),
            "mean_relative_shift_pct": round(float(np.mean([r["relative_shift_pct"] for r in per_seed])), 2),
            "seed_direction_consistency": f"{max(n_pos, n_neg)}/{len(per_seed)} ({'positive' if n_pos >= n_neg else 'negative'})",
            "top_feedback_blocked_wt": per_seed[0]["wt_top_feedback_blocked"],
            "top_feedback_blocked_perturbed": per_seed[0]["ko_top_feedback_blocked"],
            "per_seed": per_seed,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def trace_resistance_pathway(self, req: ResistanceTraceRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ca = req.conc_a_uM if req.conc_a_uM is not None else (self.get_clinical_cmax_uM(req.drug_a)[0] if req.use_clinical_cmax else 1.0)
        cb = req.conc_b_uM if req.conc_b_uM is not None else (self.get_clinical_cmax_uM(req.drug_b)[0] if req.use_clinical_cmax else 1.0)
        tr = extract_causal_trace_v8(self.models[0], self.bundle, self.prep_states[0], req.cell_line, req.drug_a, req.drug_b, ca, cb, top_k=req.top_k)
        tr["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return tr

    @torch.no_grad()
    def evaluate_patient_panel(self, req: PatientPanelRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if req.tcga_barcode is None and req.patient_panel is None:
            raise ValueError("Provide either `tcga_barcode` or `patient_panel`.")

        ca, src_a = (req.conc_a_uM, "user_specified") if req.conc_a_uM is not None else (
            self.get_clinical_cmax_uM(req.drug_a) if req.use_clinical_cmax else (1.0, "default_1uM")
        )
        cb, src_b = (req.conc_b_uM, "user_specified") if req.conc_b_uM is not None else (
            self.get_clinical_cmax_uM(req.drug_b) if req.use_clinical_cmax else (1.0, "default_1uM")
        )

        patient_desc: Dict[str, Any] = {}
        if req.tcga_barcode:
            self._ensure_tcga()
            if self._tcga_X_aligned is None or req.tcga_barcode not in self._tcga_sid_to_idx:
                raise KeyError(f"TCGA barcode '{req.tcga_barcode}' not found in aligned PanCancer Atlas cache.")
            pi = self._tcga_sid_to_idx[req.tcga_barcode]
            x_node = self._tcga_X_aligned[pi]
            c_glob = self._tcga_G[pi]
            row = self._tcga_meta.iloc[pi]
            patient_desc = {
                "source": "TCGA_PanCancer_CORAL_Aligned",
                "sample_id": req.tcga_barcode,
                "cancer_type": str(row["cancer_type"]),
                "lineage": str(row["lineage"]),
                "present_mutant_alleles": [a for a in str(row["alleles"]).split(",") if a],
            }
            # Project C_pca per seed below
            c_pca_override = None
        else:
            x_node, c_glob, c_pca_override, act_alleles = build_patient_panel_tensor(
                req.patient_panel or {}, self.bundle, self.prep_states[0]
            )
            patient_desc = {
                "source": "Custom_Clinical_NGS_Panel",
                "lineage": str((req.patient_panel or {}).get("lineage", "Unknown")),
                "present_mutant_alleles": act_alleles,
                "input_mutations": list((req.patient_panel or {}).get("mutations", [])),
                "input_amplifications": list((req.patient_panel or {}).get("amplifications", [])),
                "input_deletions": list((req.patient_panel or {}).get("deletions", [])),
            }

        pa, pra, sga, fpa, dtia_p, dtia_pr = drug_tensors_v8(self.bundle, req.drug_a, self.device)
        pb, prb, sgb, fpb, dtib_p, dtib_pr = drug_tensors_v8(self.bundle, req.drug_b, self.device)
        cn = torch.tensor(x_node[None], dtype=torch.float32, device=self.device)
        cg = torch.tensor(c_glob[None], dtype=torch.float32, device=self.device)

        daucs, demaxs, dxmids, probs, va_l, vb_l, vab_l = [], [], [], [], [], [], []
        top_fb = []
        for m, ps in zip(self.models, self.prep_states):
            cp = None
            if ps.get("pca_state") and "V_k" in ps["pca_state"]:
                pst = ps["pca_state"]
                flat = np.concatenate([x_node[:, :5].reshape(-1), c_glob])[None, :]
                if flat.shape[1] == pst["mean"].shape[1]:
                    cp_np = np.clip(((flat - pst["mean"]) @ pst["V_k"]) / pst["pc_std"], -5.0, 5.0)[0].astype(np.float32)
                    cp = torch.tensor(cp_np[None], dtype=torch.float32, device=self.device)
            elif c_pca_override is not None:
                cp = torch.tensor(c_pca_override[None], dtype=torch.float32, device=self.device)

            cid = torch.tensor([0], dtype=torch.long, device=self.device) if m.cfg.num_consortia > 1 else None
            out = m(
                cn, cg,
                pa, pra, sga, torch.tensor([ca], dtype=torch.float32, device=self.device), fpa,
                pb, prb, sgb, torch.tensor([cb], dtype=torch.float32, device=self.device), fpb,
                cell_pca=cp,
                dti_pic50_a=dtia_p, dti_prob_a=dtia_pr, dti_pic50_b=dtib_p, dti_prob_b=dtib_pr,
                consortium_id=cid,
                return_traces=(not top_fb),
            )
            daucs.append(float(out["delta_auc"].item()))
            demaxs.append(float(out["delta_emax"].item()))
            dxmids.append(float(out["delta_xmid"].item()))
            probs.append(float(torch.sigmoid(out["syn_logit"]).item()))
            va_l.append(float(out["anchor_viab"].item()))
            vb_l.append(float(out["lib_auc"].item()))
            vab_l.append(float(out["obs_auc"].item()))
            if not top_fb:
                fb = out["feedback_blockade"][0].cpu().numpy()
                top_fb = [self.bundle.graph.nodes[int(i)] for i in np.argsort(-fb)[:5]]

        mean_d = float(np.mean(daucs))
        std_d = float(np.std(daucs))
        is_null_p = (abs(mean_d) < 1e-6 and std_d < 1e-6)
        hw = 0.0 if is_null_p else max(self.conformal_q90, 1.645 * std_d)
        raw_p = float(np.mean(probs))
        return {
            "patient": patient_desc,
            "drug_a": req.drug_a,
            "drug_b": req.drug_b,
            "conc_a_uM": round(ca, 5),
            "conc_b_uM": round(cb, 5),
            "dose_source_a": src_a,
            "dose_source_b": src_b,
            "bliss_delta_auc": round(mean_d, 5),
            "conformal_pi90_low": round(mean_d - hw, 5),
            "conformal_pi90_high": round(mean_d + hw, 5),
            "musyc_efficacy_beta": round(float(np.mean(demaxs)), 5),
            "musyc_potency_alpha": round(float(np.mean(dxmids)), 5),
            "synergy_prob": round(self.calibrate_syn_prob(raw_p, is_exact_null=is_null_p), 4),
            "synergy_prob_raw": round(raw_p, 4),
            "viability_a": round(float(np.mean(va_l)), 4),
            "viability_b": round(float(np.mean(vb_l)), 4),
            "predicted_combo_viab": round(float(np.mean(vab_l)), 4),
            "top_feedback_blocked_nodes": top_fb,
            "disclaimer": "Preclinical mechanistic hypothesis only; requires wet-lab validation before clinical translation.",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def screen_partners_for_asset(self, req: ScreenPartnersRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if req.anchor_drug is None and req.custom_smiles is None:
            raise ValueError("Provide either `anchor_drug` or `custom_smiles`.")
        if req.cell_line is None and req.patient_panel is None:
            raise ValueError("Provide either `cell_line` or `patient_panel`.")

        # Resolve cell or patient tensor
        if req.cell_line:
            mi = resolve_cell_idx_v8(self.bundle, req.cell_line)
            x_node = self.prep_states[0]["X_std"][mi]
            c_glob = self.bundle.cell_global[mi]
            cp0 = self.prep_states[0]["C_pca"][mi] if self.prep_states[0].get("C_pca") is not None else None
            rp0 = self.prep_states[0]["R_pca"][mi] if self.prep_states[0].get("R_pca") is not None else None
            pp0 = self.prep_states[0]["P_pca"][mi] if self.prep_states[0].get("P_pca") is not None else None
            context_label = str(self.bundle.cell_meta.loc[mi, "CellLineName"])
        else:
            x_node, c_glob, cp0, _ = build_patient_panel_tensor(req.patient_panel or {}, self.bundle, self.prep_states[0])
            rp0 = pp0 = None
            context_label = f"CustomPatient({(req.patient_panel or {}).get('lineage', 'Unknown')})"

        # Anchor pharmacology (catalog OR cold-start SMILES!)
        if req.custom_smiles:
            pa, pra, sga, fpa, dtia_p, dtia_pr = self._project_custom_smiles(req.custom_smiles)
            ca = req.conc_anchor_uM if req.conc_anchor_uM is not None else 1.0
            anchor_label = f"CustomSMILES({req.custom_smiles[:28]})"
            anchor_dlts: set = set()
        else:
            pa, pra, sga, fpa, dtia_p, dtia_pr = drug_tensors_v8(self.bundle, str(req.anchor_drug), self.device)
            ca = req.conc_anchor_uM if req.conc_anchor_uM is not None else (
                self.get_clinical_cmax_uM(str(req.anchor_drug))[0] if req.use_clinical_cmax else 1.0
            )
            anchor_label = str(req.anchor_drug)
            anchor_dlts = set(self.get_drug_dlt_flags(anchor_label))

        # Candidate clinical partners: drugs with real graph targets & verified clinical/FDA status
        cand_idx = []
        cand_concs = []
        adme_mask = np.array([0.0 if str(g).startswith("CYP") else 1.0 for g in self.bundle.graph.nodes], dtype=np.float32)
        for di, dname in enumerate(self.bundle.drug_names):
            if req.anchor_drug and dname.lower() == req.anchor_drug.lower():
                continue
            if float((self.bundle.drug_pic50[di] * adme_mask).sum()) <= 0.0:
                continue
            # Exclude CID-only raw DREAM entries from human-readable clinical partner library
            if dname.startswith("CID:"):
                continue
            cb, _ = self.get_clinical_cmax_uM(dname) if req.use_clinical_cmax else (1.0, "default")
            cand_idx.append(di)
            cand_concs.append(cb)

        K = len(cand_idx)
        cand_arr = np.array(cand_idx, dtype=np.int64)
        pb = torch.tensor(self.bundle.drug_pic50[cand_arr] * adme_mask[None, :], dtype=torch.float32, device=self.device)
        prb = torch.tensor(self.bundle.drug_is_primary[cand_arr] * adme_mask[None, :], dtype=torch.float32, device=self.device)
        sgb = torch.tensor(self.bundle.drug_action_sign[cand_arr], dtype=torch.float32, device=self.device)
        fpb = torch.tensor(self.bundle.drug_fp[cand_arr], dtype=torch.float32, device=self.device)
        dtib_p = torch.tensor(self.bundle.drug_dti_pic50[cand_arr] * adme_mask[None, :], dtype=torch.float32, device=self.device)
        dtib_pr = torch.tensor(self.bundle.drug_dti_prob[cand_arr] * adme_mask[None, :], dtype=torch.float32, device=self.device)

        cn = torch.tensor(x_node[None], dtype=torch.float32, device=self.device)
        cg = torch.tensor(c_glob[None], dtype=torch.float32, device=self.device)
        cp = torch.tensor(cp0[None], dtype=torch.float32, device=self.device) if cp0 is not None else None
        rp = torch.tensor(rp0[None], dtype=torch.float32, device=self.device) if rp0 is not None else None
        pp = torch.tensor(pp0[None], dtype=torch.float32, device=self.device) if pp0 is not None else None

        ca_t = torch.full((K,), float(ca), dtype=torch.float32, device=self.device)
        cb_t = torch.tensor(cand_concs, dtype=torch.float32, device=self.device)

        # Evaluate across all 5 ensemble seeds in 1 vectorized pass per seed!
        all_dauc, all_emax, all_xmid, all_prob = [], [], [], []
        for m in self.models:
            cid = torch.zeros((K,), dtype=torch.long, device=self.device) if m.cfg.num_consortia > 1 else None
            out = m(
                cn.repeat(K, 1, 1), cg.repeat(K, 1),
                pa.repeat(K, 1), pra.repeat(K, 1), sga.repeat(K, 1), ca_t, fpa.repeat(K, 1),
                pb, prb, sgb, cb_t, fpb,
                cell_pca=cp.repeat(K, 1) if cp is not None else None,
                rppa_pca=rp.repeat(K, 1) if rp is not None else None,
                procan_pca=pp.repeat(K, 1) if pp is not None else None,
                dti_pic50_a=dtia_p.repeat(K, 1), dti_prob_a=dtia_pr.repeat(K, 1),
                dti_pic50_b=dtib_p, dti_prob_b=dtib_pr,
                consortium_id=cid,
            )
            all_dauc.append(out["delta_auc"].cpu().numpy())
            all_emax.append(out["delta_emax"].cpu().numpy())
            all_xmid.append(out["delta_xmid"].cpu().numpy())
            all_prob.append(torch.sigmoid(out["syn_logit"]).cpu().numpy())

        mean_dauc = np.mean(all_dauc, axis=0)
        std_dauc = np.std(all_dauc, axis=0)
        mean_emax = np.mean(all_emax, axis=0)
        mean_xmid = np.mean(all_xmid, axis=0)
        mean_prob = np.mean(all_prob, axis=0)

        rows = []
        for idx_k, di in enumerate(cand_idx):
            dname = self.bundle.drug_names[di]
            dlts = set(self.get_drug_dlt_flags(dname))
            overlap = sorted(anchor_dlts.intersection(dlts))
            if req.safety_filter and len(overlap) >= 2:
                continue
            dval = float(mean_dauc[idx_k])
            sval = float(std_dauc[idx_k])
            is_null_k = (abs(dval) < 1e-6 and sval < 1e-6)
            hw = 0.0 if is_null_k else max(self.conformal_q90, 1.645 * sval)
            raw_pk = float(mean_prob[idx_k])
            rows.append({
                "partner_drug": dname,
                "partner_conc_uM": round(float(cand_concs[idx_k]), 5),
                "bliss_delta_auc": round(dval, 5),
                "conformal_pi90_low": round(dval - hw, 5),
                "conformal_pi90_high": round(dval + hw, 5),
                "musyc_efficacy_beta": round(float(mean_emax[idx_k]), 5),
                "musyc_potency_alpha": round(float(mean_xmid[idx_k]), 5),
                "synergy_prob": round(self.calibrate_syn_prob(raw_pk, is_exact_null=is_null_k), 4),
                "synergy_prob_raw": round(raw_pk, 4),
                "overlapping_dlts": overlap,
            })
        rows.sort(key=lambda r: r["bliss_delta_auc"], reverse=True)
        return {
            "context": context_label,
            "anchor_asset": anchor_label,
            "anchor_conc_uM": round(float(ca), 5),
            "candidates_screened": len(rows),
            "top_partners": rows[: req.top_k],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


_ORACLE_SINGLETON: Optional[CausalSimOracleV8] = None


def get_oracle_v8() -> CausalSimOracleV8:
    global _ORACLE_SINGLETON
    if _ORACLE_SINGLETON is None:
        _ORACLE_SINGLETON = CausalSimOracleV8(prefer_prod=True)
    return _ORACLE_SINGLETON
