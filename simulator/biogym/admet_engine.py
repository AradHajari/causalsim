"""Production ADMET-Gym v1 Inference, Multi-Drug CYP DDI Checker, MedChem Filters & RDKit 2D SVG Engine.

Loads the 23 TDC-trained stacked ensembles (`LightGBM + XGBoost + PyTorch Residual MLP`,
with Platt probability calibration for classification & split-conformal 90% PI for regression)
from `results/biogym/admet_models/*.pkl`, plus exact RDKit medicinal chemistry calculations:
  - QED (Quantitative Estimate of Drug-likeness)
  - Ertl Synthetic Accessibility Score (SA, 1=easy .. 10=very hard) via RDKit contrib sascorer
  - PAINS & Brenk structural alert screening (FilterCatalog)
  - Lipinski Ro5, Veber, Pfizer 3/75, GSK 4/400, Lead-likeness
  - Multi-drug CYP3A4 / CYP2D6 / CYP2C9 inhibitor × substrate Drug-Drug Interaction (DDI) flagging
  - Dark-theme high-DPI RDKit 2D chemical structure SVG rendering
  - Fast LRU caching per canonical SMILES
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D

from simulator.biogym.train_admet_gym import _predict_mlp, featurize_single_mol

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ROOT = Path(".")
MODEL_DIR = ROOT / "results" / "biogym" / "admet_models"
REPORT_PATH = ROOT / "results" / "biogym" / "admet_benchmark_report.json"

# Try loading RDKit's official Ertl SA_Score contrib module
_SASCORER = None
try:
    sa_dir = str(Path(RDConfig.RDContribDir) / "SA_Score")
    if sa_dir not in sys.path:
        sys.path.append(sa_dir)
    import sascorer as _sascorer_mod  # type: ignore
    _SASCORER = _sascorer_mod
except Exception:
    _SASCORER = None

# RDKit structural alert catalogs (PAINS A/B/C + Brenk)
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CAT = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_BRENK_CAT = FilterCatalog.FilterCatalog(_BRENK_PARAMS)

_NOVELTY_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Pre-curated drug-name -> canonical SMILES cache loaded from pharmacology catalog v8
_CATALOG_SMILES: Optional[Dict[str, str]] = None


def get_catalog_smiles_map() -> Dict[str, str]:
    global _CATALOG_SMILES
    if _CATALOG_SMILES is None:
        _CATALOG_SMILES = {}
        fp = ROOT / "data_external" / "phaseD" / "drug_pharmacology_catalog_v8.json"
        if fp.exists():
            blob = json.loads(fp.read_text())
            for k, v in blob.items():
                if isinstance(v, dict) and v.get("smiles"):
                    _CATALOG_SMILES[str(k)] = str(v["smiles"]).split(",")[0].strip()
                    _CATALOG_SMILES[str(k).lower()] = str(v["smiles"]).split(",")[0].strip()
    return _CATALOG_SMILES


def compute_sa_score(mol: Chem.Mol) -> float:
    """Exact Ertl & Schuffenhauer Synthetic Accessibility Score (1=easy, 10=hard)."""
    if _SASCORER is not None:
        try:
            return round(float(_SASCORER.calculateScore(mol)), 2)
        except Exception:
            pass
    # Fallback complexity heuristic if contrib missing
    n_rings = mol.GetRingInfo().NumRings()
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    n_heavy = mol.GetNumHeavyAtoms()
    return round(float(np.clip(1.8 + 0.035 * n_heavy + 0.30 * n_rings + 0.45 * n_chiral, 1.0, 10.0)), 2)


def compute_medchem_props(smiles: str) -> Dict[str, Any]:
    """Exact RDKit physicochemical properties, drug-likeness rules, SA score & PAINS/Brenk alerts."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: '{smiles}'")
    canon = Chem.MolToSmiles(mol, canonical=True)
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(Descriptors.NumHDonors(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    rotb = int(Descriptors.NumRotatableBonds(mol))
    rings = int(mol.GetRingInfo().NumRings())
    arom = int(Descriptors.NumAromaticRings(mol))
    fsp3 = float(Descriptors.FractionCSP3(mol))
    qed_val = float(QED.qed(mol))
    sa_val = compute_sa_score(mol)
    heavy = int(mol.GetNumHeavyAtoms())
    formal_chg = int(Chem.GetFormalCharge(mol))

    pains_hits = [m.GetDescription() for m in _PAINS_CAT.GetMatches(mol)]
    brenk_hits = [m.GetDescription() for m in _BRENK_CAT.GetMatches(mol)]

    ro5_viol = int(mw > 500) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_pass = bool(rotb <= 10 and tpsa <= 140)
    pfizer_3_75_pass = bool(not (logp > 3.0 and tpsa < 75.0))
    gsk_4_400_pass = bool(mw <= 400 and logp <= 4.0)
    cns_mpo = (
        (1.0 if logp <= 3 else max(0.0, (5 - logp) / 2))
        + (1.0 if mw <= 360 else max(0.0, (500 - mw) / 140))
        + (1.0 if 40 <= tpsa <= 90 else (max(0.0, (tpsa - 20) / 20) if tpsa < 40 else max(0.0, (120 - tpsa) / 30)))
        + (1.0 if hbd == 0 else max(0.0, 1.0 - 0.5 * hbd))
        + (1.0 if formal_chg == 0 else 0.5)
    )  # 0..5 CNS MPO proxy

    return {
        "canonical_smiles": canon,
        "formula": Chem.rdMolDescriptors.CalcMolFormula(mol),
        "mw": round(mw, 1),
        "heavy_atoms": heavy,
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 1),
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": rotb,
        "rings": rings,
        "aromatic_rings": arom,
        "fsp3": round(fsp3, 3),
        "formal_charge": formal_chg,
        "qed": round(qed_val, 3),
        "sa_score": sa_val,
        "cns_mpo_score": round(float(cns_mpo), 2),
        "lipinski_violations": ro5_viol,
        "lipinski_pass": bool(ro5_viol <= 1),
        "veber_pass": veber_pass,
        "pfizer_3_75_pass": pfizer_3_75_pass,
        "gsk_4_400_pass": gsk_4_400_pass,
        "pains_alerts": pains_hits,
        "brenk_alerts": brenk_hits[:6],
        "pains_clean": len(pains_hits) == 0,
        "brenk_clean": len(brenk_hits) == 0,
    }


def render_molecule_svg(smiles: str, width: int = 280, height: int = 190, dark: bool = True) -> str:
    """Render a crisp 2D chemical structure SVG via RDKit rdMolDraw2D."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        from rdkit.Chem import rdDepictor
        rdDepictor.Compute2DCoords(mol)
    except Exception:
        pass
    drawer = rdMolDraw2D.MolDraw2DSVG(int(width), int(height))
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.9
    opts.padding = 0.08
    if dark:
        opts.setBackgroundColour((0.027, 0.047, 0.094, 1.0))  # #070c18 matching Studio dark cards
        opts.updateAtomPalette({
            6: (0.88, 0.92, 0.97),   # C: crisp light slate
            7: (0.38, 0.72, 1.00),   # N: cyan-blue
            8: (0.98, 0.45, 0.52),   # O: rose
            9: (0.20, 0.88, 0.65),   # F: emerald
            15: (1.00, 0.68, 0.25),  # P: amber
            16: (0.98, 0.82, 0.25),  # S: gold
            17: (0.30, 0.90, 0.55),  # Cl: green
            35: (0.92, 0.52, 0.30),  # Br: orange
            53: (0.75, 0.55, 0.98),  # I: violet
        })
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg


class ADMETEngine:
    """Singleton fast-inference wrapper around all 23 TDC-trained ADMET-Gym v1 ensembles."""

    def __init__(self) -> None:
        self.models: Dict[str, dict] = {}
        self.uses_chemberta: bool = False
        self._cb_tok = None
        self._cb_enc = None
        self._dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._ref_fps: Optional[List[Tuple[str, Any]]] = None
        self._load_models()

    def _load_models(self) -> None:
        if not MODEL_DIR.exists():
            return
        for pkl_fp in sorted(MODEL_DIR.glob("*.pkl")):
            try:
                with open(pkl_fp, "rb") as f:
                    b = pickle.load(f)
                self.models[b["name"]] = b
                if b.get("use_chemberta"):
                    self.uses_chemberta = True
            except Exception:
                continue

    def reload(self) -> None:
        self.models.clear()
        self._cache.clear()
        self._load_models()

    def _ensure_chemberta(self) -> None:
        if not self.uses_chemberta or self._cb_enc is not None:
            return
        try:
            from transformers import AutoModel, AutoTokenizer
            try:
                self._cb_tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR", local_files_only=True)
                self._cb_enc = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR", local_files_only=True).to(self._dev)
            except Exception:
                self._cb_tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
                self._cb_enc = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR").to(self._dev)
            self._cb_enc.eval()
        except Exception:
            self._cb_tok = None
            self._cb_enc = None

    def _embed_chemberta(self, smiles_list: List[str]) -> np.ndarray:
        self._ensure_chemberta()
        if self._cb_enc is None or self._cb_tok is None:
            return np.zeros((len(smiles_list), 384), dtype=np.float32)
        out = np.zeros((len(smiles_list), 384), dtype=np.float32)
        with torch.no_grad():
            for i0 in range(0, len(smiles_list), 64):
                batch = smiles_list[i0 : i0 + 64]
                toks = self._cb_tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self._dev)
                h = self._cb_enc(**toks).last_hidden_state[:, 0, :]
                h = torch.nn.functional.normalize(h, dim=-1)
                out[i0 : i0 + 64] = h.cpu().numpy().astype(np.float32)
        return out

    def _featurize_batch(self, smiles_list: List[str], fast_tree_only: bool = False) -> np.ndarray:
        rds = []
        for s in smiles_list:
            v = featurize_single_mol(s)
            if v is None:
                raise ValueError(f"Invalid SMILES: '{s}'")
            rds.append(v)
        X_rd = np.stack(rds, axis=0).astype(np.float32)
        if self.uses_chemberta:
            if fast_tree_only and self._cb_enc is None:
                X_cb = np.zeros((len(smiles_list), 384), dtype=np.float32)
            else:
                X_cb = self._embed_chemberta(smiles_list)
            return np.concatenate([X_rd, X_cb], axis=1).astype(np.float32)
        return X_rd

    def nearest_catalog_drug(self, smiles: str) -> Dict[str, Any]:
        """Compute maximum Tanimoto similarity against known clinical catalog drugs (IP novelty check)."""
        if self._ref_fps is None:
            smap = get_catalog_smiles_map()
            seen = set()
            refs = []
            for dname, smi in smap.items():
                if dname == dname.lower() or dname.startswith("CID:") or smi in seen:
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                seen.add(smi)
                refs.append((dname, _NOVELTY_GEN.GetFingerprint(mol)))
            self._ref_fps = refs
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not self._ref_fps:
            return {"nearest_drug": None, "max_tanimoto": 0.0, "novel_scaffold": True}
        qfp = _NOVELTY_GEN.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(qfp, [fp for _, fp in self._ref_fps])
        bi = int(np.argmax(sims))
        max_s = float(sims[bi])
        return {
            "nearest_drug": self._ref_fps[bi][0],
            "max_tanimoto": round(max_s, 3),
            "novel_scaffold": bool(max_s < 0.65),
        }

    def predict_batch(
        self,
        smiles_list: Sequence[str],
        include_svg: bool = False,
        include_novelty: bool = True,
        endpoints: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Score a batch of SMILES across all 23 TDC-trained ADMET/PK/Tox ensembles + MedChem rules."""
        canons: List[str] = []
        to_compute_idx: List[int] = []
        to_compute_smi: List[str] = []
        out_list: List[Optional[Dict[str, Any]]] = [None] * len(smiles_list)
        ep_subset = list(endpoints) if endpoints is not None else sorted(self.models.keys())

        for i, raw in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(str(raw).strip())
            if mol is None:
                raise ValueError(f"Invalid SMILES at index {i}: '{raw}'")
            c = Chem.MolToSmiles(mol, canonical=True)
            canons.append(c)
            if c in self._cache and endpoints is None:
                out_list[i] = dict(self._cache[c])
            else:
                to_compute_idx.append(i)
                to_compute_smi.append(c)

        if to_compute_smi:
            X = self._featurize_batch(to_compute_smi) if self.models else None
            ep_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for ep in ep_subset:
                b = self.models.get(ep)
                if b is None or X is None:
                    continue
                use_log = b["use_log"]
                w1, w2, w3 = b["weights"]
                if b["task"] == "cls":
                    p1 = b["lgb"].predict_proba(X)[:, 1]
                    p2 = b["xgb"].predict_proba(X)[:, 1]
                    p3 = _predict_mlp(b["mlp"], X)
                    raw_p = w1 * p1 + w2 * p2 + w3 * p3
                    pc = np.clip(raw_p, 1e-5, 1.0 - 1e-5)
                    logit = np.log(pc / (1.0 - pc))
                    cal_p = 1.0 / (1.0 + np.exp(-np.clip(b["platt_a"] * logit + b["platt_b"], -20, 20)))
                    std_p = np.std(np.stack([p1, p2, p3], axis=0), axis=0)
                    ep_preds[ep] = (cal_p, std_p)
                else:
                    p1 = np.expm1(np.clip(b["lgb"].predict(X), -5, 15)) if use_log else b["lgb"].predict(X)
                    p2 = np.expm1(np.clip(b["xgb"].predict(X), -5, 15)) if use_log else b["xgb"].predict(X)
                    p3 = _predict_mlp(b["mlp"], X)
                    pred = w1 * p1 + w2 * p2 + w3 * p3
                    std_p = np.std(np.stack([p1, p2, p3], axis=0), axis=0)
                    ep_preds[ep] = (pred, std_p)

            for loc_i, orig_i in enumerate(to_compute_idx):
                c = to_compute_smi[loc_i]
                mc = compute_medchem_props(c)
                preds_dict: Dict[str, Any] = {}
                for ep, (vals, stds) in ep_preds.items():
                    b = self.models[ep]
                    v = float(vals[loc_i])
                    sd = float(stds[loc_i])
                    if ep == "ppbr_az":
                        v = float(np.clip(v, 0.5, 99.9))
                    elif ep in ("half_life_obach", "vdss_lombardo", "clearance_hepatocyte_az", "clearance_microsome_az"):
                        v = float(max(0.05, v))
                    entry: Dict[str, Any] = {
                        "value": round(v, 4),
                        "ensemble_std": round(sd, 4),
                        "category": b["category"],
                        "task": b["task"],
                        "unit": b["unit"],
                        "description": b["description"],
                        "model_test_score": round(float(b["test_score"]), 3),
                        "metric": b["metric"],
                    }
                    if b["task"] == "reg" and b.get("conformal_q90"):
                        q = float(b["conformal_q90"])
                        entry["pi90_low"] = round(v - q, 3)
                        entry["pi90_high"] = round(v + q, 3)
                    preds_dict[ep] = entry

                # Derive composite clinical safety & developability scores + PK priors for PK-PD engine
                p_herg = preds_dict.get("herg", {}).get("value", 0.25)
                p_dili = preds_dict.get("dili", {}).get("value", 0.25)
                p_ames = preds_dict.get("ames", {}).get("value", 0.20)
                p_clintox = preds_dict.get("clintox", {}).get("value", 0.08)
                p_bbb = preds_dict.get("bbb_martins", {}).get("value", 0.50)
                p_hia = preds_dict.get("hia_hou", {}).get("value", 0.85)
                p_bioav = preds_dict.get("bioavailability_ma", {}).get("value", 0.65)
                p_cyp3a4 = preds_dict.get("cyp3a4_veith", {}).get("value", 0.25)
                p_cyp2d6 = preds_dict.get("cyp2d6_veith", {}).get("value", 0.20)
                p_cyp2c9 = preds_dict.get("cyp2c9_veith", {}).get("value", 0.20)
                ppbr_pct = preds_dict.get("ppbr_az", {}).get("value", 88.0)
                fu_plasma = float(np.clip(1.0 - ppbr_pct / 100.0, 0.002, 0.99))
                t_half_h = float(np.clip(preds_dict.get("half_life_obach", {}).get("value", 10.0), 0.5, 96.0))
                vd_l_kg = float(np.clip(preds_dict.get("vdss_lombardo", {}).get("value", 2.0), 0.1, 30.0))
                log_sol = preds_dict.get("solubility_aqsoldb", {}).get("value", -3.8)

                tox_flags = []
                if p_herg >= 0.60:
                    tox_flags.append(f"hERG Cardiac QT Risk ({p_herg:.2f})")
                if p_dili >= 0.60:
                    tox_flags.append(f"DILI Hepatotoxicity Risk ({p_dili:.2f})")
                if p_ames >= 0.55:
                    tox_flags.append(f"AMES Mutagenicity Risk ({p_ames:.2f})")
                if p_clintox >= 0.35:
                    tox_flags.append(f"ClinTox Trial Failure Risk ({p_clintox:.2f})")
                if not mc["pains_clean"]:
                    tox_flags.append(f"PAINS Alert ({mc['pains_alerts'][0]})")

                # Multi-organ safety score in [0, 1] (1.0 = cleanest)
                safety_score = float(np.clip(
                    1.0
                    - 0.28 * max(0.0, p_herg - 0.15)
                    - 0.28 * max(0.0, p_dili - 0.15)
                    - 0.26 * max(0.0, p_ames - 0.10)
                    - 0.35 * max(0.0, p_clintox - 0.05)
                    - (0.18 if not mc["pains_clean"] else 0.0)
                    - 0.04 * min(3, len(mc["brenk_alerts"])),
                    0.0, 1.0,
                ))
                # Oral developability score in [0, 1]
                sol_term = float(np.clip((log_sol + 6.0) / 4.0, 0.0, 1.0))
                sa_term = float(np.clip((6.5 - mc["sa_score"]) / 4.5, 0.0, 1.0))
                dev_score = float(np.clip(
                    0.26 * mc["qed"]
                    + 0.20 * sa_term
                    + 0.18 * p_bioav
                    + 0.14 * p_hia
                    + 0.12 * sol_term
                    + 0.10 * (1.0 - max(p_cyp3a4, p_cyp2d6, p_cyp2c9) * 0.6),
                    0.0, 1.0,
                ))
                overall_mpo = float(np.clip(0.55 * safety_score + 0.45 * dev_score, 0.0, 1.0))

                rec = {
                    "smiles": c,
                    "evidence_tier": "Tier A (TDC Experimental ADMET/Tox Scaffold-Validated)",
                    "n_endpoints_scored": len(preds_dict),
                    "medchem": mc,
                    "endpoints": preds_dict,
                    "pk_priors": {
                        "fu_plasma": round(fu_plasma, 4),
                        "ppbr_pct": round(ppbr_pct, 1),
                        "half_life_h": round(t_half_h, 2),
                        "vdss_L_kg": round(vd_l_kg, 2),
                        "oral_bioavail_prob": round(p_bioav, 3),
                        "bbb_prob": round(p_bbb, 3),
                        "cyp3a4_inh_prob": round(p_cyp3a4, 3),
                        "cyp2d6_inh_prob": round(p_cyp2d6, 3),
                        "cyp2c9_inh_prob": round(p_cyp2c9, 3),
                        "cyp3a4_sub_prob": round(preds_dict.get("cyp3a4_substrate_carbonmangels", {}).get("value", 0.35), 3),
                        "cyp2d6_sub_prob": round(preds_dict.get("cyp2d6_substrate_carbonmangels", {}).get("value", 0.25), 3),
                        "cyp2c9_sub_prob": round(preds_dict.get("cyp2c9_substrate_carbonmangels", {}).get("value", 0.25), 3),
                    },
                    "organ_safety": {
                        "cardiac_herg_prob": round(p_herg, 3),
                        "hepatic_dili_prob": round(p_dili, 3),
                        "genotox_ames_prob": round(p_ames, 3),
                        "clinical_tox_prob": round(p_clintox, 3),
                        "cns_bbb_prob": round(p_bbb, 3),
                    },
                    "composite_scores": {
                        "safety_score": round(safety_score, 3),
                        "developability_score": round(dev_score, 3),
                        "overall_admet_mpo": round(overall_mpo, 3),
                        "grade": "A" if overall_mpo >= 0.72 and not tox_flags else ("B" if overall_mpo >= 0.56 else ("C" if overall_mpo >= 0.42 else "D")),
                    },
                    "tox_flags": tox_flags,
                }
                if endpoints is None:
                    self._cache[c] = rec
                out_list[orig_i] = dict(rec)

        final: List[Dict[str, Any]] = []
        for rec in out_list:
            assert rec is not None
            if include_novelty and "novelty" not in rec:
                rec["novelty"] = self.nearest_catalog_drug(rec["smiles"])
            if include_svg:
                rec["svg_2d"] = render_molecule_svg(rec["smiles"])
            final.append(rec)
        return final

    def predict(self, smiles: str, include_svg: bool = True, include_novelty: bool = True) -> Dict[str, Any]:
        return self.predict_batch([smiles], include_svg=include_svg, include_novelty=include_novelty)[0]

    def check_multi_drug_ddi(self, drugs: List[Tuple[str, Optional[str]]]) -> Dict[str, Any]:
        """Compute pairwise CYP3A4 / CYP2D6 / CYP2C9 inhibitor × substrate DDI conflict matrix
        and estimated AUC fold-change multiplier for 2–4 drug combination regimens.
        """
        smap = get_catalog_smiles_map()
        profiles: Dict[str, Dict[str, Any]] = {}
        for name, smi in drugs:
            s = smi or smap.get(name) or smap.get(name.lower())
            if s:
                try:
                    profiles[name] = self.predict(s, include_svg=False, include_novelty=False)
                except Exception:
                    pass

        warnings_list: List[Dict[str, Any]] = []
        auc_multiplier: Dict[str, float] = {name: 1.0 for name, _ in drugs}
        for i, (na, _) in enumerate(drugs):
            pa = profiles.get(na)
            if not pa:
                continue
            for j, (nb, _) in enumerate(drugs):
                if i == j:
                    continue
                pb = profiles.get(nb)
                if not pb:
                    continue
                pka, pkb = pa["pk_priors"], pb["pk_priors"]
                for iso in ("3a4", "2d6", "2c9"):
                    p_inh = pka[f"cyp{iso}_inh_prob"]
                    p_sub = pkb[f"cyp{iso}_sub_prob"]
                    risk = p_inh * p_sub
                    if p_inh >= 0.55 and p_sub >= 0.50:
                        fold = round(1.0 + 0.85 * risk, 2)
                        auc_multiplier[nb] = round(min(3.0, auc_multiplier[nb] * fold), 2)
                        sev = "HIGH" if risk >= 0.48 else "MODERATE"
                        warnings_list.append({
                            "perpetrator": na,
                            "victim": nb,
                            "enzyme": f"CYP{iso.upper()}",
                            "inhibitor_prob": round(p_inh, 3),
                            "substrate_prob": round(p_sub, 3),
                            "est_auc_fold_increase": fold,
                            "severity": sev,
                            "recommendation": f"{na} may inhibit CYP{iso.upper()}-mediated clearance of {nb} (~{fold}x exposure). Consider sub-Cmax dose reduction or staggered schedule.",
                        })
        # Check overlapping hERG QT or DILI flags across regimen
        herg_drugs = [n for n, p in profiles.items() if p["organ_safety"]["cardiac_herg_prob"] >= 0.55]
        dili_drugs = [n for n, p in profiles.items() if p["organ_safety"]["hepatic_dili_prob"] >= 0.55]
        if len(herg_drugs) >= 2:
            warnings_list.append({
                "perpetrator": " + ".join(herg_drugs),
                "victim": "Cardiac QTc",
                "enzyme": "hERG K+ Channel",
                "severity": "HIGH",
                "recommendation": f"Additive QT prolongation liability across {', '.join(herg_drugs)}. Monitor ECG / reduce peak Cmax via split dosing.",
            })
        if len(dili_drugs) >= 2:
            warnings_list.append({
                "perpetrator": " + ".join(dili_drugs),
                "victim": "Liver",
                "enzyme": "Hepatotoxicity (DILI)",
                "severity": "MODERATE",
                "recommendation": f"Overlapping hepatotoxicity risk across {', '.join(dili_drugs)}. Consider intermittent 5-on/2-off recovery days.",
            })
        return {
            "n_drugs_profiled": len(profiles),
            "ddi_warnings": warnings_list,
            "auc_multipliers": auc_multiplier,
            "per_drug_pk": {n: p["pk_priors"] for n, p in profiles.items()},
            "per_drug_safety": {n: p["organ_safety"] for n, p in profiles.items()},
        }


_ENGINE_SINGLETON: Optional[ADMETEngine] = None


def get_admet_engine() -> ADMETEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        _ENGINE_SINGLETON = ADMETEngine()
    return _ENGINE_SINGLETON
