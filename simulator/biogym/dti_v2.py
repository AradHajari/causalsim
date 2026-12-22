"""Production 5-Seed Pan-Disease ColdStart-DTI v2 Inference Engine.

Loads `results/biogym/coldstart_dti_v2.pt` (5-fold unseen-molecule ensemble trained strictly on
ChEMBL 37 + Klaeger 2017 physical binding assays across 142+ human pan-disease targets & 471+ ESM-2
proteins) and delivers:
  - Fast batched affinity prediction `pAff` (pIC50/pKi/pKd) + binding probability `P(bind)`
  - 5-model epistemic uncertainty `std_pAff` per `(molecule, target)` pair
  - Exact ChEMBL 37 experimental lookup flagging (when SMILES matches a curated assay)
  - Optional chemist-provided biochemical `IC50_nM` anchor fusion
  - Strict tumor-suppressor / structural protein exclusion mask for zero-shot kinase/target display
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

from simulator.biogym.train_admet_gym import featurize_single_mol
from simulator.biogym.train_dti_v2 import ColdStartDTIv2Net

RDLogger.DisableLog("rdApp.*")

ROOT = Path(".")
BIO_DIR = ROOT / "data_external" / "biogym"
CKPT_PATH = ROOT / "results" / "biogym" / "coldstart_dti_v2.pt"
META_PATH = BIO_DIR / "pandisease_targets_meta.json"
REPORT_PATH = ROOT / "results" / "biogym" / "dti_v2_benchmark_report.json"

EXCLUDED_NON_TARGETS = {
    "CDH1", "CDH2", "CTNNA1", "VIM", "FN1", "GAB1", "GAB2", "DNA_DAMAGE",
    "APC", "ARID1A", "LATS1", "LATS2", "TP53", "PTEN", "RB1", "SMAD4",
    "CDKN2A", "CDKN1A", "NF1", "NF2", "STK11", "VHL", "BRCA1", "BRCA2",
}


class ColdStartDTIv2Engine:
    """Singleton 5-model ensemble pan-disease protein-ligand affinity projector."""

    def __init__(self) -> None:
        self.dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.loaded = False
        self.trained_genes: List[str] = []
        self.gene_to_idx: Dict[str, int] = {}
        self.prot_tensor: Optional[torch.Tensor] = None
        self.models: List[Tuple[ColdStartDTIv2Net, np.ndarray, np.ndarray]] = []
        self.target_meta: Dict[str, dict] = {}
        self._cb_tok = None
        self._cb_enc = None
        self._chembl_lookup: Dict[str, Dict[str, float]] = {}
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._load()

    def _load(self) -> None:
        if META_PATH.exists():
            self.target_meta = json.loads(META_PATH.read_text())
        if not CKPT_PATH.exists():
            return
        blob = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        self.trained_genes = [str(g).upper() for g in blob["trained_genes"]]
        all_g = [str(g).upper() for g in blob["all_esm_genes"]]
        all_e = np.asarray(blob["all_esm_embeddings"], dtype=np.float32)
        a_map = {g: all_e[i] for i, g in enumerate(all_g)}
        # Restrict default matrix to the curated trained druggable pan-disease targets (high signal, zero noise)
        keep_g = [g for g in self.trained_genes if g in a_map and g not in EXCLUDED_NON_TARGETS]
        self.trained_genes = keep_g
        self.gene_to_idx = {g: i for i, g in enumerate(keep_g)}
        p_mat = np.stack([a_map[g] for g in keep_g], axis=0).astype(np.float32)
        self.prot_tensor = torch.tensor(p_mat, dtype=torch.float32, device=self.dev)

        self.models = []
        for ck in blob["models"]:
            net = ColdStartDTIv2Net(ck["mol_dim"], ck["prot_dim"], ck.get("proj_dim", 256), dropout=0.0).to(self.dev)
            net.load_state_dict(ck["state_dict"])
            net.eval()
            self.models.append((net, np.asarray(ck["mu"], dtype=np.float32), np.asarray(ck["sd"], dtype=np.float32)))

        # Lightweight experimental lookup from ChEMBL 37 parquet for honest provenance tagging
        pq = BIO_DIR / "chembl_dti_v2.parquet"
        if pq.exists():
            try:
                df = pd.read_parquet(pq, columns=["smiles", "gene", "paff"])
                for s, g, v in zip(df["smiles"], df["gene"], df["paff"]):
                    d = self._chembl_lookup.setdefault(str(s), {})
                    d[str(g).upper()] = float(v)
            except Exception:
                pass
        self.loaded = len(self.models) > 0

    def reload(self) -> None:
        self._cache.clear()
        self.models.clear()
        self.loaded = False
        self._load()

    def _embed_chemberta(self, smiles_list: List[str]) -> np.ndarray:
        if self._cb_enc is None:
            try:
                from transformers import AutoModel, AutoTokenizer
                try:
                    self._cb_tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR", local_files_only=True)
                    self._cb_enc = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR", local_files_only=True).to(self.dev)
                except Exception:
                    self._cb_tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
                    self._cb_enc = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR").to(self.dev)
                self._cb_enc.eval()
            except Exception:
                return np.zeros((len(smiles_list), 384), dtype=np.float32)
        out = np.zeros((len(smiles_list), 384), dtype=np.float32)
        with torch.no_grad():
            for i0 in range(0, len(smiles_list), 64):
                b = smiles_list[i0 : i0 + 64]
                toks = self._cb_tok(b, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.dev)
                h = self._cb_enc(**toks).last_hidden_state[:, 0, :]
                h = torch.nn.functional.normalize(h, dim=-1)
                out[i0 : i0 + 64] = h.cpu().numpy().astype(np.float32)
        return out

    @torch.no_grad()
    def score_matrix_batch(
        self,
        smiles_list: Sequence[str],
        use_chemberta: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (prob_mean [B, P], paff_mean [B, P], paff_std [B, P]) across `self.trained_genes`."""
        if not self.loaded or self.prot_tensor is None:
            raise RuntimeError("ColdStart-DTI v2 checkpoint not loaded yet.")
        B = len(smiles_list)
        P = len(self.trained_genes)
        canons: List[str] = []
        todo_i, todo_s = [], []
        pm_out = np.zeros((B, P), dtype=np.float32)
        am_out = np.zeros((B, P), dtype=np.float32)
        as_out = np.zeros((B, P), dtype=np.float32)

        for i, s in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(str(s).strip())
            if mol is None:
                raise ValueError(f"Invalid SMILES: '{s}'")
            c = Chem.MolToSmiles(mol, canonical=True)
            canons.append(c)
            if c in self._cache:
                pm_out[i], am_out[i], as_out[i] = self._cache[c]
            else:
                todo_i.append(i)
                todo_s.append(c)

        if todo_s:
            X_rd = np.stack([featurize_single_mol(s) for s in todo_s], axis=0).astype(np.float32)
            X_cb = self._embed_chemberta(todo_s) if use_chemberta else np.zeros((len(todo_s), 384), dtype=np.float32)
            X = np.concatenate([X_rd, X_cb], axis=1).astype(np.float32)

            S = len(self.models)
            probs_s = np.zeros((S, len(todo_s), P), dtype=np.float32)
            paffs_s = np.zeros((S, len(todo_s), P), dtype=np.float32)
            for si, (net, mu, sd) in enumerate(self.models):
                xn = np.clip((X - mu) / sd, -6.0, 6.0).astype(np.float32)
                xt = torch.tensor(xn, dtype=torch.float32, device=self.dev)
                lg, pa = net.forward_matrix(xt, self.prot_tensor)
                probs_s[si] = torch.sigmoid(lg).cpu().numpy()
                paffs_s[si] = np.clip(pa.cpu().numpy(), 4.0, 10.5)

            pm = probs_s.mean(axis=0)
            am = paffs_s.mean(axis=0)
            asd = paffs_s.std(axis=0)
            for li, oi in enumerate(todo_i):
                pm_out[oi], am_out[oi], as_out[oi] = pm[li], am[li], asd[li]
                self._cache[todo_s[li]] = (pm[li].copy(), am[li].copy(), asd[li].copy())

        return pm_out, am_out, as_out

    def profile_molecule(
        self,
        smiles: str,
        top_k: int = 12,
        known_targets: Optional[Dict[str, float]] = None,
        target_filter: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Full pan-disease binding profile for one SMILES with experimental & epistemic provenance."""
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES: '{smiles}'")
        canon = Chem.MolToSmiles(mol, canonical=True)
        pm, am, asd = self.score_matrix_batch([canon])
        p_vec, a_vec, s_vec = pm[0], am[0], asd[0]

        exp_map = self._chembl_lookup.get(canon, {})
        kt_norm = {str(k).strip().upper(): float(v) for k, v in (known_targets or {}).items() if float(v) > 0}
        filt_set = {str(g).upper() for g in target_filter} if target_filter else None

        rows: List[Dict[str, Any]] = []
        seen = set()
        # First include chemist-provided biochemical anchors (even if outside 142 trained set)
        for g, ic_nm in kt_norm.items():
            if filt_set and g not in filt_set:
                continue
            pv = float(np.clip(9.0 - math.log10(max(ic_nm, 0.01)), 4.5, 10.5))
            meta = self.target_meta.get(g, {})
            rows.append({
                "gene": g,
                "predicted_pAff": round(pv, 2),
                "est_ic50_nM": round(ic_nm, 2),
                "binding_prob": 1.0,
                "epistemic_std": 0.0,
                "source": "Biochemical IC50 Anchor",
                "family": meta.get("family", "Target"),
                "area": meta.get("area", "User Specified"),
                "rank_score": 100.0 + pv,
            })
            seen.add(g)

        for i, g in enumerate(self.trained_genes):
            if g in seen:
                continue
            if filt_set and g not in filt_set:
                continue
            is_exp = g in exp_map
            pv = float(exp_map[g]) if is_exp else float(a_vec[i])
            bp = 0.99 if (is_exp and pv >= 6.0) else float(p_vec[i])
            sd = 0.0 if is_exp else float(s_vec[i])
            est_nm = float(10.0 ** (9.0 - pv))
            meta = self.target_meta.get(g, {})
            rank_sc = (20.0 + pv if is_exp else (bp * pv - 0.5 * sd))
            rows.append({
                "gene": g,
                "predicted_pAff": round(pv, 2),
                "est_ic50_nM": round(est_nm, 1) if est_nm < 1e5 else round(est_nm, 0),
                "binding_prob": round(bp, 3),
                "epistemic_std": round(sd, 3),
                "source": "ChEMBL 37 Experimental" if is_exp else "ColdStart-DTI v2 (Zero-Shot)",
                "family": meta.get("family", "Signaling"),
                "area": meta.get("area", "Pan-Disease"),
                "rank_score": rank_sc,
            })

        rows.sort(key=lambda r: r["rank_score"], reverse=True)
        for r in rows:
            r.pop("rank_score", None)
        return {
            "smiles": canon,
            "n_targets_screened": len(self.trained_genes),
            "n_experimental_matches": len(exp_map),
            "top_targets": rows[:top_k],
            "all_scores": {r["gene"]: r for r in rows[:40]},
        }


_DTI_SINGLETON: Optional[ColdStartDTIv2Engine] = None


def get_dti_v2_engine() -> ColdStartDTIv2Engine:
    global _DTI_SINGLETON
    if _DTI_SINGLETON is None:
        _DTI_SINGLETON = ColdStartDTIv2Engine()
    return _DTI_SINGLETON
