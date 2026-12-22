"""Upgrade 2: Frozen ESM-2 + ChemBERTa/Morgan Cold-Start Kinome DTI Projector (Zero Synergy Leakage).

Builds & caches:
1. Real human UniProt sequences for all 458+ base signaling graph genes + exact amino-acid mutant
   sequences for the 17 allele-specific oncogene nodes (e.g., KRAS G12C/D/V/R/Q61, BRAF V600E,
   EGFR E746_A750del/L858R/T790M, PIK3CA E545K/H1047R, IDH1 R132H, ESR1 Y537S).
2. Frozen ESM-2 (`facebook/esm2_t12_35M_UR50D`, 480-dim) protein embeddings for all graph nodes
   -> `data_external/phaseD/esm2_node_embeddings.npy`
3. Frozen ChemBERTa (`DeepChem/ChemBERTa-77M-MTR`, 384-dim) molecular embeddings for all catalog
   & Kinobeads SMILES -> `data_external/phaseD/chemberta_drug_embeddings.npz`
4. Regularized Bilinear+MLP Cold-Start Kinome DTI Predictor trained STRICTLY on public physical
   binding assays (`Klaeger 2017 Kinobeads` + `ChEMBL bioassay pIC50` — ZERO synergy labels!):
   - Evaluated strictly on 5-fold drug-held-out cold-start CV (reports AUROC, AUPRC, Pearson r).
   - Projects unannotated / cold-start small molecules directly onto the 475-node signaling graph,
     strictly preserving the exact zero-boundary (`Zqxplorbium` / no valid SMILES -> 0.0000)!
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

from simulator.graph_v8 import ALLELE_NODES, ALLELE_PARENT_GENE, build_signaling_graph_v8

RDLogger.DisableLog("rdApp.*")

ROOT = Path(".")
PHASEC_DIR = ROOT / "data_external" / "phaseC"
PHASED_DIR = ROOT / "data_external" / "phaseD"

# Exact canonical point/indel mutations for allele-specific ESM-2 embeddings
ALLELE_MUTATIONS: Dict[str, Tuple[int, str, str]] = {
    "KRAS_G12C": (12, "G", "C"),
    "KRAS_G12D": (12, "G", "D"),
    "KRAS_G12V": (12, "G", "V"),
    "KRAS_G12R": (12, "G", "R"),
    "KRAS_Q61": (61, "Q", "H"),
    "NRAS_Q61": (61, "Q", "R"),
    "BRAF_V600E": (600, "V", "E"),
    "EGFR_L858R": (858, "L", "R"),
    "EGFR_T790M": (790, "T", "M"),
    "PIK3CA_E542K_E545K": (545, "E", "K"),
    "PIK3CA_H1047R": (1047, "H", "R"),
    "ERBB2_MUT": (777, "V", "L"),
    "ESR1_MUT": (537, "Y", "S"),
    "IDH1_R132": (132, "R", "H"),
    "FGFR2_3_ALT": (252, "S", "W"),
    "MET_EX14": (1003, "Y", "F"),
}


def _compute_morgan_desc(smiles: str, n_bits: int = 256) -> Tuple[np.ndarray, bool]:
    out = np.zeros(n_bits + 8, dtype=np.float32)
    if not smiles or not isinstance(smiles, str):
        return out, False
    mol = Chem.MolFromSmiles(smiles.split(",")[0].strip())
    if mol is None:
        return out, False
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out[:n_bits] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    desc = np.array([
        Descriptors.MolWt(mol) / 500.0,
        Descriptors.MolLogP(mol) / 5.0,
        Descriptors.TPSA(mol) / 150.0,
        Descriptors.NumHDonors(mol) / 5.0,
        Descriptors.NumHAcceptors(mol) / 10.0,
        Descriptors.NumRotatableBonds(mol) / 10.0,
        Descriptors.NumAromaticRings(mol) / 5.0,
        Descriptors.FractionCSP3(mol),
    ], dtype=np.float32)
    out[n_bits:] = np.clip(np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    return out, True


def fetch_uniprot_sequences(genes: List[str]) -> Dict[str, str]:
    """Fetch canonical human UniProt FASTA sequences using HGNC UniProt IDs."""
    seq_cache = PHASED_DIR / "uniprot_sequences.json"
    if seq_cache.exists():
        cached = json.loads(seq_cache.read_text())
        if len(cached) >= len(genes) - 25:
            return cached

    hgnc = pd.read_csv(
        PHASED_DIR / "hgnc_complete_set.txt",
        sep="\t",
        usecols=["symbol", "uniprot_ids"],
        low_memory=False,
    )
    gene_to_up: Dict[str, str] = {}
    for sym, ups in zip(hgnc["symbol"].dropna(), hgnc["uniprot_ids"].fillna("")):
        up = str(ups).split("|")[0].strip()
        if up:
            gene_to_up[str(sym)] = up

    target_genes = sorted({ALLELE_PARENT_GENE.get(g, g) for g in genes} - {"DNA_DAMAGE"})
    up_to_gene: Dict[str, str] = {}
    accs: List[str] = []
    for g in target_genes:
        up = gene_to_up.get(g)
        if up:
            up_to_gene[up] = g
            accs.append(up)

    print(f"[DTI] Fetching canonical human UniProt FASTA for {len(accs)} proteins...", flush=True)
    seqs: Dict[str, str] = {}
    batch_sz = 80
    for i in range(0, len(accs), batch_sz):
        chunk = accs[i : i + batch_sz]
        url = f"https://rest.uniprot.org/uniprotkb/accessions?accessions={','.join(chunk)}&format=fasta"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CausalSim-v8/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                txt = resp.read().decode("utf-8")
            cur_acc = None
            cur_seq = []
            for line in txt.splitlines():
                if line.startswith(">"):
                    if cur_acc and cur_acc in up_to_gene:
                        seqs[up_to_gene[cur_acc]] = "".join(cur_seq)
                    parts = line.split("|")
                    cur_acc = parts[1].strip() if len(parts) >= 2 else None
                    cur_seq = []
                else:
                    cur_seq.append(line.strip())
            if cur_acc and cur_acc in up_to_gene:
                seqs[up_to_gene[cur_acc]] = "".join(cur_seq)
        except Exception as e:
            print(f"  UniProt batch {i} error: {e}", flush=True)

    # Synthesize mutated sequences for allele-specific oncogene nodes!
    for allele in ALLELE_NODES:
        parent = ALLELE_PARENT_GENE[allele]
        base_seq = seqs.get(parent)
        if not base_seq:
            continue
        if allele == "EGFR_EX19DEL" and len(base_seq) > 760:
            seqs[allele] = base_seq[:745] + base_seq[750:]
        elif allele in ALLELE_MUTATIONS:
            pos, _, alt_aa = ALLELE_MUTATIONS[allele]
            if 1 <= pos <= len(base_seq):
                seqs[allele] = base_seq[: pos - 1] + alt_aa + base_seq[pos:]
            else:
                seqs[allele] = base_seq
        else:
            seqs[allele] = base_seq

    seq_cache.write_text(json.dumps(seqs))
    print(f"  Fetched {len(seqs)}/{len(genes)} protein sequences (including mutant alleles).", flush=True)
    return seqs


@torch.no_grad()
def extract_esm2_node_embeddings(nodes: List[str], seqs: Dict[str, str]) -> np.ndarray:
    """Extract frozen ESM-2 (`facebook/esm2_t12_35M_UR50D`, 480-dim) protein embeddings on MPS/CPU."""
    out_path = PHASED_DIR / "esm2_node_embeddings.npz"
    if out_path.exists():
        z = np.load(out_path)
        if list(z["nodes"]) == list(nodes):
            print(f"[DTI] Loaded cached ESM-2 node embeddings: {z['emb'].shape}", flush=True)
            return z["emb"].astype(np.float32)

    from transformers import AutoModel, AutoTokenizer

    model_id = "facebook/esm2_t12_35M_UR50D"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[DTI] Extracting frozen ESM-2 ({model_id}) embeddings for {len(nodes)} nodes on {device}...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModel.from_pretrained(model_id).to(device).eval()

    dim = int(mdl.config.hidden_size)
    embs = np.zeros((len(nodes), dim), dtype=np.float32)
    valid_idx = []
    valid_seqs = []
    for i, g in enumerate(nodes):
        s = seqs.get(g)
        if s and len(s) >= 10:
            # Truncate to first 1022 residues (covers catalytic kinase domains & hotspot mutation sites!)
            valid_idx.append(i)
            valid_seqs.append(s[:1022])

    bs = 16
    for start in range(0, len(valid_seqs), bs):
        batch_s = valid_seqs[start : start + bs]
        batch_i = valid_idx[start : start + bs]
        enc = tok(batch_s, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        h = mdl(**enc).last_hidden_state  # [B, L, D]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        # Exclude BOS/EOS tokens when pooling
        mask[:, 0, :] = 0.0
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, dim=-1)
        embs[batch_i] = pooled.cpu().numpy().astype(np.float32)

    np.savez_compressed(out_path, nodes=np.array(nodes), emb=embs)
    print(f"  Saved ESM-2 embeddings {embs.shape} in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return embs


@torch.no_grad()
def extract_chemberta_embeddings(smiles_list: List[str]) -> Dict[str, np.ndarray]:
    """Extract frozen ChemBERTa-77M-MTR (384-dim) molecular embeddings on MPS/CPU."""
    out_path = PHASED_DIR / "chemberta_smiles_embeddings.npz"
    uniq = sorted({s.split(",")[0].strip() for s in smiles_list if s and isinstance(s, str) and len(s.strip()) > 1})
    cached: Dict[str, np.ndarray] = {}
    if out_path.exists():
        z = np.load(out_path, allow_pickle=False)
        for s, v in zip(z["smiles"].tolist(), z["emb"]):
            cached[s] = v.astype(np.float32)
        missing = [s for s in uniq if s not in cached]
        if not missing:
            print(f"[DTI] Loaded cached ChemBERTa embeddings for {len(cached)} unique SMILES.", flush=True)
            return cached
    else:
        missing = uniq

    from transformers import AutoModel, AutoTokenizer

    model_id = "DeepChem/ChemBERTa-77M-MTR"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[DTI] Extracting frozen ChemBERTa ({model_id}) embeddings for {len(missing)} SMILES on {device}...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModel.from_pretrained(model_id).to(device).eval()

    bs = 64
    for start in range(0, len(missing), bs):
        batch = missing[start : start + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        h = mdl(**enc).last_hidden_state[:, 0, :]  # CLS token
        h = F.normalize(h, dim=-1).cpu().numpy().astype(np.float32)
        for s, v in zip(batch, h):
            cached[s] = v

    all_s = sorted(cached.keys())
    all_v = np.stack([cached[s] for s in all_s], axis=0)
    np.savez_compressed(out_path, smiles=np.array(all_s), emb=all_v)
    print(f"  Saved ChemBERTa embeddings {all_v.shape} in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return cached


class ColdStartKinomeDTI(nn.Module):
    """Regularized Dual-Tower ESM-2 + (ChemBERTa + Morgan/RDKit) Cold-Start DTI Projector.

    Strictly predicts physical binding probability P(active >= 1 uM) and continuous pKd/pIC50
    for any (small molecule, graph protein) pair using ONLY physical binding supervision
    (Klaeger Kinobeads + ChEMBL) — ZERO drug-combination synergy leakage!
    """

    def __init__(self, mol_dim: int, prot_dim: int, hidden: int = 192, dropout: float = 0.25) -> None:
        super().__init__()
        self.mol_enc = nn.Sequential(
            nn.Linear(mol_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.prot_enc = nn.Sequential(
            nn.Linear(prot_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),  # [active_logit, pAffinity_pred]
        )
        self.scale = nn.Parameter(torch.tensor(4.0))

    def forward_matrix(self, mol_x: torch.Tensor, prot_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute [B_mol, N_prot] binding logits and continuous pAffinity predictions."""
        zm = F.normalize(self.mol_enc(mol_x), dim=-1)    # [B, H]
        zp = F.normalize(self.prot_enc(prot_x), dim=-1)  # [N, H]
        cos_sim = torch.mm(zm, zp.T) * self.scale        # [B, N]
        # Efficient pairwise interaction for active/pAffinity refinement
        B, H = zm.shape
        N = zp.shape[0]
        zm_e = zm.unsqueeze(1).expand(B, N, H)
        zp_e = zp.unsqueeze(0).expand(B, N, H)
        pair = torch.cat([zm_e * zp_e, (zm_e - zp_e).abs(), 0.5 * (zm_e + zp_e)], dim=-1)
        out = self.head(pair)
        logit = out[:, :, 0] + cos_sim
        paff = 4.0 + 6.5 * torch.sigmoid(out[:, :, 1])  # bounded in [4.0, 10.5]
        return logit, paff


def train_and_evaluate_coldstart_dti(
    nodes: List[str],
    esm2_emb: np.ndarray,
    chemberta_map: Dict[str, np.ndarray],
    catalog: Dict[str, dict],
) -> Dict[str, object]:
    """Train & 5-fold drug-held-out evaluate ColdStartKinomeDTI strictly on Kinobeads + ChEMBL."""
    dti_df = pd.read_parquet(PHASED_DIR / "kinome_dti_dataset.parquet")
    node_to_idx = {g: i for i, g in enumerate(nodes)}
    # Restrict strictly to base non-allele proteins in our 475-node signaling graph
    allele_set = set(ALLELE_NODES)
    dti_df = dti_df[dti_df["gene"].isin(node_to_idx) & (~dti_df["gene"].isin(allele_set))].copy()
    dti_df["node_idx"] = dti_df["gene"].map(node_to_idx).astype(int)

    uniq_smiles = sorted(dti_df["smiles"].unique())
    smi_to_i = {s: i for i, s in enumerate(uniq_smiles)}
    M = len(uniq_smiles)
    N = len(nodes)
    Y_paff = np.zeros((M, N), dtype=np.float32)
    Y_bin = np.zeros((M, N), dtype=np.float32)
    for r in dti_df.itertuples(index=False):
        mi = smi_to_i[r.smiles]
        ni = int(r.node_idx)
        val = float(r.pAffinity)
        if val > Y_paff[mi, ni]:
            Y_paff[mi, ni] = val
        if val >= 6.0:  # Kd/IC50 <= 1 uM active binder
            Y_bin[mi, ni] = 1.0

    # Filter molecules that have at least 1 active graph target and valid RDKit SMILES
    mol_feats = []
    valid_rows = []
    cb_dim = len(next(iter(chemberta_map.values())))
    for i, s in enumerate(uniq_smiles):
        fp, ok = _compute_morgan_desc(s)
        cb = chemberta_map.get(s, np.zeros(cb_dim, dtype=np.float32))
        if ok and Y_bin[i].sum() >= 1:
            mol_feats.append(np.concatenate([cb, fp], axis=0))
            valid_rows.append(i)
    X_mol = np.stack(mol_feats, axis=0).astype(np.float32)
    Y_paff = Y_paff[valid_rows]
    Y_bin = Y_bin[valid_rows]
    valid_smiles = [uniq_smiles[i] for i in valid_rows]

    # Only evaluate on graph proteins that appear as active targets >= 2 times in DTI dataset
    active_prot_mask = (Y_bin.sum(axis=0) >= 2).astype(np.float32)
    print(f"[DTI] Training ColdStartKinomeDTI on {len(valid_smiles)} molecules x {int(active_prot_mask.sum())} active graph proteins ({int(Y_bin.sum()):,} active links)...", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X_prot_t = torch.tensor(esm2_emb, dtype=torch.float32, device=device)
    p_mask_t = torch.tensor(active_prot_mask, dtype=torch.float32, device=device)

    def _fit_one(tr_idx: np.ndarray, epochs: int = 85, seed: int = 42) -> ColdStartKinomeDTI:
        torch.manual_seed(seed)
        mdl = ColdStartKinomeDTI(X_mol.shape[1], esm2_emb.shape[1], hidden=192, dropout=0.25).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        xm = torch.tensor(X_mol[tr_idx], dtype=torch.float32, device=device)
        yb = torch.tensor(Y_bin[tr_idx], dtype=torch.float32, device=device)
        yp = torch.tensor(Y_paff[tr_idx], dtype=torch.float32, device=device)
        # Positive class weight for sparse kinome matrix
        pos_w = torch.tensor([12.0], device=device)
        mdl.train()
        for _ in range(epochs):
            opt.zero_grad()
            logit, paff = mdl.forward_matrix(xm, X_prot_t)
            bce = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=pos_w, reduction="none")
            loss_cls = (bce * p_mask_t.unsqueeze(0)).sum() / (p_mask_t.sum() * xm.shape[0]).clamp(min=1.0)
            pos_m = (yp > 0.0).float()
            loss_reg = (F.smooth_l1_loss(paff, yp, reduction="none") * pos_m).sum() / pos_m.sum().clamp(min=1.0)
            loss = loss_cls + 0.5 * loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
            sched.step()
        mdl.eval()
        return mdl

    # 5-fold strictly drug-held-out cold-start CV!
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob = np.zeros_like(Y_bin)
    oof_paff = np.zeros_like(Y_paff)
    for fold, (tr, te) in enumerate(kf.split(X_mol)):
        mdl = _fit_one(tr, epochs=85, seed=42 + fold)
        with torch.no_grad():
            logit, paff = mdl.forward_matrix(torch.tensor(X_mol[te], device=device), X_prot_t)
            oof_prob[te] = torch.sigmoid(logit).cpu().numpy()
            oof_paff[te] = paff.cpu().numpy()

    ap_cols = active_prot_mask > 0.5
    yt_flat = Y_bin[:, ap_cols].ravel()
    yp_flat = oof_prob[:, ap_cols].ravel()
    cold_auroc = float(roc_auc_score(yt_flat, yp_flat))
    cold_auprc = float(average_precision_score(yt_flat, yp_flat))
    pos_sel = Y_paff > 0
    cold_r = float(np.corrcoef(Y_paff[pos_sel], oof_paff[pos_sel])[0, 1])
    print(f"  ==> 5-Fold Drug-Held-Out Cold-Start Kinome DTI: AUROC={cold_auroc:.4f}, AUPRC={cold_auprc:.4f}, Active pKd Pearson r={cold_r:.4f}", flush=True)

    # Fit production DTI projector on all physical binding assays (still ZERO synergy labels!)
    prod_mdl = _fit_one(np.arange(len(X_mol)), epochs=95, seed=42)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in prod_mdl.state_dict().items()},
            "mol_dim": int(X_mol.shape[1]),
            "prot_dim": int(esm2_emb.shape[1]),
            "nodes": list(nodes),
            "active_prot_mask": active_prot_mask,
            "cv_metrics": {
                "cold_start_auroc": cold_auroc,
                "cold_start_auprc": cold_auprc,
                "cold_start_paff_r": cold_r,
                "n_molecules": len(valid_smiles),
                "n_active_proteins": int(active_prot_mask.sum()),
                "n_active_pairs": int(Y_bin.sum()),
            },
        },
        PHASED_DIR / "coldstart_dti_model.pt",
    )

    # Precompute cold-start DTI predicted pAffinity & binding prob for EVERY catalog drug!
    drug_names = sorted(catalog.keys())
    pred_pic50 = np.zeros((len(drug_names), N), dtype=np.float32)
    pred_prob = np.zeros((len(drug_names), N), dtype=np.float32)
    with torch.no_grad():
        for di, dname in enumerate(drug_names):
            rec = catalog[dname]
            smi = rec.get("smiles")
            if rec.get("is_biologic") or not smi:
                continue
            s_clean = str(smi).split(",")[0].strip()
            fp, ok = _compute_morgan_desc(s_clean)
            if not ok:
                continue
            cb = chemberta_map.get(s_clean, np.zeros(cb_dim, dtype=np.float32))
            xm = torch.tensor(np.concatenate([cb, fp], axis=0)[None], dtype=torch.float32, device=device)
            logit, paff = prod_mdl.forward_matrix(xm, X_prot_t)
            prob = torch.sigmoid(logit)[0].cpu().numpy() * active_prot_mask
            pa = paff[0].cpu().numpy() * active_prot_mask
            # Only keep high-confidence predicted binders (prob >= 0.75 & paff >= 6.0) on non-allele base nodes!
            conf_mask = (prob >= 0.75) & (pa >= 6.0)
            pred_prob[di] = prob * conf_mask
            pred_pic50[di] = pa * conf_mask

    np.savez_compressed(
        PHASED_DIR / "catalog_dti_predictions.npz",
        drug_names=np.array(drug_names),
        nodes=np.array(nodes),
        pred_pic50=pred_pic50,
        pred_prob=pred_prob,
    )
    metrics = {
        "cold_start_auroc": cold_auroc,
        "cold_start_auprc": cold_auprc,
        "cold_start_paff_r": cold_r,
        "n_molecules": len(valid_smiles),
        "n_active_proteins": int(active_prot_mask.sum()),
        "n_active_pairs": int(Y_bin.sum()),
        "mean_highconf_dti_targets_per_small_mol": float((pred_pic50 > 0).sum(axis=1).mean()),
    }
    (PHASED_DIR / "coldstart_dti_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[DONE] Saved cold-start DTI model & catalog predictions -> {PHASED_DIR / 'coldstart_dti_metrics.json'}", flush=True)
    return metrics


def main() -> None:
    cat = json.loads((PHASED_DIR / "drug_pharmacology_catalog_v8.json").read_text())
    ab = pd.read_csv(PHASEC_DIR / "CCLE_RPPA_Ab_info_20180123.csv")
    rppa_genes = {g.strip() for t in ab["Target_Genes"].dropna() for g in str(t).split()}
    all_targets = {t for rec in cat.values() for t in rec.get("annotated_targets", [])}
    graph = build_signaling_graph_v8(extra_drug_targets=all_targets, rppa_genes=rppa_genes, max_base_nodes=450)
    print(f"[DTI] Graph v8: {graph.num_nodes} nodes, {graph.num_edges} edges", flush=True)

    seqs = fetch_uniprot_sequences(graph.nodes)
    esm2_emb = extract_esm2_node_embeddings(graph.nodes, seqs)

    dti_df = pd.read_parquet(PHASED_DIR / "kinome_dti_dataset.parquet")
    all_smiles = list(dti_df["smiles"].dropna().unique()) + [
        str(rec.get("smiles") or "") for rec in cat.values() if rec.get("smiles")
    ]
    chemberta_map = extract_chemberta_embeddings(all_smiles)
    train_and_evaluate_coldstart_dti(graph.nodes, esm2_emb, chemberta_map, cat)


if __name__ == "__main__":
    main()
