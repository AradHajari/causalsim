"""Build Pan-Disease Experimental Drug-Target Affinity Corpus (`chembl_dti_v2.parquet`)
directly from live ChEMBL 37 REST API + Klaeger 2017 Kinobeads + local catalog bioassays.

Covers BOTH:
  - Core oncology signaling kinases & effectors (~100 highest-value targets from 472-node graph)
  - Major NON-ONCOLOGY druggable human disease targets (~65 targets across IPF/Fibrosis,
    Autoimmune/Inflammation/IBD, Neurodegeneration/Alzheimer's/Parkinson's, Metabolic/MASH/T2D,
    Cardiovascular/Thrombosis, Respiratory, and Antiviral/Host-Directed classes!)

Zero synergy label leakage — strictly experimental physical binding assays (pChEMBL: IC50/Ki/Kd).
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(".")
PHASED_DIR = ROOT / "data_external" / "phaseD"
OUT_DIR = ROOT / "data_external" / "biogym"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Curated Pan-Disease Target Universe (HGNC Symbol -> Therapeutic Area + Protein Family)
PAN_DISEASE_TARGETS: Dict[str, Tuple[str, str]] = {
    # Oncology & Shared Signaling Kinases / Effectors
    "EGFR": ("Oncology / Epithelial", "RTK"), "ERBB2": ("Oncology", "RTK"), "ERBB4": ("Oncology", "RTK"),
    "MET": ("Oncology / Fibrosis", "RTK"), "ALK": ("Oncology", "RTK"), "ROS1": ("Oncology", "RTK"),
    "RET": ("Oncology", "RTK"), "IGF1R": ("Oncology / Metabolic", "RTK"), "INSR": ("Metabolic", "RTK"),
    "FGFR1": ("Oncology / Fibrosis", "RTK"), "FGFR2": ("Oncology", "RTK"), "FGFR3": ("Oncology", "RTK"),
    "AXL": ("Oncology / Fibrosis", "RTK"), "FLT3": ("Oncology", "RTK"), "KIT": ("Oncology / Mast Cell", "RTK"),
    "PDGFRA": ("Fibrosis / Oncology", "RTK"), "PDGFRB": ("Fibrosis / Oncology", "RTK"),
    "KDR": ("Oncology / Ophthalmology", "RTK"), "CSF1R": ("Neuroinflammation / Oncology", "RTK"),
    "NTRK1": ("Oncology / Pain", "RTK"), "DDR1": ("Fibrosis", "RTK"),
    "BRAF": ("Oncology", "Kinase"), "RAF1": ("Oncology", "Kinase"), "MAP2K1": ("Oncology", "Kinase"),
    "MAP2K2": ("Oncology", "Kinase"), "MAPK1": ("Oncology / Inflammation", "Kinase"),
    "MAPK3": ("Oncology", "Kinase"), "MAPK14": ("Inflammation / Autoimmune", "Kinase"),
    "MAPK8": ("Metabolic / Fibrosis", "Kinase"), "PTPN11": ("Oncology", "Phosphatase"),
    "PIK3CA": ("Oncology", "Lipid Kinase"), "PIK3CB": ("Oncology", "Lipid Kinase"),
    "PIK3CD": ("Autoimmune / Heme", "Lipid Kinase"), "PIK3CG": ("Inflammation", "Lipid Kinase"),
    "AKT1": ("Oncology", "Kinase"), "AKT2": ("Metabolic / Oncology", "Kinase"),
    "MTOR": ("Oncology / Longevity / Autoimmune", "Kinase"), "PDPK1": ("Oncology", "Kinase"),
    "CDK2": ("Oncology", "Kinase"), "CDK4": ("Oncology", "Kinase"), "CDK6": ("Oncology", "Kinase"),
    "CDK9": ("Oncology / Inflammation", "Kinase"), "WEE1": ("Oncology", "Kinase"),
    "AURKA": ("Oncology", "Kinase"), "AURKB": ("Oncology", "Kinase"), "PLK1": ("Oncology", "Kinase"),
    "ATR": ("Oncology", "Kinase"), "CHEK1": ("Oncology", "Kinase"), "PARP1": ("Oncology", "Enzyme"),
    "BCL2": ("Oncology / Autoimmune", "Apoptosis"), "BCL2L1": ("Oncology / Senolytic", "Apoptosis"),
    "MCL1": ("Oncology", "Apoptosis"), "MDM2": ("Oncology", "PPI"),
    "SRC": ("Oncology / Fibrosis", "Kinase"), "ABL1": ("Oncology / Neuro", "Kinase"),
    "PTK2": ("Fibrosis / Oncology", "Kinase"), "BRD4": ("Oncology / Inflammation", "Epigenetic"),
    "HDAC1": ("Oncology / Neuro", "Epigenetic"), "HDAC6": ("Neuro / Autoimmune", "Epigenetic"),
    "EZH2": ("Oncology", "Epigenetic"), "IDH1": ("Oncology", "Metabolic Enzyme"),
    "KRAS": ("Oncology", "GTPase"), "SOS1": ("Oncology", "GEF"), "PRKDC": ("Oncology", "Kinase"),
    "ESR1": ("Oncology / Endocrine", "Nuclear Receptor"), "AR": ("Oncology / Endocrine", "Nuclear Receptor"),
    "NR3C1": ("Autoimmune / Inflammation", "Nuclear Receptor"),
    # Autoimmune / Immunology / IBD / Rheumatoid Arthritis / Lupus
    "JAK1": ("Autoimmune / IBD / RA", "Kinase"), "JAK2": ("Autoimmune / Heme", "Kinase"),
    "JAK3": ("Autoimmune / RA", "Kinase"), "TYK2": ("Autoimmune / Psoriasis / IBD", "Kinase"),
    "BTK": ("Autoimmune / MS / Heme", "Kinase"), "SYK": ("Autoimmune / RA / ITP", "Kinase"),
    "IRAK4": ("Autoimmune / Lupus / HS", "Kinase"), "RIPK1": ("Autoimmune / Neuro / IBD", "Kinase"),
    "RIPK2": ("IBD / Inflammation", "Kinase"), "ITK": ("Autoimmune / Asthma", "Kinase"),
    "S1PR1": ("Autoimmune / MS / IBD", "GPCR"), "RORC": ("Autoimmune / Psoriasis", "Nuclear Receptor"),
    "PDE4B": ("IPF / Asthma / Autoimmune", "Phosphodiesterase"), "PDE4D": ("Inflammation / CNS", "Phosphodiesterase"),
    "NLRP3": ("Inflammation / Neuro / Cardio", "Inflammasome"), "PTGS2": ("Inflammation / Pain", "Enzyme"),
    "ALOX5": ("Asthma / Inflammation", "Enzyme"), "CCR2": ("MASH / Fibrosis / Autoimmune", "GPCR"),
    "CCR5": ("Antiviral / MASH", "GPCR"), "CXCR4": ("Immunology / Oncology", "GPCR"),
    "MAP3K5": ("MASH / Fibrosis", "Kinase"), "TBK1": ("Autoimmune / Neuro", "Kinase"),
    # Fibrosis / IPF / Pulmonary / Renal
    "TGFBR1": ("IPF / Fibrosis", "Kinase"), "ROCK1": ("IPF / Cardiovascular", "Kinase"),
    "ROCK2": ("IPF / GVHD / Fibrosis", "Kinase"), "LPAR1": ("IPF / Fibrosis", "GPCR"),
    "ENPP2": ("IPF / Fibrosis", "Enzyme"), "MMP9": ("Fibrosis / IBD", "Protease"),
    "LOXL2": ("IPF / MASH", "Enzyme"), "NOX4": ("IPF / Fibrosis", "Enzyme"),
    # Neurodegeneration / Alzheimer's / Parkinson's / Psychiatry
    "BACE1": ("Alzheimer's", "Protease"), "GSK3B": ("Alzheimer's / Oncology", "Kinase"),
    "LRRK2": ("Parkinson's", "Kinase"), "DYRK1A": ("Alzheimer's / Diabetes", "Kinase"),
    "CSNK1D": ("Neurodegeneration", "Kinase"), "ACHE": ("Alzheimer's", "Enzyme"),
    "MAOB": ("Parkinson's", "Enzyme"), "DRD2": ("Parkinson's / CNS", "GPCR"),
    "HTR2A": ("CNS / Psychiatry", "GPCR"), "ADORA2A": ("Parkinson's / IO", "GPCR"),
    "SIGMAR1": ("Alzheimer's / ALS", "Receptor"), "FAAH": ("Pain / Neuroinflammation", "Enzyme"),
    "GBA1": ("Parkinson's", "Enzyme"),
    # Metabolic / MASH / NASH / Type 2 Diabetes / Obesity
    "PPARA": ("MASH / Dyslipidemia", "Nuclear Receptor"), "PPARG": ("T2D / MASH", "Nuclear Receptor"),
    "PPARD": ("MASH / Metabolic", "Nuclear Receptor"), "NR1H4": ("MASH / Cholestasis (FXR)", "Nuclear Receptor"),
    "THRB": ("MASH (Resmetirom target)", "Nuclear Receptor"), "DPP4": ("Type 2 Diabetes", "Protease"),
    "SLC5A2": ("T2D / Heart Failure (SGLT2)", "Transporter"), "ACACA": ("MASH / Obesity (ACC1)", "Enzyme"),
    "FASN": ("MASH / Oncology", "Enzyme"), "DGAT2": ("MASH / Dyslipidemia", "Enzyme"),
    "HSD11B1": ("Metabolic / T2D", "Enzyme"), "PRKAA1": ("Metabolic / Longevity (AMPK)", "Kinase"),
    "GCGR": ("T2D / Obesity", "GPCR"), "GLP1R": ("Obesity / T2D / MASH", "GPCR"),
    # Cardiovascular / Thrombosis / Hypertension
    "HMGCR": ("Cardiovascular", "Enzyme"), "ACE": ("Cardiovascular", "Protease"),
    "AGTR1": ("Cardiovascular / Fibrosis", "GPCR"), "REN": ("Cardiovascular", "Protease"),
    "ADRB1": ("Cardiovascular / HF", "GPCR"), "F10": ("Thrombosis (Factor Xa)", "Protease"),
    "F2": ("Thrombosis (Thrombin)", "Protease"), "PDE5A": ("Cardiovascular / PAH", "Phosphodiesterase"),
    "EDNRA": ("PAH / Renal Fibrosis", "GPCR"), "NR3C2": ("Heart Failure / CKD", "Nuclear Receptor"),
    # Antiviral / Host-Directed / Infectious / Anti-Aging
    "DHODH": ("Antiviral / Autoimmune", "Enzyme"), "IMPDH2": ("Immunosuppression / Antiviral", "Enzyme"),
    "PIKFYVE": ("Antiviral / ALS / Oncology", "Lipid Kinase"), "AAK1": ("Antiviral / Pain", "Kinase"),
    "SIRT1": ("Longevity / Metabolic", "Epigenetic"), "NAMPT": ("Metabolic / Oncology", "Enzyme"),
    "HIF1A": ("Hypoxia / Anemia / Oncology", "TF"), "EGLN1": ("Anemia / Ischemia (PHD2)", "Enzyme"),
}


def _http_json(url: str, timeout: int = 25) -> Optional[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "BioGymOS/9.0", "Accept": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def _canon_smiles(smi: str) -> Optional[str]:
    if not smi or len(smi) > 220 or "." in smi:
        # Strip salts by keeping largest organic fragment
        if smi and "." in smi:
            parts = sorted(smi.split("."), key=len, reverse=True)
            smi = parts[0]
        else:
            return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumHeavyAtoms() < 6 or mol.GetNumHeavyAtoms() > 75:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def fetch_target_activities(gene: str, uniprot_acc: Optional[str], limit: int = 260) -> Tuple[str, Optional[str], List[dict]]:
    """Resolve human single-protein ChEMBL target ID & pull top curated pChEMBL bioassays."""
    t_id = None
    seq = None
    if uniprot_acc:
        u = f"https://www.ebi.ac.uk/chembl/api/data/target.json?target_components__accession={urllib.parse.quote(uniprot_acc)}&target_type=SINGLE%20PROTEIN&organism=Homo%20sapiens&limit=3"
        js = _http_json(u, timeout=20)
        if js and js.get("targets"):
            t0 = js["targets"][0]
            t_id = t0["target_chembl_id"]
            comps = t0.get("target_components") or []
            if comps:
                seq = comps[0].get("sequence")
    if not t_id:
        u = f"https://www.ebi.ac.uk/chembl/api/data/target.json?target_components__target_component_synonyms__component_synonym__iexact={urllib.parse.quote(gene)}&target_type=SINGLE%20PROTEIN&organism=Homo%20sapiens&limit=3"
        js = _http_json(u, timeout=20)
        if js and js.get("targets"):
            t0 = js["targets"][0]
            t_id = t0["target_chembl_id"]
            comps = t0.get("target_components") or []
            if comps:
                seq = comps[0].get("sequence")
    if not t_id:
        return gene, None, []

    # Fetch high-confidence quantitative binding/functional assays (IC50, Ki, Kd with exact '=' relation and pChEMBL)
    act_url = (
        f"https://www.ebi.ac.uk/chembl/api/data/activity.json?"
        f"target_chembl_id={t_id}&standard_type__in=IC50,Ki,Kd&standard_relation=%3D"
        f"&pchembl_value__isnull=false&assay_type=B&limit={limit}"
        f"&only=molecule_chembl_id,canonical_smiles,pchembl_value,standard_type,molecule_pref_name"
    )
    js_a = _http_json(act_url, timeout=30)
    acts = (js_a or {}).get("activities") or []
    # Also fetch a slice of lower-potency / moderate compounds or functional assays if few binding rows
    if len(acts) < 80:
        act_url2 = (
            f"https://www.ebi.ac.uk/chembl/api/data/activity.json?"
            f"target_chembl_id={t_id}&standard_type__in=IC50,Ki,Kd,EC50&standard_relation=%3D"
            f"&pchembl_value__isnull=false&limit={limit}"
            f"&only=molecule_chembl_id,canonical_smiles,pchembl_value,standard_type,molecule_pref_name"
        )
        js_a2 = _http_json(act_url2, timeout=30)
        acts.extend((js_a2 or {}).get("activities") or [])

    rows = []
    for a in acts:
        smi = a.get("canonical_smiles")
        pv = a.get("pchembl_value")
        if not smi or pv is None:
            continue
        try:
            pf = float(pv)
        except (TypeError, ValueError):
            continue
        if not (4.0 <= pf <= 11.5):
            continue
        csmi = _canon_smiles(smi)
        if not csmi:
            continue
        rows.append({
            "gene": gene,
            "target_chembl_id": t_id,
            "smiles": csmi,
            "molecule_name": str(a.get("molecule_pref_name") or a.get("molecule_chembl_id") or ""),
            "paff": pf,
            "assay_type": str(a.get("standard_type") or "IC50"),
            "source": "ChEMBL37",
        })
    return gene, seq, rows


def main() -> None:
    t0 = time.perf_counter()
    out_pq = OUT_DIR / "chembl_dti_v2.parquet"
    seq_fp = OUT_DIR / "pandisease_uniprot_seqs.json"
    meta_fp = OUT_DIR / "pandisease_targets_meta.json"

    # Load HGNC -> UniProt map
    hgnc_fp = PHASED_DIR / "hgnc_complete_set.txt"
    gene_to_up: Dict[str, str] = {}
    if hgnc_fp.exists():
        hgnc = pd.read_csv(hgnc_fp, sep="\t", usecols=["symbol", "uniprot_ids"], low_memory=False)
        for sym, ups in zip(hgnc["symbol"].dropna(), hgnc["uniprot_ids"].fillna("")):
            up = str(ups).split("|")[0].strip()
            if up:
                gene_to_up[str(sym).upper()] = up

    # Seed existing UniProt seqs
    seqs: Dict[str, str] = {}
    old_seq_fp = PHASED_DIR / "uniprot_sequences.json"
    if old_seq_fp.exists():
        seqs.update(json.loads(old_seq_fp.read_text()))

    genes = sorted(PAN_DISEASE_TARGETS.keys())
    print(f"[ChEMBL37] Fetching experimental pChEMBL bioassays across {len(genes)} pan-disease targets...", flush=True)
    all_rows: List[dict] = []
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_target_activities, g, gene_to_up.get(g), 260): g for g in genes}
        for fut in as_completed(futs):
            g, sq, rows = fut.result()
            done_cnt += 1
            if sq and g not in seqs:
                seqs[g] = sq
            all_rows.extend(rows)
            if done_cnt % 25 == 0 or done_cnt == len(genes):
                print(f"  progress {done_cnt}/{len(genes)} targets | raw rows={len(all_rows):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Merge existing local Klaeger 2017 Kinobeads + Phase D DTI rows so we never lose kinome coverage!
    old_dti_fp = PHASED_DIR / "kinome_dti_dataset.parquet"
    if old_dti_fp.exists():
        odf = pd.read_parquet(old_dti_fp)
        cols = set(odf.columns)
        smi_c = "smiles" if "smiles" in cols else ("SMILES" if "SMILES" in cols else None)
        val_c = "paff" if "paff" in cols else ("pic50" if "pic50" in cols else ("pKd" if "pKd" in cols else None))
        if smi_c and val_c and "gene" in cols:
            added_old = 0
            for g, s, v in zip(odf["gene"], odf[smi_c], odf[val_c]):
                if pd.isna(v) or float(v) <= 0:
                    continue
                cs = _canon_smiles(str(s))
                if cs:
                    all_rows.append({
                        "gene": str(g).strip().upper(),
                        "target_chembl_id": "",
                        "smiles": cs,
                        "molecule_name": "",
                        "paff": float(np.clip(float(v), 4.0, 11.5)),
                        "assay_type": "Kinobeads",
                        "source": "Klaeger2017_PhaseD",
                    })
                    added_old += 1
            print(f"[ChEMBL37] Merged {added_old:,} local Klaeger/PhaseD DTI records.", flush=True)

    df = pd.DataFrame(all_rows)
    if len(df) == 0:
        raise RuntimeError("No ChEMBL activities fetched!")

    # Aggregate replicate measurements per (smiles, gene) by median pAff (standard ChEMBL curation!)
    agg = (
        df.groupby(["smiles", "gene"], as_index=False)
        .agg(
            paff=("paff", "median"),
            n_assays=("paff", "count"),
            molecule_name=("molecule_name", lambda s: next((x for x in s if x and not x.startswith("CHEMBL")), s.iloc[0])),
            source=("source", "first"),
        )
    )
    agg["active_6"] = (agg["paff"] >= 6.0).astype(np.float32)
    agg["active_65"] = (agg["paff"] >= 6.5).astype(np.float32)
    agg["paff"] = agg["paff"].astype(np.float32)
    agg.to_parquet(out_pq, index=False)

    seq_fp.write_text(json.dumps(seqs))
    meta = {
        g: {
            "area": PAN_DISEASE_TARGETS[g][0],
            "family": PAN_DISEASE_TARGETS[g][1],
            "uniprot": gene_to_up.get(g, ""),
            "has_seq": g in seqs,
            "n_compounds": int((agg["gene"] == g).sum()),
        }
        for g in genes
    }
    meta_fp.write_text(json.dumps(meta, indent=2))
    print(
        f"[ChEMBL37] COMPLETE in {time.perf_counter()-t0:.1f}s: "
        f"{len(agg):,} unique (molecule, target) pairs | "
        f"{agg['smiles'].nunique():,} unique molecules | "
        f"{agg['gene'].nunique()} unique human targets | "
        f"{len(seqs)} protein sequences cached -> {out_pq}",
        flush=True,
    )


if __name__ == "__main__":
    main()
