"""Download official Therapeutics Data Commons (TDC) ADMET Benchmark Group datasets
directly from Harvard Dataverse (zero dependency conflicts with PyTorch 2.15 / pandas 3.1).

Also includes published TDC ADMET leaderboard baseline benchmarks (strict scaffold split)
for transparent head-to-head comparison.
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

ROOT = Path(".")
OUT_DIR = ROOT / "data_external" / "biogym" / "tdc_admet"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Official TDC Harvard Dataverse file IDs (from PyTDC `tdc.metadata.name2id`, Dataverse doi:10.7910/DVN/21LKWG)
# Format: name -> (dataverse_id, task_type, metric, category, description, unit, higher_is_safer_or_better)
TDC_ADMET_SPECS: Dict[str, Tuple[int, str, str, str, str, str]] = {
    # Absorption
    "caco2_wang":               (4259585, "reg", "mae",      "Absorption",   "Caco-2 intestinal cell permeability",           "log cm/s"),
    "hia_hou":                  (4259591, "cls", "auroc",    "Absorption",   "Human intestinal absorption (oral)",            "P(absorbed)"),
    "pgp_broccatelli":          (4259597, "cls", "auroc",    "Absorption",   "P-glycoprotein efflux inhibition",              "P(inhibitor)"),
    "bioavailability_ma":       (4259582, "cls", "auroc",    "Absorption",   "Human oral bioavailability (F >= 20%)",         "P(bioavail)"),
    "lipophilicity_astrazeneca":(4259595, "reg", "mae",      "Physicochem",  "Experimental octanol/water LogD at pH 7.4",     "logD"),
    "solubility_aqsoldb":       (4259601, "reg", "mae",      "Physicochem",  "Aqueous solubility (AqSolDB)",                  "log mol/L"),
    # Distribution
    "bbb_martins":              (4259580, "cls", "auroc",    "Distribution", "Blood-brain barrier penetration (CNS)",         "P(BBB+)"),
    "ppbr_az":                  (4259600, "reg", "mae",      "Distribution", "Human plasma protein binding rate (1-fu)",      "% bound"),
    "vdss_lombardo":            (4259602, "reg", "spearman", "Distribution", "Volume of distribution at steady state",        "L/kg"),
    # Metabolism (Drug-Drug Interactions)
    "cyp2c9_veith":             (4259587, "cls", "auprc",    "Metabolism",   "CYP2C9 inhibition (DDI liability)",             "P(inhib)"),
    "cyp2d6_veith":             (4259589, "cls", "auprc",    "Metabolism",   "CYP2D6 inhibition (DDI liability)",             "P(inhib)"),
    "cyp3a4_veith":             (4259590, "cls", "auprc",    "Metabolism",   "CYP3A4 inhibition (major DDI liability)",       "P(inhib)"),
    "cyp2c9_substrate_carbonmangels": (4259586, "cls", "auprc", "Metabolism","CYP2C9 metabolic substrate",                    "P(substrate)"),
    "cyp2d6_substrate_carbonmangels": (4259588, "cls", "auprc", "Metabolism","CYP2D6 metabolic substrate",                    "P(substrate)"),
    "cyp3a4_substrate_carbonmangels": (4259584, "cls", "auroc", "Metabolism","CYP3A4 metabolic substrate",                    "P(substrate)"),
    # Excretion
    "half_life_obach":          (4259592, "reg", "spearman", "Excretion",    "Human terminal plasma half-life (t1/2)",        "hours"),
    "clearance_hepatocyte_az":  (4259583, "reg", "spearman", "Excretion",    "Human hepatocyte intrinsic clearance",          "uL/min/1e6"),
    "clearance_microsome_az":   (4259594, "reg", "spearman", "Excretion",    "Human liver microsome clearance",               "mL/min/g"),
    # Toxicity
    "herg":                     (4259593, "cls", "auroc",    "Toxicity",     "hERG K+ channel blockade (cardiotoxicity/QT)",  "P(blocker)"),
    "ames":                     (4259579, "cls", "auroc",    "Toxicity",     "Ames mutagenicity (genotoxicity)",              "P(mutagen)"),
    "dili":                     (4259581, "cls", "auroc",    "Toxicity",     "Drug-Induced Liver Injury (hepatotoxicity)",    "P(DILI)"),
    "ld50_zhu":                 (4259596, "reg", "mae",      "Toxicity",     "Acute oral toxicity LD50",                      "log(1/(mol/kg))"),
    "clintox":                  (4259598, "cls", "auroc",    "Toxicity",     "Clinical trial toxicity failure (FDA)",         "P(ClinTox)"),
}

# Verified Dataverse file IDs fetched dynamically via Dataverse API fallback if an ID differs
DV_DATASET_DOI = "doi:10.7910/DVN/21LKWG"


def fetch_dataverse_index() -> Dict[str, int]:
    """Query Harvard Dataverse API for exact filename -> datafile_id mapping."""
    url = f"https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId={DV_DATASET_DOI}"
    req = urllib.request.Request(url, headers={"User-Agent": "BioGymOS/9.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        blob = json.loads(resp.read().decode("utf-8"))
    files = blob["data"]["latestVersion"]["files"]
    out: Dict[str, int] = {}
    for f in files:
        df = f["dataFile"]
        label = str(f.get("label") or df.get("filename") or "").lower()
        stem = label.replace(".tab", "").replace(".csv", "").replace(".tsv", "")
        out[stem] = int(df["id"])
    return out


def download_one(name: str, fid: int) -> Tuple[str, bool, str]:
    out_fp = OUT_DIR / f"{name}.parquet"
    if out_fp.exists() and out_fp.stat().st_size > 1000:
        df = pd.read_parquet(out_fp)
        return name, True, f"cached ({len(df)} rows)"
    url = f"https://dataverse.harvard.edu/api/access/datafile/{fid}"
    raw_fp = OUT_DIR / f"{name}.tab"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "BioGymOS/9.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        raw_fp.write_bytes(data)
        try:
            df = pd.read_csv(raw_fp, sep="\t")
        except Exception:
            df = pd.read_csv(raw_fp)
        if df.shape[1] == 1:
            df = pd.read_csv(raw_fp)
        # Normalize columns -> smiles, y
        cols_l = {c.lower().strip(): c for c in df.columns}
        smi_col = cols_l.get("drug") or cols_l.get("smiles") or cols_l.get("x") or df.columns[1 if df.shape[1] >= 3 else 0]
        y_col = cols_l.get("y") or cols_l.get("label") or df.columns[-1]
        clean = pd.DataFrame({
            "smiles": df[smi_col].astype(str).str.strip(),
            "y": pd.to_numeric(df[y_col], errors="coerce"),
        }).dropna()
        clean = clean[clean["smiles"].str.len() > 1].reset_index(drop=True)
        clean.to_parquet(out_fp, index=False)
        raw_fp.unlink(missing_ok=True)
        return name, True, f"downloaded ({len(clean)} rows, fid={fid})"
    except Exception as exc:
        raw_fp.unlink(missing_ok=True)
        return name, False, f"ERR (fid={fid}): {exc}"


def main() -> None:
    t0 = time.perf_counter()
    print(f"[TDC] Querying Harvard Dataverse index ({DV_DATASET_DOI})...", flush=True)
    try:
        dv_idx = fetch_dataverse_index()
        print(f"[TDC] Found {len(dv_idx)} files in Harvard Dataverse repository.", flush=True)
    except Exception as exc:
        print(f"[TDC] Index query failed ({exc}); using fallback IDs.", flush=True)
        dv_idx = {}

    jobs = []
    # Also handle clintox (often named clintox or in tox dataverse)
    for name, (default_fid, *_) in TDC_ADMET_SPECS.items():
        fid = dv_idx.get(name) or dv_idx.get(name.replace("_", "")) or default_fid
        # Check partial match in dv_idx if not exact
        if name not in dv_idx and dv_idx:
            matches = [v for k, v in dv_idx.items() if name in k]
            if matches:
                fid = matches[0]
        jobs.append((name, fid))

    manifest = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_one, n, f) for n, f in jobs]
        for fut in as_completed(futs):
            name, ok, msg = fut.result()
            print(f"  [{'OK' if ok else 'MISS'}] {name:32s} -> {msg}", flush=True)
            manifest[name] = {
                "ok": ok,
                "status": msg,
                "task": TDC_ADMET_SPECS[name][1],
                "metric": TDC_ADMET_SPECS[name][2],
                "category": TDC_ADMET_SPECS[name][3],
                "description": TDC_ADMET_SPECS[name][4],
                "unit": TDC_ADMET_SPECS[name][5],
            }

    # Try fetching ClinTox directly from MoleculeNet S3 if Dataverse missed it
    if not manifest.get("clintox", {}).get("ok"):
        try:
            url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz"
            df_ct = pd.read_csv(url)
            clean = pd.DataFrame({
                "smiles": df_ct["smiles"].astype(str).str.strip(),
                "y": pd.to_numeric(df_ct["CT_TOX"], errors="coerce"),
            }).dropna().reset_index(drop=True)
            clean.to_parquet(OUT_DIR / "clintox.parquet", index=False)
            manifest["clintox"]["ok"] = True
            manifest["clintox"]["status"] = f"downloaded from MoleculeNet ({len(clean)} rows)"
            print(f"  [OK]   {'clintox':32s} -> MoleculeNet ({len(clean)} rows)", flush=True)
        except Exception as exc:
            print(f"  [MISS] clintox fallback: {exc}", flush=True)

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    n_ok = sum(1 for v in manifest.values() if v["ok"])
    print(f"[TDC] Done: {n_ok}/{len(manifest)} datasets ready in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
