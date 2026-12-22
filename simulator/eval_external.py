"""Regime 4b: Zero-Shot External Cross-Consortium Generalization Evaluator.

Evaluates models trained STRICTLY on Sanger GDSC Combinations Original (GDSC_Comb_Original_fitted.csv)
zero-shot on two independent external multi-consortium combination screens:
1. Merck / O'Neil 2016 (22,737 triplets, 38 drugs x 36/39 DepMap-matched lines; Loewe synergy score).
2. AstraZeneca-Sanger DREAM (Menden et al., Nat Commun 2019; 3,210 rows across 79/79 DepMap-matched
   lines & 96 PubChem CIDs — including Capivasertib CID 25227436, NEVER seen in GDSC training!).

Reports overall & per-subgroup Spearman rho, Pearson r, Synergy AUROC/AUPRC, within-cell & within-pair
rank correlations, AND strictly unseen-drug subsets (pairs with >=1 drug never present in GDSC training).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from simulator.data import HarmonizedBundle, load_or_build_bundle

import os
_ROOT = Path(os.environ.get("CELLGEMMA_ROOT", str(Path(__file__).resolve().parents[1])))
EXT_DIR = _ROOT / "data_external" / "ext_replication"
OUT_DIR = Path(os.environ.get("CELLGEMMA_OUT", str(_ROOT / "results" / "phaseC")))
CKPT_DIR = OUT_DIR / "checkpoints"


def _strip_cell(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def _build_cell_lookup(bundle: HarmonizedBundle) -> Dict[str, int]:
    lut: Dict[str, int] = {}
    meta = bundle.cell_meta
    for i, row in meta.iterrows():
        for col in ("StrippedCellLineName", "CellLineName", "ModelID", "SangerModelID"):
            if col in meta.columns and pd.notna(row[col]):
                k = _strip_cell(row[col])
                if k and k not in lut:
                    lut[k] = int(i)
    return lut


def load_oneil_dataframe(bundle: HarmonizedBundle) -> pd.DataFrame:
    """Load Merck / O'Neil 2016 triplets matched to DepMap 24Q4 & harmonized drug catalog."""
    df_idx = pd.read_csv(EXT_DIR / "oneil_summary_idx.csv")
    df_drugs = pd.read_csv(EXT_DIR / "oneil_drugs.csv")
    df_cells = pd.read_csv(EXT_DIR / "oneil_cell_lines.csv")

    drug_id_to_name = dict(zip(df_drugs["id"], df_drugs["name"]))
    cell_id_to_name = dict(zip(df_cells["id"], df_cells["name"]))
    cell_lut = _build_cell_lookup(bundle)

    # Case-insensitive drug lookup
    d_lut = {k.lower(): v for k, v in bundle.drug_to_idx.items()}
    gdsc_drugs = set(bundle.gdsc_orig["anchor_idx"].unique()).union(set(bundle.gdsc_orig["lib_idx"].unique()))
    # Identify GDSC drug names by stripped lowercase to mark strictly unseen O'Neil drugs
    gdsc_names_lower = {bundle.drug_names[i].lower().replace("-", "") for i in gdsc_drugs}

    rows = []
    for r in df_idx.itertuples(index=False):
        da = str(drug_id_to_name.get(int(r.drug_row_idx), ""))
        db = str(drug_id_to_name.get(int(r.drug_col_idx), ""))
        cn = str(cell_id_to_name.get(int(r.cell_line_idx), ""))
        mi = cell_lut.get(_strip_cell(cn), -1)
        ia = d_lut.get(da.lower(), -1)
        ib = d_lut.get(db.lower(), -1)
        if mi < 0 or ia < 0 or ib < 0:
            continue
        # Check if drug targets exist in 458-node graph
        has_ta = float(bundle.drug_pic50[ia].sum()) > 0
        has_tb = float(bundle.drug_pic50[ib].sum()) > 0
        seen_a = (ia in gdsc_drugs) or (da.lower().replace("-", "") in gdsc_names_lower)
        seen_b = (ib in gdsc_drugs) or (db.lower().replace("-", "") in gdsc_names_lower)
        pair_key = " + ".join(sorted([da, db]))
        rows.append({
            "model_idx": mi,
            "cell_name": cn,
            "SIDM": bundle.model_ids[mi],
            "anchor_idx": ia,
            "lib_idx": ib,
            "drug_a": da,
            "drug_b": db,
            "PAIR_KEY": pair_key,
            "ANCHOR_CONC": 1.0,
            "LIBRARY_CONC": 1.0,
            "y_synergy": float(r.synergy_loewe),
            "y_bin_10": int(float(r.synergy_loewe) >= 10.0),
            "y_bin_20": int(float(r.synergy_loewe) >= 20.0),
            "both_have_targets": bool(has_ta and has_tb),
            "n_unseen_drugs": int((not seen_a) + (not seen_b)),
        })
    return pd.DataFrame(rows)


def load_az_dream_dataframe(bundle: HarmonizedBundle) -> pd.DataFrame:
    """Load AstraZeneca-Sanger DREAM synergy dataset matched to DepMap 24Q4 & harmonized drug catalog."""
    df_az = pd.read_csv(EXT_DIR / "original_synergy_data.csv", usecols=["Cell_Line", "CID_1", "CID_2", "SYNERGY_SCORE", "Tissue", "class"])
    cell_lut = _build_cell_lookup(bundle)
    d_lut = {k.lower(): v for k, v in bundle.drug_to_idx.items()}
    gdsc_drugs = set(bundle.gdsc_orig["anchor_idx"].unique()).union(set(bundle.gdsc_orig["lib_idx"].unique()))

    # Load catalog to map CID -> PubChem title & check GDSC overlap via ChEMBL/CID/name
    cat = json.load(open(_ROOT / "data_external" / "phaseC" / "drug_pharmacology_catalog.json"))
    gdsc_cids = {v.get("pubchem_cid") for k, v in cat.items() if "GDSC" in v.get("sources", []) and v.get("pubchem_cid")}

    def _cid_to_key(cid_str: str) -> Tuple[str, Optional[int]]:
        m = re.search(r"(\d+)", str(cid_str))
        if not m:
            return "", None
        num = int(m.group(1))
        return f"CID:{num}", num

    rows = []
    for r in df_az.itertuples(index=False):
        mi = cell_lut.get(_strip_cell(r.Cell_Line), -1)
        ka, na = _cid_to_key(r.CID_1)
        kb, nb = _cid_to_key(r.CID_2)
        ia = d_lut.get(ka.lower(), -1)
        ib = d_lut.get(kb.lower(), -1)
        if mi < 0 or ia < 0 or ib < 0:
            continue
        has_ta = float(bundle.drug_pic50[ia].sum()) > 0
        has_tb = float(bundle.drug_pic50[ib].sum()) > 0
        seen_a = (ia in gdsc_drugs) or (na in gdsc_cids)
        seen_b = (ib in gdsc_drugs) or (nb in gdsc_cids)
        ta = cat.get(ka, {}).get("pubchem_title") or ka
        tb = cat.get(kb, {}).get("pubchem_title") or kb
        rows.append({
            "model_idx": mi,
            "cell_name": str(r.Cell_Line),
            "SIDM": bundle.model_ids[mi],
            "anchor_idx": ia,
            "lib_idx": ib,
            "drug_a": ka,
            "drug_b": kb,
            "title_a": str(ta),
            "title_b": str(tb),
            "PAIR_KEY": " + ".join(sorted([ka, kb])),
            "ANCHOR_CONC": 1.0,
            "LIBRARY_CONC": 1.0,
            "y_synergy": float(r.SYNERGY_SCORE),
            "y_bin_10": int(float(r.SYNERGY_SCORE) >= 10.0),
            "y_bin_20": int(float(r.SYNERGY_SCORE) >= 20.0),
            "both_have_targets": bool(has_ta and has_tb),
            "n_unseen_drugs": int((not seen_a) + (not seen_b)),
            "is_capivasertib": bool(na == 25227436 or nb == 25227436),
        })
    return pd.DataFrame(rows)


def compute_external_metrics(df: pd.DataFrame, pred_col: str = "pred_delta_auc") -> Dict[str, float]:
    y = df["y_synergy"].to_numpy(dtype=np.float64)
    p = df[pred_col].to_numpy(dtype=np.float64)
    if len(y) < 10 or np.std(y) < 1e-8 or np.std(p) < 1e-8:
        return {"n": int(len(y)), "pearson_r": 0.0, "spearman_rho": 0.0, "auroc_20": 0.5, "auprc_20": 0.0}
    r, pr = stats.pearsonr(y, p)
    rho, prho = stats.spearmanr(y, p)

    # Top-10% and >=20 synergy AUROC/AUPRC
    q90 = np.quantile(y, 0.90)
    y_top10 = (y >= q90).astype(int)
    yb20 = df["y_bin_20"].to_numpy(dtype=int)
    auroc_top10 = float(roc_auc_score(y_top10, p)) if len(np.unique(y_top10)) > 1 else 0.5
    auprc_top10 = float(average_precision_score(y_top10, p)) if len(np.unique(y_top10)) > 1 else 0.0
    auroc_20 = float(roc_auc_score(yb20, p)) if len(np.unique(yb20)) > 1 else 0.5
    auprc_20 = float(average_precision_score(yb20, p)) if len(np.unique(yb20)) > 1 else 0.0

    # Within-cell Spearman
    wc_list = []
    for _, g in df.groupby("SIDM"):
        if len(g) >= 10 and g["y_synergy"].std() > 1e-6 and g[pred_col].std() > 1e-6:
            wc_list.append(float(stats.spearmanr(g["y_synergy"], g[pred_col])[0]))
    wp_list = []
    for _, g in df.groupby("PAIR_KEY"):
        if len(g) >= 8 and g["y_synergy"].std() > 1e-6 and g[pred_col].std() > 1e-6:
            wp_list.append(float(stats.spearmanr(g["y_synergy"], g[pred_col])[0]))

    return {
        "n": int(len(y)),
        "pearson_r": float(r),
        "pearson_p": float(pr),
        "spearman_rho": float(rho),
        "spearman_p": float(prho),
        "auroc_top10": auroc_top10,
        "auprc_top10": auprc_top10,
        "auroc_20": auroc_20,
        "auprc_20": auprc_20,
        "within_cell_spearman": float(np.mean(wc_list)) if wc_list else 0.0,
        "within_pair_spearman": float(np.mean(wp_list)) if wp_list else 0.0,
    }


def load_production_ensemble(
    bundle: HarmonizedBundle,
    seeds: List[int] = [42, 43, 44, 45, 46],
    tag: str = "causalsim_v7",
):
    import torch
    from simulator.model import CausalSignalingSimulator

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models, X_list, C_list, R_list, P_list = [], [], [], [], []
    for sd in seeds:
        ckpt_path = CKPT_DIR / f"{tag}_seed{sd}.pt"
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = CausalSignalingSimulator(
            blob["sim_cfg"],
            torch.tensor(bundle.graph.adj_act, dtype=torch.float32),
            torch.tensor(bundle.graph.adj_inh, dtype=torch.float32),
            torch.tensor(bundle.node_driver_role, dtype=torch.float32),
            bundle.graph.pro_survival_idx,
            bundle.graph.pro_death_idx,
        ).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        models.append(model)
        X_list.append(blob["X_std"])
        C_list.append(blob["C_pca"])
        R_list.append(blob.get("R_pca", None))
        P_list.append(blob["pca_state"])
    return models, X_list, C_list, R_list, P_list


def evaluate_external_consortia(tag: str = "causalsim_v7", seeds: List[int] = [42, 43, 44, 45, 46]) -> Dict[str, object]:
    from simulator.train import predict_dataframe

    bundle = load_or_build_bundle()
    models, X_list, C_list, R_list, _ = load_production_ensemble(bundle, seeds=seeds, tag=tag)

    df_oneil = load_oneil_dataframe(bundle)
    df_az = load_az_dream_dataframe(bundle)
    print(f"Loaded O'Neil 2016: {len(df_oneil):,} rows ({df_oneil['both_have_targets'].sum():,} both targeted)")
    print(f"Loaded AZ-DREAM:    {len(df_az):,} rows ({df_az['both_have_targets'].sum():,} both targeted, {df_az['is_capivasertib'].sum():,} Capivasertib)")

    results: Dict[str, object] = {}
    for name, df_ext in [("oneil_2016", df_oneil), ("az_dream", df_az)]:
        # Multi-concentration average (0.3, 1.0, 3.0 uM) to match full synergy matrix AUC!
        preds_all = []
        for c_val in (0.3, 1.0, 3.0):
            df_c = df_ext.copy()
            df_c["ANCHOR_CONC"] = c_val
            df_c["LIBRARY_CONC"] = c_val
            seed_preds = [
                predict_dataframe(m, bundle, X_s, df_c, C_cell_pca=C_p, R_rppa_pca=R_p)["delta_auc"]
                for m, X_s, C_p, R_p in zip(models, X_list, C_list, R_list)
            ]
            preds_all.append(np.mean(seed_preds, axis=0))
        df_ext = df_ext.copy()
        df_ext["pred_delta_auc"] = np.mean(preds_all, axis=0)
        df_ext["pred_std"] = np.std(preds_all, axis=0)

        res_sub: Dict[str, object] = {
            "all_rows": compute_external_metrics(df_ext),
            "both_targeted": compute_external_metrics(df_ext[df_ext["both_have_targets"]]),
            "strictly_unseen_drug_pairs": compute_external_metrics(
                df_ext[df_ext["both_have_targets"] & (df_ext["n_unseen_drugs"] >= 1)]
            ),
        }
        if name == "az_dream":
            capi = df_ext[df_ext["is_capivasertib"] & df_ext["both_have_targets"]]
            res_sub["capivasertib_zero_shot"] = compute_external_metrics(capi)
            # Check top predicted Capivasertib combos in AZ-DREAM
            top_capi = (
                capi.groupby(["title_a", "title_b"], as_index=False)
                .agg(n=("y_synergy", "size"), obs_syn_mean=("y_synergy", "mean"), pred_dauc_mean=("pred_delta_auc", "mean"))
                .sort_values("pred_dauc_mean", ascending=False)
                .head(10)
            )
            res_sub["capivasertib_top_predicted_combos"] = top_capi.to_dict(orient="records")

        results[name] = res_sub
        df_ext.to_parquet(OUT_DIR / "preds" / f"{tag}_R4b_{name}.parquet", index=False)
        m_t = res_sub["both_targeted"]
        m_u = res_sub["strictly_unseen_drug_pairs"]
        print(
            f"  ==> [{tag} R4b {name}] targeted (n={m_t['n']:,}): rho={m_t['spearman_rho']:.4f} "
            f"r={m_t['pearson_r']:.4f} AUROC20={m_t['auroc_20']:.4f} wCell_rho={m_t['within_cell_spearman']:.4f} | "
            f"unseen_drug (n={m_u['n']:,}): rho={m_u['spearman_rho']:.4f} AUROC20={m_u['auroc_20']:.4f}"
        )

    out_path = OUT_DIR / f"{tag}_R4b_external_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved external cross-consortium transfer audit -> {out_path}")
    return results


if __name__ == "__main__":
    evaluate_external_consortia()
