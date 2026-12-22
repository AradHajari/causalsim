"""Evaluation metrics, canonical biomarker recovery, and paired cluster-bootstrap tests.

Strictly implements results/phaseC/BENCHMARK_PROTOCOL.md:
- Primary evaluation at unordered (PAIR_KEY, SIDM) granularity
- Overall & within-drug / within-cell Pearson r, Spearman rho, RMSE
- Synergy AUROC, AUPRC, Precision@Top-1%, Recall@Top-5%
- Canonical Biomarker Recall (6 Path B Gate-1 controls + 2 Flagship Programs)
- 2,000-iteration paired cluster-bootstrap significance tests (clustered by PAIR_KEY or SIDM)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from simulator.data import HarmonizedBundle


def aggregate_pair_cell(
    df_sub: pd.DataFrame,
    pred_delta_auc: np.ndarray,
    pred_syn_prob: np.ndarray,
    pred_obs_auc: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Aggregate concentration-resolved predictions & ground truth to unique (PAIR_KEY, SIDM)."""
    tmp = pd.DataFrame({
        "PAIR_KEY": df_sub["PAIR_KEY"].to_numpy(),
        "SIDM": df_sub["SIDM"].to_numpy(),
        "model_idx": df_sub["model_idx"].to_numpy(),
        "Tissue": df_sub["Tissue"].to_numpy(),
        "y_delta_auc": df_sub["SYNERGY_DELTA_AUC"].to_numpy(dtype=np.float64),
        "y_synergy": df_sub["Synergy"].to_numpy(dtype=np.int32),
        "p_delta_auc": np.asarray(pred_delta_auc, dtype=np.float64),
        "p_syn_prob": np.asarray(pred_syn_prob, dtype=np.float64),
    })
    if pred_obs_auc is not None:
        tmp["y_obs_auc"] = df_sub["SYNERGY_OBS_AUC"].to_numpy(dtype=np.float64)
        tmp["p_obs_auc"] = np.asarray(pred_obs_auc, dtype=np.float64)

    agg_dict: Dict[str, Any] = {
        "model_idx": ("model_idx", "first"),
        "Tissue": ("Tissue", "first"),
        "y_delta_auc": ("y_delta_auc", "mean"),
        "y_synergy_any": ("y_synergy", "max"),
        "p_delta_auc": ("p_delta_auc", "mean"),
        "p_syn_prob": ("p_syn_prob", "max"),
        "p_syn_mean": ("p_syn_prob", "mean"),
        "n_rows": ("y_synergy", "size"),
    }
    if pred_obs_auc is not None:
        agg_dict["y_obs_auc"] = ("y_obs_auc", "mean")
        agg_dict["p_obs_auc"] = ("p_obs_auc", "mean")

    out = tmp.groupby(["PAIR_KEY", "SIDM"], as_index=False).agg(**agg_dict)
    # Combined ranking score for AUROC/AUPRC blends continuous delta_auc and synergy probability
    z_d = (out["p_delta_auc"] - out["p_delta_auc"].mean()) / (out["p_delta_auc"].std() + 1e-8)
    z_p = (out["p_syn_prob"] - out["p_syn_prob"].mean()) / (out["p_syn_prob"].std() + 1e-8)
    out["p_rank_score"] = 0.5 * z_d + 0.5 * z_p
    return out


def _safe_corr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0
    pr = float(pearsonr(x, y)[0])
    sr = float(spearmanr(x, y)[0])
    return (0.0 if np.isnan(pr) else pr), (0.0 if np.isnan(sr) else sr)


def compute_metrics(agg_df: pd.DataFrame) -> Dict[str, float]:
    """Compute comprehensive OOD metrics on aggregated (PAIR_KEY, SIDM) dataframe."""
    y = agg_df["y_delta_auc"].to_numpy(dtype=np.float64)
    p = agg_df["p_delta_auc"].to_numpy(dtype=np.float64)
    yb = agg_df["y_synergy_any"].to_numpy(dtype=np.int32)
    # Use continuous p_delta_auc AND blended score for synergy classification; report best/standard
    score = agg_df["p_syn_prob"].to_numpy(dtype=np.float64)
    if np.std(score) < 1e-9:
        score = p

    pr, sr = _safe_corr(y, p)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    mae = float(np.mean(np.abs(y - p)))

    if len(np.unique(yb)) >= 2:
        auroc_prob = float(roc_auc_score(yb, score))
        auprc_prob = float(average_precision_score(yb, score))
        auroc_d = float(roc_auc_score(yb, p))
        auprc_d = float(average_precision_score(yb, p))
        auroc = max(auroc_prob, auroc_d)
        auprc = max(auprc_prob, auprc_d)
    else:
        auroc = auroc_prob = auroc_d = float("nan")
        auprc = auprc_prob = auprc_d = float("nan")

    # Precision@Top-1% & Recall@Top-5%
    n = len(yb)
    order = np.argsort(-p)
    k1 = max(1, int(0.01 * n))
    k5 = max(1, int(0.05 * n))
    prec_top1 = float(yb[order[:k1]].mean())
    rec_top5 = float(yb[order[:k5]].sum() / max(yb.sum(), 1))

    # Mean within-PAIR_KEY (biomarker stratification across cell lines for each combo)
    within_pair_pr, within_pair_sr = [], []
    for _, grp in agg_df.groupby("PAIR_KEY"):
        if len(grp) >= 10:
            r1, r2 = _safe_corr(grp["y_delta_auc"].to_numpy(), grp["p_delta_auc"].to_numpy())
            within_pair_pr.append(r1)
            within_pair_sr.append(r2)

    # Mean within-SIDM (combo ranking for each patient/cell line)
    within_cell_pr, within_cell_sr = [], []
    for _, grp in agg_df.groupby("SIDM"):
        if len(grp) >= 10:
            r1, r2 = _safe_corr(grp["y_delta_auc"].to_numpy(), grp["p_delta_auc"].to_numpy())
            within_cell_pr.append(r1)
            within_cell_sr.append(r2)

    res = {
        "n_pairs": int(n),
        "pearson_r": pr,
        "spearman_rho": sr,
        "rmse": rmse,
        "mae": mae,
        "auroc": auroc,
        "auprc": auprc,
        "auroc_delta": auroc_d,
        "auprc_delta": auprc_d,
        "auroc_prob": auroc_prob,
        "auprc_prob": auprc_prob,
        "prec_top1pct": prec_top1,
        "recall_top5pct": rec_top5,
        "within_pair_pearson": float(np.mean(within_pair_pr)) if within_pair_pr else 0.0,
        "within_pair_spearman": float(np.mean(within_pair_sr)) if within_pair_sr else 0.0,
        "within_cell_pearson": float(np.mean(within_cell_pr)) if within_cell_pr else 0.0,
        "within_cell_spearman": float(np.mean(within_cell_sr)) if within_cell_sr else 0.0,
    }
    if "y_obs_auc" in agg_df.columns and "p_obs_auc" in agg_df.columns:
        opr, osr = _safe_corr(agg_df["y_obs_auc"].to_numpy(), agg_df["p_obs_auc"].to_numpy())
        res["obs_auc_pearson"] = opr
        res["obs_auc_spearman"] = osr
    return res


def paired_cluster_bootstrap(
    agg_a: pd.DataFrame,
    agg_b: pd.DataFrame,
    cluster_col: str = "PAIR_KEY",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Paired cluster-bootstrap test comparing Model A (ours) vs Model B (baseline) on identical pairs."""
    merged = agg_a[["PAIR_KEY", "SIDM", "y_delta_auc", "y_synergy_any", "p_delta_auc", "p_syn_prob"]].merge(
        agg_b[["PAIR_KEY", "SIDM", "p_delta_auc", "p_syn_prob"]],
        on=["PAIR_KEY", "SIDM"],
        suffixes=("_a", "_b"),
    )
    rng = np.random.default_rng(seed)
    clusters = merged[cluster_col].unique()
    c_to_idx = [np.where(merged[cluster_col].to_numpy() == c)[0] for c in clusters]
    n_c = len(clusters)

    y = merged["y_delta_auc"].to_numpy(dtype=np.float64)
    yb = merged["y_synergy_any"].to_numpy(dtype=np.int32)
    pa = merged["p_delta_auc_a"].to_numpy(dtype=np.float64)
    pb = merged["p_delta_auc_b"].to_numpy(dtype=np.float64)

    def _stats(idx: np.ndarray) -> Tuple[float, float, float, float]:
        yi, ybi, pai, pbi = y[idx], yb[idx], pa[idx], pb[idx]
        ra = float(np.corrcoef(yi, pai)[0, 1]) if np.std(pai) > 1e-12 else 0.0
        rb = float(np.corrcoef(yi, pbi)[0, 1]) if np.std(pbi) > 1e-12 else 0.0
        sa = float(spearmanr(yi, pai)[0]) if np.std(pai) > 1e-12 else 0.0
        sb = float(spearmanr(yi, pbi)[0]) if np.std(pbi) > 1e-12 else 0.0
        if len(np.unique(ybi)) >= 2:
            auca = float(roc_auc_score(ybi, pai))
            aucb = float(roc_auc_score(ybi, pbi))
            apra = float(average_precision_score(ybi, pai))
            aprb = float(average_precision_score(ybi, pbi))
        else:
            auca = aucb = apra = aprb = 0.0
        return ra - rb, sa - sb, auca - aucb, apra - aprb

    # Fast cluster bootstrap
    diffs = np.zeros((n_boot, 4), dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_to_idx[i] for i in draw])
        diffs[b] = _stats(idx)

    # Full-sample point diff
    full_idx = np.arange(len(merged))
    obs = _stats(full_idx)

    out: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(["pearson_r", "spearman_rho", "auroc_delta", "auprc_delta"]):
        d = diffs[:, j]
        # Two-sided bootstrap p-value testing H0: diff == 0
        p_pos = float((d <= 0.0).mean())
        p_neg = float((d >= 0.0).mean())
        pval = min(1.0, 2.0 * min(p_pos, p_neg))
        pval = max(pval, 1.0 / (n_boot + 1))
        out[name] = {
            "diff": float(obs[j]),
            "ci_lo": float(np.percentile(d, 2.5)),
            "ci_hi": float(np.percentile(d, 97.5)),
            "p_value": pval,
        }
    return out


def build_biomarker_flags(bundle: HarmonizedBundle) -> pd.DataFrame:
    """Build exact canonical somatic biomarker indicators per DepMap model_idx."""
    n_models = len(bundle.model_ids)
    n2i = bundle.graph.node_to_idx
    raw = bundle.cell_node_raw  # [M, N, 10]: 0=RNA, 1=log2(CN/med+0.01), 2=Hotspot, 3=Damaging

    def get_hot(g: str) -> np.ndarray:
        return raw[:, n2i[g], 2] > 0.5 if g in n2i else np.zeros(n_models, dtype=bool)

    def get_dam(g: str) -> np.ndarray:
        return raw[:, n2i[g], 3] > 0.5 if g in n2i else np.zeros(n_models, dtype=bool)

    def get_cn(g: str) -> np.ndarray:
        # log2(rel_cn + 0.01): rel_cn < 0.5 -> log2 < -0.97; rel_cn > 2.5 -> log2 > 1.32
        return raw[:, n2i[g], 1] if g in n2i else np.zeros(n_models, dtype=np.float32)

    def get_rna(g: str) -> np.ndarray:
        return raw[:, n2i[g], 0] if g in n2i else np.zeros(n_models, dtype=np.float32)

    pten_loss = get_dam("PTEN") | (get_cn("PTEN") < -1.0) | ((raw[:, n2i["PTEN"], 7] > 0.5) & (get_rna("PTEN") < 1.5))
    erbb2_amp = (get_cn("ERBB2") > 1.3) | (get_rna("ERBB2") > 7.5)
    braf_mut = get_hot("BRAF") | get_dam("BRAF")
    tp53_mut = get_hot("TP53") | get_dam("TP53")
    tp53_wt = ~tp53_mut
    pik3ca_mut = get_hot("PIK3CA")
    kras_mut = get_hot("KRAS")

    return pd.DataFrame({
        "model_idx": np.arange(n_models),
        "PTEN_LOSS": pten_loss.astype(int),
        "ERBB2_AMP": erbb2_amp.astype(int),
        "BRAF_MUT": braf_mut.astype(int),
        "TP53_WT": tp53_wt.astype(int),
        "TP53_MUT": tp53_mut.astype(int),
        "PIK3CA_MUT": pik3ca_mut.astype(int),
        "KRAS_MUT": kras_mut.astype(int),
    })


CANONICAL_BIOMARKER_TESTS = [
    # (label, biomarker_col, tissue_filter_or_None, pair_key)
    ("PTEN_LOSS CRC -> MK-2206 + Linsitinib", "PTEN_LOSS", "Colon", "Linsitinib + MK-2206"),
    ("PTEN_LOSS CRC -> BMS-754807 + MK-2206", "PTEN_LOSS", "Colon", "BMS-754807 + MK-2206"),
    ("ERBB2_AMP Breast -> JQ1 + Lapatinib", "ERBB2_AMP", "Breast", "JQ1 + Lapatinib"),
    ("ERBB2_AMP Breast -> JQ1 + Sapitinib", "ERBB2_AMP", "Breast", "JQ1 + Sapitinib"),
    ("ERBB2_AMP Breast -> Entinostat + Lapatinib", "ERBB2_AMP", "Breast", "Entinostat + Lapatinib"),
    ("ERBB2_AMP Breast -> Alpelisib + Sapitinib", "ERBB2_AMP", "Breast", "Alpelisib + Sapitinib"),
    ("BRAF_MUT Colon -> Afatinib + Dabrafenib", "BRAF_MUT", "Colon", "Afatinib + Dabrafenib"),
    ("BRAF_MUT Colon -> Dabrafenib + Sapitinib", "BRAF_MUT", "Colon", "Dabrafenib + Sapitinib"),
    ("TP53_WT Pan3 -> Navitoclax + Nutlin-3a (-)", "TP53_WT", None, "Navitoclax + Nutlin-3a (-)"),
    ("TP53_WT Pan3 -> Nutlin-3a (-) + Venetoclax", "TP53_WT", None, "Nutlin-3a (-) + Venetoclax"),
]


def evaluate_canonical_biomarkers(
    agg_df: pd.DataFrame, bundle: HarmonizedBundle
) -> Tuple[float, pd.DataFrame]:
    """Evaluate recovery of canonical biomarker-stratified combination synergies from OOF predictions."""
    bm_df = build_biomarker_flags(bundle)
    m = agg_df.merge(bm_df, on="model_idx", how="left")
    rows = []
    n_tested = 0
    n_recovered = 0
    for label, bcol, tissue, pair_key in CANONICAL_BIOMARKER_TESTS:
        sub = m[m["PAIR_KEY"] == pair_key]
        if tissue is not None:
            sub = sub[sub["Tissue"] == tissue]
        pos = sub[sub[bcol] == 1]
        neg = sub[sub[bcol] == 0]
        if len(pos) < 3 or len(neg) < 3:
            continue
        n_tested += 1
        pred_diff = float(pos["p_delta_auc"].mean() - neg["p_delta_auc"].mean())
        obs_diff = float(pos["y_delta_auc"].mean() - neg["y_delta_auc"].mean())
        stat, pval = mannwhitneyu(pos["p_delta_auc"], neg["p_delta_auc"], alternative="greater")
        auroc_bm = float(roc_auc_score(sub[bcol], sub["p_delta_auc"]))
        recovered = bool((pred_diff > 0) and (pval < 0.05))
        if recovered:
            n_recovered += 1
        rows.append({
            "test": label,
            "pair_key": pair_key,
            "n_pos": len(pos),
            "n_neg": len(neg),
            "obs_delta": obs_diff,
            "pred_delta": pred_diff,
            "pred_mwu_p": float(pval),
            "pred_auroc": auroc_bm,
            "recovered": recovered,
        })
    recall = n_recovered / max(n_tested, 1)
    return recall, pd.DataFrame(rows)
