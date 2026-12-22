"""Epistemic Uncertainty Calibration, Split-Conformal Coverage & Selective OOD Abstention (`CausalSim v8`).

Provides quantitative wet-lab trust calibration metrics for 5-seed `CausalSim v8` ensembles:
1. Epistemic uncertainty-error correlation (`Spearman rho(|error|, seed_std)`).
2. Selective OOD abstention / risk-coverage curve (accuracy, RMSE, AUROC at 100%, 80%, 60%, 40%, 20% coverage).
3. Split-conformal 90% prediction interval empirical coverage (both marginal and epistemic-std-normalized adaptive PI).
4. Probability calibration (Expected Calibration Error & Brier score) for synergy probabilities.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score


def compute_ece_10bin(probs: np.ndarray, y_bin: np.ndarray) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.float64)
    n = len(y)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m_b = (p >= b0) & (p < b1 if b1 < 1.0 else p <= b1)
        if m_b.sum() > 0:
            ece += (m_b.sum() / n) * abs(float(p[m_b].mean()) - float(y[m_b].mean()))
    return float(ece)


def fit_platt_calibrator(pred_prob: np.ndarray, y_bin: np.ndarray) -> Tuple[float, float]:
    """Fit monotonic logit-affine Platt scaling p_cal = sigmoid(a * logit(p_raw) + b) with a > 0."""
    p = np.clip(np.asarray(pred_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_bin, dtype=np.float64)
    z = logit(p)

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        q = np.clip(expit(a * z + b), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)) + 1e-4 * ((a - 1.0) ** 2 + b ** 2))

    res = minimize(_nll, np.array([1.0, 0.0], dtype=np.float64), method="BFGS")
    a_fit = max(0.05, float(res.x[0]))
    b_fit = float(res.x[1])
    return a_fit, b_fit


def apply_platt_calibrator(pred_prob: Any, a: float, b: float) -> Any:
    """Apply monotonic Platt scaling to a scalar or numpy array of probabilities."""
    is_scalar = np.isscalar(pred_prob)
    p = np.clip(np.asarray(pred_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    out = expit(float(a) * logit(p) + float(b))
    return float(out) if is_scalar else out


def compute_uncertainty_calibration(
    y_true: np.ndarray,
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    y_bin: Optional[np.ndarray] = None,
    pred_prob: Optional[np.ndarray] = None,
    alpha: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute epistemic calibration, selective abstention curve, and split-conformal coverage."""
    y = np.asarray(y_true, dtype=np.float64)
    mu = np.asarray(pred_mean, dtype=np.float64)
    sd = np.asarray(pred_std, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sd)
    y, mu, sd = y[mask], mu[mask], sd[mask]
    yb = np.asarray(y_bin, dtype=np.int64)[mask] if y_bin is not None else None
    pr = np.asarray(pred_prob, dtype=np.float64)[mask] if pred_prob is not None else None

    n = len(y)
    if n < 20:
        return {"n": int(n), "status": "insufficient_samples"}

    abs_err = np.abs(y - mu)
    if sd.std() > 1e-12:
        rho_err, p_err = stats.spearmanr(abs_err, sd)
    else:
        rho_err, p_err = 0.0, 1.0

    # Selective OOD Abstention (keep most confident fraction = lowest epistemic std)
    order = np.argsort(sd)  # ascending uncertainty
    abstention_curve = []
    for cov in (1.0, 0.8, 0.6, 0.4, 0.2):
        k = max(20, int(round(cov * n)))
        idx = order[:k]
        yk, muk, sdk = y[idx], mu[idx], sd[idx]
        rmse_k = float(np.sqrt(np.mean((yk - muk) ** 2)))
        mae_k = float(np.mean(np.abs(yk - muk)))
        r_k = float(stats.pearsonr(yk, muk)[0]) if (yk.std() > 1e-12 and muk.std() > 1e-12) else 0.0
        rho_k = float(stats.spearmanr(yk, muk)[0]) if (yk.std() > 1e-12 and muk.std() > 1e-12) else 0.0
        row = {
            "coverage": cov,
            "n": int(k),
            "max_epistemic_std": round(float(sdk.max()), 6),
            "mean_epistemic_std": round(float(sdk.mean()), 6),
            "rmse": round(rmse_k, 5),
            "mae": round(mae_k, 5),
            "pearson_r": round(r_k, 4),
            "spearman_rho": round(rho_k, 4),
        }
        if yb is not None and len(np.unique(yb[idx])) == 2:
            row["auroc_delta"] = round(float(roc_auc_score(yb[idx], muk)), 4)
            if pr is not None:
                row["auroc_prob"] = round(float(roc_auc_score(yb[idx], pr[idx])), 4)
        abstention_curve.append(row)

    # Split-Conformal 90% PI verification (averaged over 20 random 50/50 cal/test splits)
    rng = np.random.default_rng(seed)
    marg_covs, marg_q90s = [], []
    adapt_covs, adapt_widths = [], []
    eps = max(float(np.median(sd)) * 0.25, 1e-4)
    for _ in range(20):
        perm = rng.permutation(n)
        mid = n // 2
        cal, te = perm[:mid], perm[mid:]
        # Standard marginal conformal
        q_level = min(1.0, np.ceil((1.0 - alpha) * (len(cal) + 1)) / len(cal))
        q_m = float(np.quantile(abs_err[cal], q_level))
        marg_q90s.append(q_m)
        marg_covs.append(float(np.mean(abs_err[te] <= q_m)))
        # Locally-adaptive normalized conformal: |y - mu| / (sd + eps)
        norm_scores = abs_err[cal] / (sd[cal] + eps)
        q_a = float(np.quantile(norm_scores, q_level))
        half_w = q_a * (sd[te] + eps)
        adapt_covs.append(float(np.mean(abs_err[te] <= half_w)))
        adapt_widths.append(float(np.mean(2.0 * half_w)))

    out: Dict[str, Any] = {
        "n": int(n),
        "mean_epistemic_std": round(float(sd.mean()), 6),
        "p90_epistemic_std": round(float(np.quantile(sd, 0.90)), 6),
        "error_std_spearman": round(float(rho_err), 4),
        "error_std_p_value": float(p_err),
        "selective_abstention": abstention_curve,
        "split_conformal_90": {
            "target_coverage": round(1.0 - alpha, 3),
            "marginal_empirical_coverage": round(float(np.mean(marg_covs)), 4),
            "marginal_q90": round(float(np.mean(marg_q90s)), 5),
            "marginal_mean_width": round(float(2.0 * np.mean(marg_q90s)), 5),
            "adaptive_empirical_coverage": round(float(np.mean(adapt_covs)), 4),
            "adaptive_mean_width": round(float(np.mean(adapt_widths)), 5),
        },
    }

    # Optional probability calibration (Raw + zero-leakage 20x 50/50 split-fitted Platt scaling)
    if yb is not None and pr is not None and len(np.unique(yb)) == 2:
        brier = float(np.mean((pr - yb) ** 2))
        ece = compute_ece_10bin(pr, yb)
        rng_p = np.random.default_rng(seed)
        platt_eces, platt_briers, platt_means = [], [], []
        for _ in range(20):
            perm = rng_p.permutation(n)
            mid = n // 2
            cal, te = perm[:mid], perm[mid:]
            if len(np.unique(yb[cal])) == 2 and len(np.unique(yb[te])) == 2:
                a_s, b_s = fit_platt_calibrator(pr[cal], yb[cal])
                p_te = apply_platt_calibrator(pr[te], a_s, b_s)
                platt_eces.append(compute_ece_10bin(p_te, yb[te]))
                platt_briers.append(float(np.mean((p_te - yb[te]) ** 2)))
                platt_means.append(float(np.mean(p_te)))
        a_deploy, b_deploy = fit_platt_calibrator(pr, yb)
        out["prob_calibration"] = {
            "brier_score": round(brier, 5),
            "ece_10bin": round(float(ece), 5),
            "base_rate": round(float(yb.mean()), 4),
            "mean_pred_prob": round(float(pr.mean()), 4),
            "platt_oof_ece_10bin": round(float(np.mean(platt_eces)), 5) if platt_eces else round(float(ece), 5),
            "platt_oof_ece_std": round(float(np.std(platt_eces)), 5) if platt_eces else 0.0,
            "platt_oof_brier_score": round(float(np.mean(platt_briers)), 5) if platt_briers else round(brier, 5),
            "platt_oof_mean_pred_prob": round(float(np.mean(platt_means)), 4) if platt_means else round(float(pr.mean()), 4),
            "platt_a": round(float(a_deploy), 5),
            "platt_b": round(float(b_deploy), 5),
        }

    return out
