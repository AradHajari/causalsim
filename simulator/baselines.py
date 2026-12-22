"""Strong Non-Graph Baselines (Ridge, LightGBM, XGBoost, DeepSynergy Residual MLP).

Uses the EXACT SAME harmonized multi-omics (RNA, ploidy-norm CN, Hotspot/Damaging Mut, CRISPR,
CCLE RPPA phospho-proteomics), quantitative drug target pIC50 profiles, RDKit Morgan fingerprints,
and concentrations as CausalSignalingSimulator—WITHOUT the signed causal signaling graph or dynamics.

All baselines are strictly symmetrized by averaging (A, B) and (B, A) representations/predictions
and fit all scalers/PCA strictly inside each training fold (ZERO data leakage).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from simulator.data import HarmonizedBundle, standardize_cell_features_fit_transform


class BaselineFeatureExtractor:
    """Strictly leakage-free tabular/vector feature builder fit ONLY on training fold."""

    def __init__(self, cell_pca_dim: int = 64, drug_pca_dim: int = 48, seed: int = 42) -> None:
        self.cell_pca_dim = cell_pca_dim
        self.drug_pca_dim = drug_pca_dim
        self.seed = seed
        self.cell_pca: PCA | None = None
        self.drug_pca: PCA | None = None
        self.cell_repr: np.ndarray | None = None
        self.drug_repr: np.ndarray | None = None

    def fit(
        self,
        bundle: HarmonizedBundle,
        train_model_idx: np.ndarray,
        train_drug_idx: np.ndarray,
        use_rppa: bool = True,
    ) -> "BaselineFeatureExtractor":
        X_cell = standardize_cell_features_fit_transform(bundle.cell_node_raw, train_model_idx, use_rppa=use_rppa)
        n_m = X_cell.shape[0]
        cell_flat = np.concatenate([
            X_cell[:, :, :7].reshape(n_m, -1),
            bundle.cell_global,
            bundle.rppa_full if use_rppa else np.zeros_like(bundle.rppa_full),
        ], axis=1).astype(np.float32)

        tr_m = np.unique(train_model_idx)
        k_c = min(self.cell_pca_dim, len(tr_m) - 1, cell_flat.shape[1])
        self.cell_pca = PCA(n_components=k_c, random_state=self.seed)
        self.cell_pca.fit(cell_flat[tr_m])
        cell_z = self.cell_pca.transform(cell_flat).astype(np.float32)
        key_genes = ["PTEN", "ERBB2", "BRAF", "KRAS", "PIK3CA", "TP53", "RB1", "EGFR", "MYC", "BCL2L1", "AKT1", "IGF1R", "APC", "BRCA1", "BRCA2"]
        key_idx = [bundle.graph.node_to_idx[g] for g in key_genes if g in bundle.graph.node_to_idx]
        key_feats = X_cell[:, key_idx, :7].reshape(n_m, -1)
        self.cell_repr = np.concatenate([cell_z, bundle.cell_global, key_feats], axis=1).astype(np.float32)

        drug_flat = np.concatenate([
            bundle.drug_pic50 / 8.0,
            bundle.drug_is_primary,
            bundle.drug_fp,
        ], axis=1).astype(np.float32)
        tr_d = np.unique(train_drug_idx)
        k_d = min(self.drug_pca_dim, len(tr_d) - 1, drug_flat.shape[1])
        self.drug_pca = PCA(n_components=k_d, random_state=self.seed)
        self.drug_pca.fit(drug_flat[tr_d])
        drug_z = self.drug_pca.transform(drug_flat).astype(np.float32)
        d_stats = np.stack([
            bundle.drug_pic50.max(axis=1) / 10.0,
            (bundle.drug_pic50 > 0).sum(axis=1) / 20.0,
            bundle.drug_is_primary.sum(axis=1) / 5.0,
        ], axis=1).astype(np.float32)
        self.drug_repr = np.concatenate([drug_z, d_stats], axis=1).astype(np.float32)
        return self

    def build_pair_matrix(
        self,
        model_idx: np.ndarray,
        anchor_idx: np.ndarray,
        conc_a: np.ndarray,
        lib_idx: np.ndarray,
        conc_b: np.ndarray,
        bundle: HarmonizedBundle,
    ) -> np.ndarray:
        """Build symmetric pair feature matrix: [cell, dA+dB, |dA-dB|, dA*dB, target_overlap, log_concs]."""
        assert self.cell_repr is not None and self.drug_repr is not None
        c = self.cell_repr[model_idx]
        da = self.drug_repr[anchor_idx]
        db = self.drug_repr[lib_idx]
        la = np.log10(np.clip(conc_a, 1e-6, 1e4)).astype(np.float32)
        lb = np.log10(np.clip(conc_b, 1e-6, 1e4)).astype(np.float32)

        pa = bundle.drug_pic50[anchor_idx] > 0
        pb = bundle.drug_pic50[lib_idx] > 0
        overlap = (pa & pb).sum(axis=1, keepdims=True).astype(np.float32)
        union = np.maximum((pa | pb).sum(axis=1, keepdims=True).astype(np.float32), 1.0)
        jaccard = overlap / union
        conc_feats = np.stack([la + lb, np.abs(la - lb), np.maximum(la, lb), np.minimum(la, lb)], axis=1)

        return np.concatenate([c, da + db, np.abs(da - db), da * db, overlap, jaccard, conc_feats], axis=1).astype(np.float32)


def run_ridge_baseline(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    model = Ridge(alpha=500.0)
    model.fit(X_tr, y_tr)
    p_d = model.predict(X_te).astype(np.float32)
    p_prob = 1.0 / (1.0 + np.exp(-np.clip((p_d - 0.08) * 25.0, -20.0, 20.0)))
    return p_d, p_prob.astype(np.float32)


def run_lightgbm_baseline(
    X_tr: np.ndarray, y_tr: np.ndarray, y_bin_tr: np.ndarray, X_te: np.ndarray, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    import lightgbm as lgb

    reg = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.7,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_child_samples=50,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    reg.fit(X_tr, y_tr)
    p_d = reg.predict(X_te).astype(np.float32)

    pos_weight = float((len(y_bin_tr) - y_bin_tr.sum()) / max(y_bin_tr.sum(), 1))
    clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        colsample_bytree=0.7,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_child_samples=50,
        scale_pos_weight=min(pos_weight, 15.0),
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X_tr, y_bin_tr)
    p_prob = clf.predict_proba(X_te)[:, 1].astype(np.float32)
    return p_d, p_prob


def run_xgboost_baseline(
    X_tr: np.ndarray, y_tr: np.ndarray, y_bin_tr: np.ndarray, X_te: np.ndarray, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    import xgboost as xgb

    reg = xgb.XGBRegressor(
        n_estimators=450,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_child_weight=30,
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
    )
    reg.fit(X_tr, y_tr)
    p_d = reg.predict(X_te).astype(np.float32)

    pos_weight = float((len(y_bin_tr) - y_bin_tr.sum()) / max(y_bin_tr.sum(), 1))
    clf = xgb.XGBClassifier(
        n_estimators=350,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        min_child_weight=30,
        scale_pos_weight=min(pos_weight, 15.0),
        tree_method="hist",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )
    clf.fit(X_tr, y_bin_tr)
    p_prob = clf.predict_proba(X_te)[:, 1].astype(np.float32)
    return p_d, p_prob


def run_deepsynergy_mlp_baseline(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
    epochs: int = 18,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DeepSynergyMLP(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.30) -> None:
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
            self.block1 = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
            )
            self.block2 = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
            )
            self.head = nn.Linear(hidden, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            h = F.silu(h + self.block1(h))
            h = F.silu(h + self.block2(h))
            return self.head(h)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    X_tr_n = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    X_te_n = np.clip((X_te - mu) / sd, -6.0, 6.0)

    model = DeepSynergyMLP(X_tr.shape[1], hidden=256, dropout=0.30).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    pos_w = torch.tensor([min(float((len(y_bin_tr) - y_bin_tr.sum()) / max(y_bin_tr.sum(), 1)), 12.0)], device=device)
    x_t = torch.tensor(X_tr_n, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.float32)
    yb_t = torch.tensor(y_bin_tr, dtype=torch.float32)

    n = len(X_tr_n)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_t[idx].to(device)
            yb = y_t[idx].to(device)
            ybb = yb_t[idx].to(device)
            opt.zero_grad()
            out = model(xb)
            loss_reg = F.huber_loss(out[:, 0], yb, delta=0.05) * 20.0
            loss_cls = F.binary_cross_entropy_with_logits(out[:, 1], ybb, pos_weight=pos_w) * 0.25
            loss = loss_reg + loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds_d, preds_p = [], []
    with torch.no_grad():
        for i in range(0, len(X_te_n), 4096):
            xb = torch.tensor(X_te_n[i : i + 4096], dtype=torch.float32, device=device)
            out = model(xb)
            preds_d.append(out[:, 0].cpu().numpy())
            preds_p.append(torch.sigmoid(out[:, 1]).cpu().numpy())
    return np.concatenate(preds_d).astype(np.float32), np.concatenate(preds_p).astype(np.float32)
