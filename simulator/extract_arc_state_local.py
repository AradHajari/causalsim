"""Local Apple M5 Max (MPS) extraction of frozen Arc STATE (`SE-600M`) cell embeddings (Upgrade 4).

Run with:
  ~/.local/share/uv/tools/arc-state/bin/python simulator/extract_arc_state_local.py

Strictly zero synergy label exposure: encodes raw DepMap 24Q4 protein-coding TPM RNA-seq
through frozen `arcinstitute/SE-600M` (`se600m_epoch16.ckpt`) on Apple Silicon MPS,
aligns strictly to the 2,105 `bundle.model_ids` from `cache/phaseD_v8_meta.json`, and saves:
  data_external/phaseD/fm_cell_embeddings.npz
  data_external/phaseD/fm_cell_embeddings_arc_state.npz
    - model_ids: [2105] string array matching bundle.model_ids
    - emb: [2105, D] float32 matrix (zeros where RNA missing)
    - obs_mask: [2105] float32 binary mask (1.0 where RNA observed)
    - model_name: ['arcinstitute/SE-600M']
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_external"
PHASED_DIR = DATA_DIR / "phaseD"
SE_DIR = PHASED_DIR / "se600m"
CACHE_META = PHASED_DIR / "cache" / "phaseD_v8_meta.json"
RNA_CSV = DATA_DIR / "DepMap24Q4_OmicsExpressionProteinCodingGenesTPMLogp1.csv"
H5AD_IN = PHASED_DIR / "depmap24q4_rna.h5ad"
H5AD_OUT = PHASED_DIR / "depmap24q4_se600m.h5ad"
OUT_NPZ = PHASED_DIR / "fm_cell_embeddings.npz"
OUT_NPZ_ALIAS = PHASED_DIR / "fm_cell_embeddings_arc_state.npz"


def _prepare_h5ad() -> None:
    if H5AD_IN.exists():
        print(f"[Arc STATE Local] Reusing existing {H5AD_IN}", flush=True)
        return
    print(f"[Arc STATE Local] Preparing {H5AD_IN} from {RNA_CSV}...", flush=True)
    df = pd.read_csv(RNA_CSV, index_col=0)
    model_ids = df.index.astype(str).tolist()
    gene_symbols = [str(c).split(" (")[0].strip() for c in df.columns]
    seen, keep_cols, keep_genes = set(), [], []
    for i, g in enumerate(gene_symbols):
        if g and g not in seen:
            seen.add(g)
            keep_cols.append(i)
            keep_genes.append(g)
    X_log2 = df.iloc[:, keep_cols].to_numpy(dtype=np.float32)
    X_tpm = np.maximum(np.power(2.0, X_log2) - 1.0, 0.0).astype(np.float32)
    adata = ad.AnnData(
        X=sparse.csr_matrix(X_tpm),
        obs=pd.DataFrame({"ModelID": model_ids}, index=model_ids),
        var=pd.DataFrame({"gene_name": keep_genes}, index=keep_genes),
    )
    adata.write_h5ad(H5AD_IN)
    print(f"  Wrote {H5AD_IN}: shape={adata.shape}", flush=True)


def _extract_on_mps(ckpt: Path, batch_size: int = 32) -> tuple[np.ndarray, list[str], str]:
    from omegaconf import OmegaConf
    from state.emb.data import create_dataloader
    from state.emb.inference import Inference

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    use_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[Arc STATE Local] Loading SE-600M onto device={device} dtype={use_dtype}...", flush=True)

    cfg = OmegaConf.load(SE_DIR / "config.yaml")
    protein_embeds = torch.load(SE_DIR / "protein_embeddings.pt", map_location="cpu", weights_only=False)
    inf = Inference(cfg=cfg, protein_embeds=protein_embeds)
    inf.load_model(str(ckpt))

    inf.model = inf.model.to(device=device, dtype=use_dtype)
    inf.model.pe_embedding = inf.model.pe_embedding.to(device=device, dtype=use_dtype)
    inf.model.eval()
    print(f"[Arc STATE Local] Model loaded on {inf.model.device} in {time.time():.0f}s epoch", flush=True)

    adata = ad.read_h5ad(H5AD_IN)
    adata = inf._convert_to_csr(adata)
    gene_column = inf._auto_detect_gene_column(adata)
    shape_dict = {H5AD_IN.stem: adata.shape}

    dl_cfg = OmegaConf.create(OmegaConf.to_container(inf._vci_conf, resolve=True))
    dl_cfg.model.batch_size = int(batch_size)
    dataloader = create_dataloader(
        dl_cfg,
        adata=adata,
        adata_name=H5AD_IN.stem,
        shape_dict=shape_dict,
        data_dir=str(H5AD_IN.parent),
        shuffle=False,
        protein_embeds=inf.protein_embeds,
        precision=use_dtype,
        gene_column=gene_column,
    )

    all_embs = []
    all_ds = []
    t_enc = time.time()
    n_batches = len(dataloader)
    with torch.inference_mode():
        for b_idx, batch in enumerate(dataloader):
            batch = list(batch)
            if torch.is_tensor(batch[5]):
                batch[5] = batch[5].to(device)
            _, _, _, emb, ds_emb = inf.model._compute_embedding_for_batch(batch)
            all_embs.append(emb.detach().cpu().float().numpy())
            if ds_emb is not None:
                ds_out = inf.model.dataset_embedder(ds_emb)
                all_ds.append(ds_out.detach().cpu().float().numpy())
            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == n_batches:
                print(
                    f"  [SE-600M {device}] batch {b_idx + 1}/{n_batches} ({time.time() - t_enc:.1f}s)",
                    flush=True,
                )

    emb_raw = np.concatenate(all_embs, axis=0).astype(np.float32)
    if all_ds:
        ds_cat = np.concatenate(all_ds, axis=0).astype(np.float32)
        emb_raw = np.concatenate([emb_raw, ds_cat], axis=-1)

    emb_key = "X_state"
    adata.obsm[emb_key] = emb_raw
    adata.write_h5ad(H5AD_OUT)
    return emb_raw, adata.obs_names.astype(str).tolist(), emb_key


def main() -> None:
    t0 = time.time()
    ckpt = SE_DIR / "se600m_epoch16.ckpt"
    assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
    assert (SE_DIR / "protein_embeddings.pt").exists(), "Missing protein_embeddings.pt"
    assert (SE_DIR / "config.yaml").exists(), "Missing config.yaml"
    assert CACHE_META.exists(), f"Missing {CACHE_META}"

    _prepare_h5ad()

    if H5AD_OUT.exists():
        print(f"[Arc STATE Local] Reusing existing {H5AD_OUT}", flush=True)
        out_ad = ad.read_h5ad(H5AD_OUT)
        emb_key = next(
            (k for k in ("X_state", "X_emb", "state_emb", "X_se") if k in out_ad.obsm),
            list(out_ad.obsm.keys())[0],
        )
        emb_raw = np.asarray(out_ad.obsm[emb_key], dtype=np.float32)
        obs_mids = out_ad.obs_names.astype(str).tolist()
    else:
        emb_raw, obs_mids, emb_key = _extract_on_mps(ckpt, batch_size=32)

    assert np.isfinite(emb_raw).all(), "Non-finite values in SE-600M embeddings!"

    meta = json.loads(CACHE_META.read_text())
    bundle_mids = [str(m) for m in meta["model_ids"]]
    mid_to_row = {m: i for i, m in enumerate(obs_mids)}

    D = emb_raw.shape[1]
    emb_aligned = np.zeros((len(bundle_mids), D), dtype=np.float32)
    obs_mask = np.zeros(len(bundle_mids), dtype=np.float32)
    matched = 0
    for i, mid in enumerate(bundle_mids):
        r = mid_to_row.get(mid)
        if r is not None:
            emb_aligned[i] = emb_raw[r]
            obs_mask[i] = 1.0
            matched += 1

    for out_p in (OUT_NPZ, OUT_NPZ_ALIAS):
        np.savez_compressed(
            out_p,
            model_ids=np.array(bundle_mids),
            emb=emb_aligned,
            obs_mask=obs_mask,
            model_name=np.array(["arcinstitute/SE-600M"]),
            emb_key=np.array([emb_key]),
        )
    print(
        f"[Arc STATE Local] Saved {OUT_NPZ} & {OUT_NPZ_ALIAS}: shape={emb_aligned.shape}, "
        f"matched={matched}/{len(bundle_mids)} models, finite={np.isfinite(emb_aligned).all()}, "
        f"std={float(emb_aligned[obs_mask > 0.5].std()):.4f}, elapsed={time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
