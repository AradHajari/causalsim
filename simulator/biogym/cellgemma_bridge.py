"""Real Local Google DeepMind `CellGemma-e4b` 20,000-Gene Pan-Disease Virtual Cell Bridge.

Connects locally cached `google/cellgemma-e4b` (~15 GB safetensors + all 13 pretrained
Stage-2 `ExpressionDecoder` MLPs in `./model/`) directly
into BioGym OS using the official Gemma 4 turn prompt template (`<bos><|turn>user\\n...<turn|>\\n<|turn>model\\n`)
and official Stage-2 residual-to-LFC reconstruction (`engine.reconstruct`).

Supports ALL 13 decoders across oncology & non-oncology human biology:
  - Small Molecules: `tahoe`, `l1000`, `emeraldbay`, `sciplex`
  - Primary Human Immunology / Cytokines: `parse` (human PBMCs), `dong`, `tisch`
  - Hepatic / Non-Cancer / Heme CRISPR: `hepg2` (liver), `rpe1` (non-cancer epithelial),
    `jurkat` (T-cell), `k562`, `norman` (combinatorial), `vcc`

Lazy-loaded (consumes 0 VRAM until invoked). Falls back cleanly to CPU if MPS/bfloat16 fails,
and logs exact load device, load time, memory usage (peak RSS MB), and `control_source` honestly.
"""
from __future__ import annotations

import json
import logging
import math
import platform
import resource
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

ROOT = Path(".")
MODEL_DIR = ROOT / "model"
DECODERS_DIR = MODEL_DIR / "decoders"
DEPMAP_EXPR_CSV = ROOT / "data_external" / "DepMap24Q4_OmicsExpressionProteinCodingGenesTPMLogp1.csv"
DEPMAP_MODEL_CSV = ROOT / "data_external" / "DepMap24Q4_Model.csv"

# Pan-Disease 20,000-Gene Transcriptional Signature Reversal Panels (HGNC uppercase)
PANDISEASE_GENE_PANELS: Dict[str, Dict[str, List[str]]] = {
    "ipf_fibrosis_reversal": {
        "up": ["SFTPC", "SFTPB", "AGER", "BMP4", "PPARG", "CDH1", "EPCAM", "SMAD7", "CAV1", "FOXO3", "NFE2L2"],
        "down": ["COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "POSTN", "CTGF", "SERPINE1", "TGFB1", "TGFBI", "MMP2", "MMP7", "MMP9", "LOXL2", "TIMP1", "VIM", "SNAI1", "FAP", "ITGB6"],
    },
    "autoimmune_cytokine_calm": {
        "up": ["IL10", "FOXP3", "SOCS1", "SOCS3", "NFKBIA", "TNFAIP3", "TSC22D3", "DUSP1", "ZFP36", "CTLA4"],
        "down": ["IL6", "TNF", "IL1B", "IFNG", "CXCL10", "CXCL9", "CCL2", "CCL3", "CCL4", "IL17A", "STAT1", "STAT3", "NFKB1", "ISG15", "MX1", "IFIT1", "IRF1", "IRF7", "PTGS2", "MMP3"],
    },
    "mash_liver_resolution": {
        "up": ["PPARA", "CPT1A", "ACOX1", "FGF21", "ADIPOR2", "ALB", "HNF4A", "SOD2", "CAT", "NFE2L2", "FXR", "NR1H4", "NR0B2"],
        "down": ["FASN", "ACACA", "SCD", "SREBF1", "DGAT2", "PNPLA3", "COL1A1", "COL1A2", "COL3A1", "TIMP1", "ACTA2", "TGFB1", "CCL2", "TNF", "IL1B", "CD36", "PLIN2"],
    },
    "neuroinflammation_resolution": {
        "up": ["BDNF", "P2RY12", "TMEM119", "CX3CR1", "NFE2L2", "HMOX1", "SOD1", "PPARGC1A", "SYN1", "CREB1", "TFEB"],
        "down": ["IL1B", "TNF", "IL6", "NLRP3", "PYCARD", "CASP1", "CCL2", "C1QA", "C1QB", "C3", "NOS2", "PTGS2", "NFKB1", "STAT3", "APOE", "TREM2", "GFAP", "SPP1"],
    },
    "cardio_vascular_protection": {
        "up": ["NOS3", "KLF2", "KLF4", "PPARGC1A", "SOD2", "NFE2L2", "ATP2A2", "VEGFB"],
        "down": ["COL1A1", "COL3A1", "FN1", "POSTN", "CTGF", "NPPA", "NPPB", "MYH7", "IL6", "IL1B", "CCL2", "VCAM1", "ICAM1", "EDN1", "NOX4", "ACE", "TGFB1"],
    },
    "immune_visibility": {
        "up": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "TAPBP", "PSMB8", "PSMB9", "NLRC5", "STAT1", "IRF1", "ISG15", "CXCL9", "CXCL10", "CCL5"],
        "down": ["CD274", "PDCD1LG2", "IDO1", "TGFB1", "VEGFA", "LGALS9", "NT5E"],
    },
    "myc_arrest": {
        "up": ["CDKN1A", "CDKN1B", "BTG2", "GADD45A", "BBC3", "PMAIP1", "BAX", "FAS"],
        "down": ["MYC", "CDK2", "CDK4", "CDK6", "CCND1", "CCNE1", "MKI67", "TOP2A", "BIRC5", "PCNA", "E2F1", "AURKA", "PLK1"],
    },
    "emt_reversal": {
        "up": ["CDH1", "EPCAM", "CLDN4", "CLDN7", "OCLN", "KRT8", "KRT18", "GRHL2"],
        "down": ["VIM", "ZEB1", "ZEB2", "FN1", "SERPINE1", "SNAI1", "SNAI2", "TWIST1", "CDH2", "AXL", "MMP2", "MMP9"],
    },
    "stress_toxicity": {
        "up": ["HSPA1A", "HSPA1B", "HSPA5", "DDIT3", "ATF4", "PPP1R15A", "TRIB3", "GDF15"],
        "down": [],
    },
}


def _peak_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    return round(raw / (1024.0 * 1024.0) if platform.system() == "Darwin" else raw / 1024.0, 1)


def _mps_mem_mb() -> Tuple[Optional[float], Optional[float]]:
    if not torch.backends.mps.is_available():
        return None, None
    try:
        cur = round(float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0), 1)
        drv = round(float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0), 1)
        return cur, drv
    except Exception:
        return None, None


def list_available_decoders() -> List[str]:
    if not DECODERS_DIR.exists():
        return []
    return sorted([d.name for d in DECODERS_DIR.iterdir() if d.is_dir()])


def is_cellgemma_available() -> bool:
    return (MODEL_DIR / "model-00003-of-00003.safetensors").exists() and (MODEL_DIR / "config.json").exists()


class CellGemmaBridge:
    """Lazy-loaded singleton wrapper around local Google DeepMind `CellGemma-e4b`."""

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._eot_id: Optional[int] = None
        self._controls: Optional[Dict[str, Any]] = None
        self._kg: Dict[str, str] = {}
        self._decoders: Dict[str, Dict[str, Any]] = {}
        self._depmap_row_cache: Dict[str, Dict[str, float]] = {}
        self._dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._dtype_str: str = "bfloat16"
        self._fallback_reason: Optional[str] = None
        self._load_time_sec: Optional[float] = None
        self._rss_after_load_mb: Optional[float] = None

    def status(self) -> Dict[str, Any]:
        return {
            "available_on_disk": is_cellgemma_available(),
            "loaded_in_memory": self._model is not None,
            "model_dir": str(MODEL_DIR),
            "decoders": list_available_decoders(),
            "gene_panels": sorted(PANDISEASE_GENE_PANELS.keys()),
            "device": str(self._dev),
            "dtype": self._dtype_str,
            "fallback_reason": self._fallback_reason,
            "load_time_sec": self._load_time_sec,
            "rss_after_load_mb": self._rss_after_load_mb,
            "mps_allocated_mb": getattr(self, "_mps_alloc_after_load_mb", None),
            "mps_driver_mb": getattr(self, "_mps_driver_after_load_mb", None),
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not is_cellgemma_available():
            raise RuntimeError(f"Local CellGemma-e4b weights not found in {MODEL_DIR}")
        t0 = time.perf_counter()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        eot = self._tokenizer.convert_tokens_to_ids("<turn|>")
        self._eot_id = int(eot) if isinstance(eot, int) and eot >= 0 else None

        want_mps = torch.backends.mps.is_available()
        if want_mps:
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    str(MODEL_DIR),
                    dtype=torch.bfloat16,
                    device_map=None,
                    local_files_only=True,
                ).to(torch.device("mps"))
                self._dev = torch.device("mps")
                self._dtype_str = "bfloat16"
            except Exception as exc:
                self._fallback_reason = f"MPS bfloat16 load failed ({type(exc).__name__}: {exc}); fell back to CPU."
                logger.warning(self._fallback_reason)
                self._model = None
                if torch.backends.mps.is_available():
                    try:
                        torch.mps.empty_cache()
                    except Exception:
                        pass

        if self._model is None:
            if not want_mps and self._fallback_reason is None:
                self._fallback_reason = "MPS unavailable in this process; loaded on CPU."
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    str(MODEL_DIR),
                    dtype=torch.bfloat16,
                    device_map=None,
                    local_files_only=True,
                ).to(torch.device("cpu"))
                self._dev = torch.device("cpu")
                self._dtype_str = "bfloat16"
            except Exception as exc:
                self._fallback_reason = (self._fallback_reason or "") + f" CPU bf16 failed ({exc}); using float32."
                self._model = AutoModelForCausalLM.from_pretrained(
                    str(MODEL_DIR),
                    dtype=torch.float32,
                    device_map=None,
                    local_files_only=True,
                ).to(torch.device("cpu"))
                self._dev = torch.device("cpu")
                self._dtype_str = "float32"

        self._model.eval()
        self._load_time_sec = round(time.perf_counter() - t0, 2)
        self._rss_after_load_mb = _peak_rss_mb()
        self._mps_alloc_after_load_mb, self._mps_driver_after_load_mb = _mps_mem_mb()

        ctrl_fp = MODEL_DIR / "controls_sample.json"
        if ctrl_fp.exists():
            self._controls = json.loads(ctrl_fp.read_text(encoding="utf-8"))
        kg_fp = MODEL_DIR / "kg_sentences.json"
        if kg_fp.exists():
            raw_kg = json.loads(kg_fp.read_text(encoding="utf-8"))
            if isinstance(raw_kg, dict):
                self._kg = {str(k).upper(): str(v).strip() for k, v in raw_kg.items()}

    def _load_decoder(self, decoder_name: str) -> Dict[str, Any]:
        dn = decoder_name.lower().strip()
        if dn in self._decoders:
            return self._decoders[dn]
        from engine import ExpressionDecoder
        from safetensors.torch import load_file

        ddir = DECODERS_DIR / dn
        used_fallback_decoder = False
        if not ddir.exists():
            ddir = DECODERS_DIR / "tahoe"
            dn = "tahoe"
            used_fallback_decoder = True
        cfg_fp = ddir / "config.json"
        wt_fp = ddir / "model.safetensors"
        md_fp = ddir / "mean_delta_global.json"
        meta = json.loads(cfg_fp.read_text(encoding="utf-8")) if cfg_fp.exists() else {}
        mean_deltas: Dict[str, float] = {}
        if md_fp.exists():
            raw_md = json.loads(md_fp.read_text(encoding="utf-8"))
            mean_deltas = {str(k).upper(): float(v) for k, v in raw_md.items()}
        in_dim = int(meta.get("input_dim", 12))
        hidden = list(meta.get("hidden_dims", [256, 256]))
        dec = ExpressionDecoder(in_dim, hidden)
        if wt_fp.exists():
            dec.load_state_dict(load_file(str(wt_fp)), strict=True)
        dec.eval()
        obj = {
            "name": dn,
            "decoder": dec,
            "mean_deltas": mean_deltas,
            "genes": sorted(mean_deltas.keys()),
            "meta": meta,
            "used_fallback_decoder": used_fallback_decoder,
        }
        self._decoders[dn] = obj
        return obj

    def _lookup_depmap_cell_expr(self, cell_context: str) -> Optional[Tuple[str, Dict[str, float]]]:
        """Lazily read a single matching cell line row from DepMap24Q4 log1p TPM CSV."""
        stripped = "".join(ch for ch in cell_context.upper() if ch.isalnum())
        if not stripped or not DEPMAP_MODEL_CSV.exists() or not DEPMAP_EXPR_CSV.exists():
            return None
        if stripped in self._depmap_row_cache:
            return stripped, self._depmap_row_cache[stripped]
        try:
            import csv

            model_id = None
            with open(DEPMAP_MODEL_CSV, encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    if (row.get("StrippedCellLineName") or "").upper() == stripped:
                        model_id = row.get("ModelID")
                        break
            if not model_id:
                return None
            with open(DEPMAP_EXPR_CSV, encoding="utf-8") as f:
                header = f.readline().rstrip("\n").split(",")
                gene_cols = [h.split(" (")[0].strip().upper() for h in header[1:]]
                for line in f:
                    if line.startswith(model_id + ","):
                        parts = line.rstrip("\n").split(",")[1:]
                        # Scale bulk log2(TPM+1) (~0..14) lightly toward scRNA log1p range (~0..6)
                        expr_map = {}
                        for g, val in zip(gene_cols, parts):
                            if val:
                                fv = float(val)
                                if fv > 0.0:
                                    expr_map[g] = fv * 0.45
                        self._depmap_row_cache[stripped] = expr_map
                        return model_id, expr_map
        except Exception:
            return None
        return None

    def _build_control_baseline(
        self,
        decoder_obj: Dict[str, Any],
        cell_context: str,
        cell_idx: int = 0,
    ) -> Tuple[List[str], np.ndarray, np.ndarray, str]:
        """Return (genes, ctrl_expr, baseline_expr, honest_control_source)."""
        dn = decoder_obj["name"]
        mean_deltas: Dict[str, float] = decoder_obj["mean_deltas"]

        # 1. Exact official control cell in controls_sample.json (available for tahoe & k562)
        if isinstance(self._controls, dict) and dn in self._controls:
            entry = self._controls[dn]
            genes = [str(g).upper() for g in entry["genes"]]
            cells = entry["cells"]
            cell = cells[int(cell_idx) % len(cells)]
            ctrl = np.asarray(cell["expression"], dtype=np.float32)
            md_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
            baseline = np.maximum(0.0, ctrl + md_vec)
            src = f"controls_sample.json[{dn}][{cell.get('cell_id', cell_idx)}] (official {entry.get('cell_line', dn)} scRNA)"
            return genes, ctrl, baseline, src

        # 2. Exact cell-line expression from DepMap24Q4 projected onto the decoder's gene vocabulary
        dec_genes = decoder_obj["genes"]
        dm = self._lookup_depmap_cell_expr(cell_context)
        if dm is not None and dec_genes:
            mid, emap = dm
            ctrl = np.asarray([emap.get(g, 0.0) for g in dec_genes], dtype=np.float32)
            if float((ctrl > 0).sum()) >= 500:
                md_vec = np.asarray([mean_deltas.get(g, 0.0) for g in dec_genes], dtype=np.float32)
                baseline = np.maximum(0.0, ctrl + md_vec)
                src = f"DepMap24Q4 bulk RNA ({cell_context}/{mid}) mapped onto {dn} decoder ({len(dec_genes)} genes; proxy for scRNA control)"
                return dec_genes, ctrl, baseline, src

        # 3. Transfer proxy control from controls_sample.json (k562 for immune/PBMC, tahoe for epithelial)
        if isinstance(self._controls, dict) and dec_genes:
            proxy_key = "k562" if dn in ("parse", "jurkat", "dong", "tisch", "k562") and "k562" in self._controls else "tahoe"
            if proxy_key in self._controls:
                p_entry = self._controls[proxy_key]
                p_genes = [str(g).upper() for g in p_entry["genes"]]
                p_cell = p_entry["cells"][int(cell_idx) % len(p_entry["cells"])]
                p_map = {g: float(v) for g, v in zip(p_genes, p_cell["expression"])}
                ctrl = np.asarray([p_map.get(g, 0.0) for g in dec_genes], dtype=np.float32)
                md_vec = np.asarray([mean_deltas.get(g, 0.0) for g in dec_genes], dtype=np.float32)
                baseline = np.maximum(0.0, ctrl + md_vec)
                src = (
                    f"proxy scRNA control from controls_sample.json[{proxy_key}] "
                    f"(mapped onto {dn} decoder, {len(dec_genes)} genes; no bundled {dn} control in controls_sample.json)"
                )
                return dec_genes, ctrl, baseline, src

        # 4. Last-resort panel housekeeping vocabulary
        fallback_genes = list(dict.fromkeys(
            ["ACTB", "GAPDH", "RPLP0", "EEF1A1", "B2M", "HLA-A", "HLA-B", "FTL", "FTH1"]
            + [g for p in PANDISEASE_GENE_PANELS.values() for g in p["up"] + p["down"]]
        ))
        ctrl = np.ones(len(fallback_genes), dtype=np.float32)
        baseline = ctrl.copy()
        return fallback_genes, ctrl, baseline, "fallback_housekeeping_panel"

    def _generate_tokens(self, formatted_prompt: str, max_new_tokens: int, temperature: float, seed: int) -> str:
        inputs = self._tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
            add_special_tokens=False,
        ).to(self._dev)
        eos_ids = [self._tokenizer.eos_token_id]
        if self._eot_id is not None and self._eot_id not in eos_ids:
            eos_ids.append(self._eot_id)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(np.clip(max_new_tokens, 64, 1024)),
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": eos_ids,
        }
        if temperature > 0.0:
            torch.manual_seed(int(seed))
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
        else:
            gen_kwargs["do_sample"] = False

        try:
            with torch.no_grad():
                gen = self._model.generate(**inputs, **gen_kwargs)
        except Exception as exc:
            if self._dev.type == "mps":
                self._fallback_reason = f"MPS generate failed ({type(exc).__name__}: {exc}); moved model to CPU."
                logger.warning(self._fallback_reason)
                self._model = self._model.to(torch.device("cpu"))
                self._dev = torch.device("cpu")
                torch.mps.empty_cache()
                inputs = {k: v.to(self._dev) for k, v in inputs.items()}
                with torch.no_grad():
                    gen = self._model.generate(**inputs, **gen_kwargs)
            else:
                raise
        new_toks = gen[0, inputs["input_ids"].shape[1]:]
        text = self._tokenizer.decode(new_toks, skip_special_tokens=True).strip()
        if self._dev.type == "mps":
            torch.mps.empty_cache()
        return text

    def predict_perturbation(
        self,
        drug_name: str,
        smiles: Optional[str] = None,
        conc_uM: float = 1.0,
        cell_context: str = "A549",
        decoder_name: str = "tahoe",
        disease_panel: str = "autoimmune_cytokine_calm",
        perturbation_kind: str = "drug",  # "drug", "cytokine", or "crispr"
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        cell_idx: int = 0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run REAL Google DeepMind `CellGemma-e4b` Stage-1 + Stage-2 ExpressionDecoder prediction."""
        t0 = time.perf_counter()
        self._ensure_loaded()
        from engine import build_prompt, reconstruct

        dec_obj = self._load_decoder(decoder_name)
        genes, ctrl_expr, baseline, control_source = self._build_control_baseline(
            dec_obj, cell_context=cell_context, cell_idx=cell_idx
        )

        # Build official CellGemma perturbation specification string
        pk = (perturbation_kind or "drug").lower().strip()
        if pk == "cytokine":
            kg_txt = self._kg.get(drug_name.upper())
            if kg_txt:
                pert_str = f"Cytokine stimulation: {kg_txt}\nCell type: {cell_context}\nConcentration: {conc_uM:g} ng/mL"
            else:
                pert_str = f"Cytokine stimulation: {drug_name}\nCell type: {cell_context}\nConcentration: {conc_uM:g} ng/mL"
        elif pk == "crispr":
            kg_txt = self._kg.get(drug_name.upper())
            pert_str = f"Gene knockdown: {kg_txt}" if kg_txt else f"Gene knockdown: {drug_name.upper()} CRISPR perturbation in {cell_context}."
        else:
            lines = [f"Drug name: {drug_name}"]
            if smiles:
                lines.append(f"Drug SMILES: {smiles}")
            lines.append(f"Concentration: {conc_uM:g} uM")
            if cell_context and dec_obj["name"] != "tahoe":
                lines.append(f"Cell context: {cell_context}")
            pert_str = "\n".join(lines)

        prompt = build_prompt(pert_str, genes, ctrl_expr, baseline)
        formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"

        t_gen = time.perf_counter()
        raw_text = self._generate_tokens(formatted, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)
        gen_sec = time.perf_counter() - t_gen

        # Stage-2 ExpressionDecoder quantitative reconstruction across full gene vocabulary
        pred_expr, pred_lfc, up_vocab, down_vocab = reconstruct(
            raw_text, genes, ctrl_expr, baseline, dec_obj["decoder"]
        )
        residual_lfc = pred_expr - baseline
        g2i = {g: i for i, g in enumerate(genes)}

        # Also capture any raw +/- symbols (including symbols outside decoder vocab) for transparency
        up_raw, down_raw = [], []
        seen_u, seen_d = set(), set()
        for tok in raw_text.split():
            t = tok.strip(",.;:")
            if t.startswith("+") and len(t) >= 2 and t[1].isalpha():
                g = t[1:].upper()
                if g not in seen_u:
                    seen_u.add(g)
                    up_raw.append(g)
            elif t.startswith("-") and len(t) >= 2 and t[1].isalpha():
                g = t[1:].upper()
                if g not in seen_d:
                    seen_d.add(g)
                    down_raw.append(g)

        up_genes = up_vocab if up_vocab else up_raw
        down_genes = down_vocab if down_vocab else down_raw

        # Score both rank-weighted Stage-1 DEG alignment AND quantitative Stage-2 decoder LFCs
        up_rank = {g: 1.0 / (1.0 + 0.04 * i) for i, g in enumerate(up_genes)}
        dn_rank = {g: 1.0 / (1.0 + 0.04 * i) for i, g in enumerate(down_genes)}
        panel_scores: Dict[str, Any] = {}
        for pname, spec in PANDISEASE_GENE_PANELS.items():
            u_hits = [g for g in spec["up"] if g in up_rank]
            d_hits = [g for g in spec["down"] if g in dn_rank]
            u_contra = [g for g in spec["up"] if g in dn_rank]
            d_contra = [g for g in spec["down"] if g in up_rank]
            n_tot = max(1, len(spec["up"]) + len(spec["down"]))
            pos_w = sum(up_rank[g] for g in u_hits) + sum(dn_rank[g] for g in d_hits)
            neg_w = sum(dn_rank[g] for g in u_contra) + sum(up_rank[g] for g in d_contra)
            rank_score = round(float((pos_w - neg_w) / math.sqrt(n_tot)), 4)

            up_in = [g for g in spec["up"] if g in g2i]
            dn_in = [g for g in spec["down"] if g in g2i]
            res_up = float(np.mean([residual_lfc[g2i[g]] for g in up_in])) if up_in else 0.0
            res_dn = float(np.mean([residual_lfc[g2i[g]] for g in dn_in])) if dn_in else 0.0
            tot_up = float(np.mean([pred_lfc[g2i[g]] for g in up_in])) if up_in else 0.0
            tot_dn = float(np.mean([pred_lfc[g2i[g]] for g in dn_in])) if dn_in else 0.0

            panel_scores[pname] = {
                "score": rank_score,
                "decoder_residual_lfc": round(res_up - res_dn, 5),
                "decoder_total_lfc": round(tot_up - tot_dn, 5),
                "n_panel_genes_in_vocab": len(up_in) + len(dn_in),
                "concordant_up": u_hits,
                "concordant_down": d_hits,
                "discordant_up": d_contra,
                "discordant_down": u_contra,
            }

        elapsed_s = time.perf_counter() - t0
        mps_cur, mps_drv = _mps_mem_mb()
        return {
            "engine": "google/cellgemma-e4b (Apache 2.0, local 20K-gene virtual cell + Stage-2 ExpressionDecoder)",
            "evidence_tier": "Tier B (Foundation Model Transcriptomic Perturbation)",
            "device": str(self._dev),
            "dtype": self._dtype_str,
            "fallback_reason": self._fallback_reason,
            "load_time_sec": self._load_time_sec,
            "generation_sec": round(gen_sec, 2),
            "peak_rss_mb": _peak_rss_mb(),
            "mps_allocated_mb": mps_cur,
            "mps_driver_mb": mps_drv,
            "perturbation": drug_name,
            "perturbation_kind": pk,
            "smiles": smiles,
            "conc_uM": conc_uM,
            "cell_context": cell_context,
            "decoder": dec_obj["name"],
            "n_decoder_genes": len(genes),
            "control_source": control_source,
            "target_panel": disease_panel,
            "target_panel_score": panel_scores.get(disease_panel, {}).get("score", 0.0),
            "target_panel_residual_lfc": panel_scores.get(disease_panel, {}).get("decoder_residual_lfc", 0.0),
            "residual_l2_norm": round(float(np.linalg.norm(residual_lfc)), 4),
            "total_lfc_l2_norm": round(float(np.linalg.norm(pred_lfc)), 4),
            "n_predicted_up": len(up_genes),
            "n_predicted_down": len(down_genes),
            "n_raw_up": len(up_raw),
            "n_raw_down": len(down_raw),
            "top_upregulated": up_genes[:20],
            "top_downregulated": down_genes[:20],
            "panel_scores": panel_scores,
            "raw_tokens_preview": raw_text[:320],
            "elapsed_sec": round(elapsed_s, 2),
        }

    def unload(self) -> None:
        """Free memory after deep CellGemma batch campaign if desired."""
        self._model = None
        self._tokenizer = None
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass


_CG_SINGLETON: Optional[CellGemmaBridge] = None


def get_cellgemma_bridge() -> CellGemmaBridge:
    global _CG_SINGLETON
    if _CG_SINGLETON is None:
        _CG_SINGLETON = CellGemmaBridge()
    return _CG_SINGLETON
