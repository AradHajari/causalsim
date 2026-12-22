"""BioGym OS service layer: one set of JSON-safe functions shared by the REST API and MCP server."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

import numpy as np


def jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.generic):
        return jsonable(o.item())
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


EVIDENCE_TIERS = {
    "A": "Experimental synergy & multi-omic grounded (oncology CausalSim ODE, TDC ADMET)",
    "B": "Experimental target-genetics & perturbation grounded (Open Targets, ChEMBL, ColdStart-DTI v2, CellGemma)",
    "C": "Mechanistic biophysical simulation (PK-PD, clonal evolution, structural co-folding)",
}
DISCLAIMER = ("All outputs are ranked, falsifiable preclinical hypotheses; they require synthesis and "
              "wet-lab validation. Not medical advice.")


def _wrap(tier: str, payload: Any) -> Dict[str, Any]:
    return jsonable({"evidence_tier": tier, "evidence_tier_desc": EVIDENCE_TIERS[tier],
                     "disclaimer": DISCLAIMER, "result": payload})


def admet_profile(smiles: List[str], include_svg: bool = False) -> Dict[str, Any]:
    from simulator.biogym.admet_engine import get_admet_engine
    return _wrap("A", get_admet_engine().predict_batch(smiles, include_svg=include_svg))


def drug_drug_interaction(drugs: List[Dict[str, Optional[str]]]) -> Dict[str, Any]:
    from simulator.biogym.admet_engine import get_admet_engine
    pairs = [(d.get("name") or d.get("smiles") or "", d.get("smiles")) for d in drugs]
    return _wrap("C", get_admet_engine().check_multi_drug_ddi(pairs))


def target_profile(smiles: str, top_k: int = 12, known_targets: Optional[Dict[str, float]] = None,
                   target_filter: Optional[List[str]] = None) -> Dict[str, Any]:
    from simulator.biogym.dti_v2 import get_dti_v2_engine
    return _wrap("B", get_dti_v2_engine().profile_molecule(smiles, top_k=top_k, known_targets=known_targets,
                                                           target_filter=target_filter))


def pkpd_schedule(cancer_type: str, drugs: List[Dict[str, Any]], horizon_days: int = 28,
                  n_virtual_pop: int = 48, optimize_schedules: bool = True, seed: int = 42) -> Dict[str, Any]:
    from simulator.biogym.pkpd_engine import run_temporal_pkpd_simulation
    return _wrap("C", run_temporal_pkpd_simulation(cancer_type, drugs, horizon_days=horizon_days,
                                                   n_virtual_pop=n_virtual_pop,
                                                   optimize_schedules=optimize_schedules, seed=seed))


def disease_discovery(disease_query: str, top_k_leads: int = 12, run_live_novelty_audit: bool = True,
                      custom_smiles: Optional[str] = None, requires_bbb_override: Optional[bool] = None) -> Dict[str, Any]:
    from simulator.biogym.pandisease_engine import run_pandisease_discovery
    return _wrap("B", run_pandisease_discovery(disease_query, requires_bbb_override=requires_bbb_override,
                                               top_k_leads=top_k_leads,
                                               run_live_novelty_audit=run_live_novelty_audit,
                                               custom_smiles=custom_smiles))


def denovo_design(target_gene: str = "EGFR", seed_smiles: Optional[str] = None, avoid_targets: Optional[List[str]] = None,
                  require_bbb: bool = False, novelty_mode: str = "lead_opt", n_generations: int = 6,
                  pop_size: int = 16, seed: int = 42) -> Dict[str, Any]:
    from simulator.biogym.chem_generator import run_denovo_lead_optimization
    return _wrap("B", run_denovo_lead_optimization(target_gene=target_gene, seed_smiles=seed_smiles,
                                                   avoid_targets=avoid_targets, require_bbb=require_bbb,
                                                   novelty_mode=novelty_mode, n_generations=n_generations,
                                                   pop_size=pop_size, seed=seed))


def retrosynthesis(smiles: str) -> Dict[str, Any]:
    from simulator.biogym.chem_generator import brics_retrosynthesis
    return _wrap("C", brics_retrosynthesis(smiles))


def cell_perturbation(drug_name: str, smiles: Optional[str] = None, conc_uM: float = 1.0,
                      cell_context: str = "A549", decoder_name: str = "tahoe",
                      disease_panel: str = "autoimmune_cytokine_calm", perturbation_kind: str = "drug") -> Dict[str, Any]:
    from simulator.biogym.cellgemma_bridge import get_cellgemma_bridge
    return _wrap("B", get_cellgemma_bridge().predict_perturbation(
        drug_name, smiles=smiles, conc_uM=conc_uM, cell_context=cell_context, decoder_name=decoder_name,
        disease_panel=disease_panel, perturbation_kind=perturbation_kind))


def wetlab_next_experiments(csv_text: Optional[str] = None, labeled_rows: Optional[List[Dict[str, Any]]] = None,
                            candidate_pool: Optional[List[Dict[str, Any]]] = None, acquisition: str = "ei",
                            top_k: int = 10, maximize: bool = True, assay_name: str = "Wet-Lab Assay Plate") -> Dict[str, Any]:
    from simulator.biogym.active_learning import run_wetlab_active_learning
    return _wrap("B", run_wetlab_active_learning(labeled_rows=labeled_rows, csv_text=csv_text,
                                                 candidate_pool=candidate_pool, acquisition=acquisition,
                                                 top_k=top_k, maximize=maximize, assay_name=assay_name))


def notebook(action: str = "list", entry_id: Optional[str] = None, category: Optional[str] = None,
             title: str = "", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from simulator.biogym import active_learning as al
    if action == "get" and entry_id:
        return jsonable({"entry": al.get_notebook_entry(entry_id)})
    if action == "save":
        return jsonable({"saved": al.save_notebook_entry(category or "note", title, payload=payload or {}, summary=str((payload or {}).get("summary", "")))})
    return jsonable({"entries": al.list_notebook_entries(limit=50, category=category)})


def coscientist(query: str, execute: bool = True) -> Dict[str, Any]:
    from simulator.biogym.nl_coscientist import route_natural_language_command
    routed = route_natural_language_command(query)
    return jsonable({"routed": routed, "disclaimer": DISCLAIMER})


def platform_status() -> Dict[str, Any]:
    import platform
    out: Dict[str, Any] = {"platform": "BioGym OS / CausalGym v9.0", "evidence_tiers": EVIDENCE_TIERS,
                           "python": platform.python_version()}
    try:
        import torch
        out["torch"] = torch.__version__
        out["mps"] = bool(torch.backends.mps.is_available())
    except Exception as e:  # pragma: no cover
        out["torch_error"] = str(e)
    try:
        from simulator.biogym.admet_engine import get_admet_engine
        eng = get_admet_engine()
        out["admet_endpoints_loaded"] = len(getattr(eng, "models", {}) or {})
    except Exception as e:
        out["admet_error"] = str(e)
    try:
        from simulator.biogym.cellgemma_bridge import is_cellgemma_available, list_available_decoders
        out["cellgemma_available"] = is_cellgemma_available()
        out["cellgemma_decoders"] = list_available_decoders()
    except Exception as e:
        out["cellgemma_error"] = str(e)
    return jsonable(out)
