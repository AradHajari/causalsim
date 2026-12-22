"""BioGym OS REST router (mounted into the Studio API; existing endpoints are untouched)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from simulator.biogym import service as S

router = APIRouter(prefix="/v1/biogym", tags=["biogym"])


def _run(fn, *a, **k) -> Dict[str, Any]:
    try:
        return fn(*a, **k)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class AdmetReq(BaseModel):
    smiles: List[str] = Field(..., min_length=1, max_length=500)
    include_svg: bool = False


class DdiReq(BaseModel):
    drugs: List[Dict[str, Optional[str]]] = Field(..., min_length=2, max_length=6)


class TargetReq(BaseModel):
    smiles: str
    top_k: int = Field(12, ge=1, le=100)
    known_targets: Optional[Dict[str, float]] = None
    target_filter: Optional[List[str]] = None


class PkpdReq(BaseModel):
    cancer_type: str = "PAAD"
    drugs: List[Dict[str, Any]] = Field(..., min_length=1, max_length=4)
    horizon_days: int = Field(28, ge=7, le=180)
    n_virtual_pop: int = Field(48, ge=8, le=500)
    optimize_schedules: bool = True
    seed: int = 42


class DiseaseReq(BaseModel):
    disease_query: str = "IPF"
    top_k_leads: int = Field(12, ge=1, le=50)
    run_live_novelty_audit: bool = True
    custom_smiles: Optional[str] = None
    requires_bbb_override: Optional[bool] = None


class DenovoReq(BaseModel):
    target_gene: str = "EGFR"
    seed_smiles: Optional[str] = None
    avoid_targets: Optional[List[str]] = None
    require_bbb: bool = False
    novelty_mode: str = "lead_opt"
    n_generations: int = Field(6, ge=1, le=40)
    pop_size: int = Field(16, ge=4, le=128)
    seed: int = 42


class RetroReq(BaseModel):
    smiles: str


class CellReq(BaseModel):
    drug_name: str
    smiles: Optional[str] = None
    conc_uM: float = 1.0
    cell_context: str = "A549"
    decoder_name: str = "tahoe"
    disease_panel: str = "autoimmune_cytokine_calm"
    perturbation_kind: str = "drug"


class WetlabReq(BaseModel):
    csv_text: Optional[str] = None
    labeled_rows: Optional[List[Dict[str, Any]]] = None
    candidate_pool: Optional[List[Dict[str, Any]]] = None
    acquisition: str = "ei"
    top_k: int = Field(10, ge=1, le=100)
    maximize: bool = True
    assay_name: str = "Wet-Lab Assay Plate"


class NotebookReq(BaseModel):
    action: str = "list"
    entry_id: Optional[str] = None
    category: Optional[str] = None
    title: str = ""
    payload: Optional[Dict[str, Any]] = None


class CoSciReq(BaseModel):
    query: str


@router.get("/status")
def status() -> Dict[str, Any]:
    return S.platform_status()


@router.post("/admet")
@router.post("/admet_profile")
def admet(r: AdmetReq): return _run(S.admet_profile, r.smiles, r.include_svg)


@router.post("/ddi")
def ddi(r: DdiReq): return _run(S.drug_drug_interaction, r.drugs)


@router.post("/target_profile")
def target(r: TargetReq): return _run(S.target_profile, r.smiles, r.top_k, r.known_targets, r.target_filter)


@router.post("/pkpd")
@router.post("/simulate_pkpd")
def pkpd(r: PkpdReq): return _run(S.pkpd_schedule, r.cancer_type, r.drugs, r.horizon_days, r.n_virtual_pop, r.optimize_schedules, r.seed)


@router.post("/disease_discovery")
@router.post("/pandisease_discover")
def disease(r: DiseaseReq): return _run(S.disease_discovery, r.disease_query, r.top_k_leads, r.run_live_novelty_audit, r.custom_smiles, r.requires_bbb_override)


@router.post("/denovo")
@router.post("/denovo_optimize")
def denovo(r: DenovoReq): return _run(S.denovo_design, **r.model_dump())


@router.post("/retrosynthesis")
def retro(r: RetroReq): return _run(S.retrosynthesis, r.smiles)


@router.post("/cell_perturbation")
@router.post("/cellgemma_predict")
def cell(r: CellReq): return _run(S.cell_perturbation, **r.model_dump())


@router.post("/wetlab_next")
@router.post("/active_learning")
def wetlab(r: WetlabReq): return _run(S.wetlab_next_experiments, **r.model_dump())


@router.post("/notebook")
def nb(r: NotebookReq): return _run(S.notebook, **r.model_dump())


@router.post("/coscientist")
def cosci(r: CoSciReq): return _run(S.coscientist, r.query)


@router.get("/benchmarks")
def benchmarks() -> Dict[str, Any]:
    import json
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "results" / "biogym"
    out: Dict[str, Any] = {}
    for name in (
        "admet_benchmark_report",
        "admet_official_tdc_report",
        "dti_v2_benchmark_report",
        "causalsim_v9_ablation_report",
        "causalsim_v9_1_ablation_report",
        "boltz2_report",
        "cellgemma_benchmark_report",
        "gym_env_benchmark",
    ):
        f = d / f"{name}.json"
        if f.exists():
            out[name] = json.loads(f.read_text())
    return S.jsonable(out)
