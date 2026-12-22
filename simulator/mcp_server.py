"""Upgrade 6: Official Model Context Protocol (MCP) Server for `CausalSim v8`.

Exposes `CausalSim v8` as an un-hallucinatable Physics-Locked Drug Combination Oracle for
Biomni, Claude, Gemini, GPT, and pharma AI co-scientist agents over stdio or streamable-HTTP.

Six verified <200 ms tools with strict Pydantic schemas and calibrated 90% conformal uncertainty:
1. `simulate_combo`
2. `predict_dose_surface`
3. `virtual_crispr_ko`
4. `trace_resistance_pathway`
5. `evaluate_patient_panel`
6. `screen_partners_for_asset`
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

import simulator.biogym  # noqa: F401  # preload libomp via lightgbm/xgboost before torch
from simulator.oracle_v8 import (
    DoseSurfaceRequest,
    PatientPanelRequest,
    ResistanceTraceRequest,
    ScreenPartnersRequest,
    SimulateComboRequest,
    VirtualCrisprRequest,
    get_oracle_v8,
)

mcp = _MCPServer(
    "CausalSim-v8-Oracle",
    instructions=(
        "Physics-Locked Allele-Specific Drug Combination Simulator (CausalSim v8). "
        "All outputs obey exact zero-concentration, nonsense-drug (Zqxplorbium==0), "
        "permutation symmetry, Hill monotonicity, and mutant-allele isolation laws. "
        "Frame novel combination hits strictly as falsifiable preclinical hypotheses."
    ),
)


@mcp.tool()
def simulate_combo(
    cell_line: str,
    drug_a: str,
    drug_b: str,
    conc_a_uM: Optional[float] = None,
    conc_b_uM: Optional[float] = None,
    use_clinical_cmax: bool = True,
) -> Dict[str, Any]:
    """Simulate a 2-drug combination in a cancer cell line at human clinical unbound C_max or custom dose.

    Returns Bliss delta_AUC, calibrated 90% conformal PI, decoupled MuSyC Efficacy (beta) vs Potency (alpha),
    monotherapy/combo viabilities, allele target engagement, overlapping clinical DLTs, and feedback-blocked nodes.
    """
    req = SimulateComboRequest(
        cell_line=cell_line,
        drug_a=drug_a,
        drug_b=drug_b,
        conc_a_uM=conc_a_uM,
        conc_b_uM=conc_b_uM,
        use_clinical_cmax=use_clinical_cmax,
    )
    return get_oracle_v8().simulate_combo(req)


@mcp.tool()
def predict_dose_surface(
    cell_line: str,
    drug_a: str,
    drug_b: str,
    use_clinical_cmax: bool = True,
) -> Dict[str, Any]:
    """Predict a full 2D 6x6 viability and Bliss excess synergy grid anchored to human clinical C_max."""
    req = DoseSurfaceRequest(
        cell_line=cell_line,
        drug_a=drug_a,
        drug_b=drug_b,
        use_clinical_cmax=use_clinical_cmax,
    )
    return get_oracle_v8().predict_dose_surface(req)


@mcp.tool()
def virtual_crispr_ko(
    cell_line: str,
    gene: str,
    drug_a: str,
    drug_b: str,
    mode: str = "ko",
    conc_a_uM: float = 1.0,
    conc_b_uM: float = 1.0,
) -> Dict[str, Any]:
    """Run a 5-seed counterfactual isogenic CRISPR knockout ('ko') or activation ('activate') of `gene`."""
    req = VirtualCrisprRequest(
        cell_line=cell_line,
        gene=gene,
        drug_a=drug_a,
        drug_b=drug_b,
        mode=mode,
        conc_a_uM=conc_a_uM,
        conc_b_uM=conc_b_uM,
    )
    return get_oracle_v8().virtual_crispr_ko(req)


@mcp.tool()
def trace_resistance_pathway(
    cell_line: str,
    drug_a: str,
    drug_b: str,
    conc_a_uM: Optional[float] = None,
    conc_b_uM: Optional[float] = None,
    use_clinical_cmax: bool = True,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Extract native 472-gene adaptive rebound & feedback-blockade signaling trajectories (A0 -> A_A -> A_B -> A_AB)."""
    req = ResistanceTraceRequest(
        cell_line=cell_line,
        drug_a=drug_a,
        drug_b=drug_b,
        conc_a_uM=conc_a_uM,
        conc_b_uM=conc_b_uM,
        use_clinical_cmax=use_clinical_cmax,
        top_k=top_k,
    )
    return get_oracle_v8().trace_resistance_pathway(req)


@mcp.tool()
def evaluate_patient_panel(
    drug_a: str,
    drug_b: str,
    tcga_barcode: Optional[str] = None,
    patient_panel_json: Optional[str] = None,
    conc_a_uM: Optional[float] = None,
    conc_b_uM: Optional[float] = None,
    use_clinical_cmax: bool = True,
) -> Dict[str, Any]:
    """Score a real CORAL-aligned TCGA patient barcode OR a custom clinical NGS panel JSON string."""
    panel = json.loads(patient_panel_json) if patient_panel_json else None
    req = PatientPanelRequest(
        tcga_barcode=tcga_barcode,
        patient_panel=panel,
        drug_a=drug_a,
        drug_b=drug_b,
        conc_a_uM=conc_a_uM,
        conc_b_uM=conc_b_uM,
        use_clinical_cmax=use_clinical_cmax,
    )
    return get_oracle_v8().evaluate_patient_panel(req)


@mcp.tool()
def screen_partners_for_asset(
    anchor_drug: Optional[str] = None,
    custom_smiles: Optional[str] = None,
    cell_line: Optional[str] = None,
    patient_panel_json: Optional[str] = None,
    conc_anchor_uM: Optional[float] = None,
    top_k: int = 15,
    use_clinical_cmax: bool = True,
    safety_filter: bool = True,
) -> Dict[str, Any]:
    """Rank top safety-filtered FDA/clinical partner drugs for any catalog drug OR brand-new small-molecule SMILES."""
    panel = json.loads(patient_panel_json) if patient_panel_json else None
    req = ScreenPartnersRequest(
        cell_line=cell_line,
        patient_panel=panel,
        anchor_drug=anchor_drug,
        custom_smiles=custom_smiles,
        conc_anchor_uM=conc_anchor_uM,
        top_k=top_k,
        use_clinical_cmax=use_clinical_cmax,
        safety_filter=safety_filter,
    )
    return get_oracle_v8().screen_partners_for_asset(req)


@mcp.tool()
def run_trial_rescue_cohort(
    cancer_type: str = "PAAD",
    anchor_drug: Optional[str] = "Daraxonrasib",
    custom_smiles: Optional[str] = None,
    known_targets: Optional[str] = None,
    partner_drug: Optional[str] = None,
    conc_a_uM: Optional[float] = None,
    conc_b_uM: Optional[float] = None,
    use_clinical_cmax: bool = True,
) -> Dict[str, Any]:
    """Run an In-Silico Clinical Trial Simulation across all real CORAL-aligned TCGA patients in `cancer_type` with automated CDx biomarker stratification."""
    from simulator.autonomous_agent import parse_known_targets_str, run_trial_rescue_cohort as _run_trial

    res = _run_trial(
        cancer_type=cancer_type,
        anchor_drug=anchor_drug,
        custom_smiles=custom_smiles,
        known_targets=parse_known_targets_str(known_targets),
        partner_drug=partner_drug,
        conc_a_uM=conc_a_uM,
        conc_b_uM=conc_b_uM,
        use_clinical_cmax=use_clinical_cmax,
    )
    # Trim full per-patient waterfall to top 25 rows for compact MCP JSON payloads while preserving all cohort stats & CDx rules
    res = dict(res)
    res["waterfall_top25"] = res.pop("waterfall", [])[:25]
    return res


@mcp.tool()
def run_crispr_resistance_scan(
    cancer_type: str = "PAAD",
    anchor_drug: Optional[str] = "Daraxonrasib",
    custom_smiles: Optional[str] = None,
    known_targets: Optional[str] = None,
    conc_a_uM: Optional[float] = None,
    max_non_responders: int = 32,
) -> Dict[str, Any]:
    """Run batched Virtual CRISPR resistance mapping in TCGA non-responders, nominating druggable rescue targets and undrugged novel IP targets."""
    from simulator.autonomous_agent import parse_known_targets_str, run_genome_crispr_resistance_scan as _run_scan

    res = _run_scan(
        cancer_type=cancer_type,
        anchor_drug=anchor_drug,
        custom_smiles=custom_smiles,
        known_targets=parse_known_targets_str(known_targets),
        conc_a_uM=conc_a_uM,
        max_non_responders=max_non_responders,
    )
    res = dict(res)
    res.pop("all_targets", None)
    return res


@mcp.tool()
def run_autonomous_rescue_agent(
    cancer_type: str = "PAAD",
    anchor_drug: Optional[str] = "Daraxonrasib",
    custom_smiles: Optional[str] = None,
    known_targets: Optional[str] = None,
    safety_ceiling_jurkat: float = 0.055,
    lock_cmax: bool = True,
    eval_budget_candidates: int = 24,
) -> Dict[str, Any]:
    """Launch the 4-stage CausalGym Autonomous Oncology Rescue Agent (CDx -> CRISPR -> UCB Guardrail Search -> PyTorch Autograd Sub-Cmax Dose Optimization)."""
    from simulator.autonomous_agent import AutonomousRescueAgent, parse_known_targets_str

    agent = AutonomousRescueAgent(
        cancer_type=cancer_type,
        anchor_drug=anchor_drug,
        custom_smiles=custom_smiles,
        known_targets=parse_known_targets_str(known_targets),
        safety_ceiling_jurkat=safety_ceiling_jurkat,
        lock_cmax=lock_cmax,
        eval_budget_candidates=eval_budget_candidates,
    )
    dossier = agent.run()
    return {
        "mission": dossier["mission"],
        "telemetry": dossier["telemetry"],
        "nominated_rescue": dossier["nominated_rescue"],
        "rollout_log": dossier["rollout_log"],
        "n_blocked_traps": len(dossier["blocked_traps"]),
        "top_pareto": dossier["pareto_frontier"][:5],
        "cro_protocol_markdown": dossier["cro_protocol_markdown"],
    }


# ---------------------------------------------------------------------------
# BioGym OS v9.0 tools (pan-disease, ADMET, DTI, PK-PD, de novo, active learning)
# ---------------------------------------------------------------------------
from simulator.biogym import service as _bg  # noqa: E402


@mcp.tool()
def biogym_admet_profile(smiles: list[str]) -> Dict[str, Any]:
    """Predict 23 TDC ADMET/PK/Tox endpoints plus medchem alerts for one or more SMILES (Evidence Tier A)."""
    return _bg.admet_profile(smiles)


@mcp.tool()
def biogym_drug_drug_interaction(drugs: list[dict]) -> Dict[str, Any]:
    """CYP3A4/2D6/2C9 DDI clearance-shift check for 2+ drugs: [{name, smiles}] (Tier C)."""
    return _bg.drug_drug_interaction(drugs)


@mcp.tool()
def biogym_target_profile(smiles: str, top_k: int = 12) -> Dict[str, Any]:
    """Pan-disease ColdStart-DTI v2 binding profile across trained human protein targets (Tier B)."""
    return _bg.target_profile(smiles, top_k=top_k)


@mcp.tool()
def biogym_pkpd_schedule(cancer_type: str, drugs: list[dict], horizon_days: int = 28) -> Dict[str, Any]:
    """Multi-day 1-4 drug PK-PD schedule simulation with clonal resistance and virtual-population PFS (Tier C)."""
    return _bg.pkpd_schedule(cancer_type, drugs, horizon_days=horizon_days)


@mcp.tool()
def biogym_disease_discovery(disease_query: str, top_k_leads: int = 12) -> Dict[str, Any]:
    """Live Open Targets + ChEMBL pan-disease discovery with ClinicalTrials.gov/PubMed novelty audit (Tier B)."""
    return _bg.disease_discovery(disease_query, top_k_leads=top_k_leads)


@mcp.tool()
def biogym_denovo_design(target_gene: str = "EGFR", seed_smiles: Optional[str] = None, require_bbb: bool = False,
                         n_generations: int = 6) -> Dict[str, Any]:
    """ChemRL-Gym de novo lead optimization (BRICS/bioisostere evolutionary MPO) for a target gene."""
    return _bg.denovo_design(target_gene=target_gene, seed_smiles=seed_smiles, require_bbb=require_bbb,
                             n_generations=n_generations)


@mcp.tool()
def biogym_retrosynthesis(smiles: str) -> Dict[str, Any]:
    """BRICS retrosynthetic building-block decomposition of a molecule."""
    return _bg.retrosynthesis(smiles)


@mcp.tool()
def biogym_cell_perturbation(drug_name: str, smiles: Optional[str] = None, conc_uM: float = 1.0,
                             cell_context: str = "A549", decoder_name: str = "tahoe") -> Dict[str, Any]:
    """Local CellGemma 20K-gene transcriptional perturbation prediction (Tier B)."""
    return _bg.cell_perturbation(drug_name, smiles=smiles, conc_uM=conc_uM, cell_context=cell_context,
                                 decoder_name=decoder_name)


@mcp.tool()
def biogym_wetlab_next_experiments(csv_text: str, acquisition: str = "ei", top_k: int = 10) -> Dict[str, Any]:
    """Ingest wet-lab CSV (smiles,value) and recommend the next experiments via EI/UCB active learning."""
    return _bg.wetlab_next_experiments(csv_text=csv_text, acquisition=acquisition, top_k=top_k)


@mcp.tool()
def biogym_lab_notebook(action: str = "list", entry_id: Optional[str] = None) -> Dict[str, Any]:
    """List or fetch persistent Lab Notebook entries (action: list|get)."""
    return _bg.notebook(action=action, entry_id=entry_id)


@mcp.tool()
def biogym_coscientist(query: str) -> Dict[str, Any]:
    """Route a plain-English biologist request to the right BioGym analysis."""
    return _bg.coscientist(query)


@mcp.tool()
def biogym_platform_status() -> Dict[str, Any]:
    """Report loaded models, hardware and evidence-tier definitions."""
    return _bg.platform_status()


if __name__ == "__main__":
    mcp.run()

