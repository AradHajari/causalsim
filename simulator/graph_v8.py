"""Phase D (`CausalSim v8`) Allele-Specific Signed Directed Oncology Causal Signaling Graph.

Extends the Phase C 458-node OmniPath + SIGNOR + CollecTRI graph with 17 explicit
allele-specific mutant oncogene nodes wired cleanly into their cognate upstream RTK/feedback
and downstream effector pathways:
  - KRAS_G12C, KRAS_G12D, KRAS_G12V, KRAS_G12R, KRAS_Q61, NRAS_Q61
  - BRAF_V600E
  - EGFR_EX19DEL, EGFR_L858R, EGFR_T790M
  - PIK3CA_E542K_E545K, PIK3CA_H1047R
  - ERBB2_MUT, ESR1_MUT, IDH1_R132, FGFR2_3_ALT, MET_EX14

Biophysical Invariant:
  Every allele node carries an exact presence mask `allele_mask[cell, node] in {0.0, 1.0}`
  (always `1.0` for base wild-type genes; `1.0` ONLY when that exact mutant allele is present
  in the cell/patient). Inside `CausalSignalingSimulatorV8`, baseline activity, outgoing edge flux,
  AND drug target occupancy on an allele node are strictly multiplied by `allele_mask`, guaranteeing
  that `Sotorasib` produces EXACT `0.0000` KRAS engagement in `KRAS G12D` (`PANC-1`) and full
  engagement in `KRAS G12C` (`NCI-H358`), while `MRTX1133` does the exact inverse!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from simulator.graph import (
    CANONICAL_FEEDBACK_EDGES,
    CORE_SEED_GENES,
    PRO_DEATH_NODES,
    PRO_SURVIVAL_NODES,
    CausalSignalingGraph,
    _build_normalized_adjacencies,
    build_signaling_graph,
    verify_canonical_loops,
)

import os
ROOT = Path(os.environ.get("CELLGEMMA_ROOT", str(Path(__file__).resolve().parents[1])))
PHASEC_DIR = ROOT / "data_external" / "phaseC"

# 17 Explicit Allele-Specific Mutant Oncogene Nodes (Upgrade 1)
ALLELE_NODES: List[str] = [
    "KRAS_G12C",
    "KRAS_G12D",
    "KRAS_G12V",
    "KRAS_G12R",
    "KRAS_Q61",
    "NRAS_Q61",
    "BRAF_V600E",
    "EGFR_EX19DEL",
    "EGFR_L858R",
    "EGFR_T790M",
    "PIK3CA_E542K_E545K",
    "PIK3CA_H1047R",
    "ERBB2_MUT",
    "ESR1_MUT",
    "IDH1_R132",
    "FGFR2_3_ALT",
    "MET_EX14",
]

# Parent wild-type gene for each allele node (used for RNA/CN/Proteomics/ESM-2 sequence mapping)
ALLELE_PARENT_GENE: Dict[str, str] = {
    "KRAS_G12C": "KRAS",
    "KRAS_G12D": "KRAS",
    "KRAS_G12V": "KRAS",
    "KRAS_G12R": "KRAS",
    "KRAS_Q61": "KRAS",
    "NRAS_Q61": "NRAS",
    "BRAF_V600E": "BRAF",
    "EGFR_EX19DEL": "EGFR",
    "EGFR_L858R": "EGFR",
    "EGFR_T790M": "EGFR",
    "PIK3CA_E542K_E545K": "PIK3CA",
    "PIK3CA_H1047R": "PIK3CA",
    "ERBB2_MUT": "ERBB2",
    "ESR1_MUT": "ESR1",
    "IDH1_R132": "IDH1",
    "FGFR2_3_ALT": "FGFR2",
    "MET_EX14": "MET",
}

# Cognate signaling & adaptive-feedback edges for each allele-specific mutant oncogene node!
ALLELE_SIGNALING_EDGES: List[Tuple[str, str, int]] = [
    # --- KRAS G12C / G12D / G12V / G12R / Q61 (GTP-cycling G12C/D/V remain sensitive to upstream EGFR/SHP2/SOS1!) ---
    *[
        edge
        for allele in ("KRAS_G12C", "KRAS_G12D", "KRAS_G12V", "KRAS_G12R", "KRAS_Q61")
        for edge in [
            ("SOS1", allele, 1),
            ("PTPN11", allele, 1),
            ("EGFR", allele, 1),
            ("ERBB2", allele, 1),
            ("ERBB3", allele, 1),
            ("IGF1R", allele, 1),
            ("FGFR1", allele, 1),
            (allele, "RAF1", 1),
            (allele, "BRAF", 1),
            (allele, "PIK3CA", 1),
            (allele, "MAP2K1", 1),
            (allele, "MAP2K2", 1),
        ]
    ],
    # --- NRAS Q61 (melanoma/myeloid MAPK + PI3K drive) ---
    ("SOS1", "NRAS_Q61", 1),
    ("PTPN11", "NRAS_Q61", 1),
    ("NRAS_Q61", "RAF1", 1),
    ("NRAS_Q61", "BRAF", 1),
    ("NRAS_Q61", "PIK3CA", 1),
    ("NRAS_Q61", "MAP2K1", 1),
    # --- BRAF V600E (constitutive monomer -> MEK/ERK; ERK -| EGFR/CRAF -> BEACON EGFR adaptive rebound in CRC!) ---
    ("BRAF_V600E", "MAP2K1", 1),
    ("BRAF_V600E", "MAP2K2", 1),
    ("BRAF_V600E", "MAPK1", 1),
    ("BRAF_V600E", "MAPK3", 1),
    ("EGFR", "RAF1", 1),        # EGFR rebound reactivates CRAF/MAPK bypassing BRAF_V600E!
    ("EGFR", "KRAS", 1),
    ("EGFR", "PIK3CA", 1),
    ("MAPK1", "ERRFI1", 1),
    ("ERRFI1", "EGFR", -1),
    ("MAPK1", "EGFR", -1),
    ("MAPK1", "ERBB3", -1),
    ("MAPK1", "SPRY2", 1),
    ("SPRY2", "EGFR", -1),
    # --- EGFR Mutant Alleles (EX19DEL, L858R, T790M -> GRB2/ERBB3/PIK3CA + MET bypass!) ---
    *[
        edge
        for allele in ("EGFR_EX19DEL", "EGFR_L858R", "EGFR_T790M")
        for edge in [
            (allele, "GRB2", 1),
            (allele, "SOS1", 1),
            (allele, "PTPN11", 1),
            (allele, "ERBB3", 1),
            (allele, "ERBB2", 1),
            (allele, "PIK3CA", 1),
            (allele, "STAT3", 1),
            ("MAPK1", allele, -1),
            ("ERRFI1", allele, -1),
        ]
    ],
    ("MET", "ERBB3", 1),        # Classic MET-amp Osimertinib bypass via ERBB3 -> PI3K (SAVANNAH!)
    # --- PIK3CA Helical (E542K/E545K) & Kinase (H1047R) Alleles ---
    *[
        edge
        for allele in ("PIK3CA_E542K_E545K", "PIK3CA_H1047R")
        for edge in [
            ("IRS1", allele, 1),
            ("ERBB3", allele, 1),
            ("IGF1R", allele, 1),
            ("INSR", allele, 1),
            ("ESR1", allele, 1),
            ("PTEN", allele, -1),
            (allele, "PDPK1", 1),
            (allele, "AKT1", 1),
            (allele, "AKT2", 1),
            (allele, "AKT3", 1),
        ]
    ],
    # --- ERBB2 Kinase/ECD Mutant ---
    ("ERBB2_MUT", "ERBB3", 1),
    ("ERBB2_MUT", "GRB2", 1),
    ("ERBB2_MUT", "PIK3CA", 1),
    ("ERBB2_MUT", "MAP2K1", 1),
    ("HSP90AA1", "ERBB2_MUT", 1),
    # --- ESR1 Ligand-Independent Mutant (Y537S/D538G -> CCND1/CDK4 + IGF1R/PI3K cross-talk!) ---
    ("ESR1_MUT", "CCND1", 1),
    ("ESR1_MUT", "MYC", 1),
    ("ESR1_MUT", "IGF1R", 1),
    ("ESR1_MUT", "IRS1", 1),
    ("ESR1_MUT", "BCL2", 1),
    ("PIK3CA", "ESR1_MUT", 1),
    ("AKT1", "ESR1_MUT", 1),
    # --- IDH1 R132 (2-HG epigenetic/DDR/BCL2 dependency) ---
    ("IDH1_R132", "BCL2", 1),
    ("IDH1_R132", "DNA_DAMAGE", 1),
    ("IDH1_R132", "HIF1A", 1),
    # --- FGFR2/3 Oncogenic Alterations ---
    ("FGFR2_3_ALT", "GRB2", 1),
    ("FGFR2_3_ALT", "PTPN11", 1),
    ("FGFR2_3_ALT", "IRS1", 1),
    ("FGFR2_3_ALT", "PIK3CA", 1),
    ("FGFR2_3_ALT", "STAT3", 1),
    # --- MET Exon 14 Skipping ---
    ("MET_EX14", "GRB2", 1),
    ("MET_EX14", "PTPN11", 1),
    ("MET_EX14", "ERBB3", 1),
    ("MET_EX14", "PIK3CA", 1),
    ("MET_EX14", "STAT3", 1),
    # --- Additional Verified DDR & Cell-Cycle Synthetic Lethality Edges ---
    ("PKMYT1", "CDK1", -1),
    ("CCNE1", "CDK2", 1),
    ("CDK2", "DNA_DAMAGE", 1),
    ("ATR", "PKMYT1", 1),
    ("PARP1", "RAD51", 1),
    ("ATM", "BRCA1", 1),
    ("ATM", "RAD51", 1),
    ("PTK2", "AKT1", 1),
    ("PTK2", "SRC", 1),
    ("PTK2", "MAPK1", 1),
    ("EZH2", "CDKN2A", -1),
    ("EZH2", "BCL2L11", -1),
    ("MEN1", "MYC", 1),
]


@dataclass
class CausalSignalingGraphV8(CausalSignalingGraph):
    allele_node_indices: List[int]
    allele_parent_idx: Dict[int, int]   # allele_node_idx -> parent_wt_gene_idx
    edge_src: np.ndarray                # [E] int64 source node indices
    edge_dst: np.ndarray                # [E] int64 target node indices
    edge_sign: np.ndarray               # [E] float32 (+1 or -1)
    edge_prior_w: np.ndarray            # [E] float32 biophysical prior confidence weight

    def permute_edges_degree_preserving(self, seed: int = 42, n_swaps: int = 20000) -> "CausalSignalingGraphV8":
        """Create a degree-preserving randomized null V8 graph for causal topology ablation."""
        rng = np.random.default_rng(seed)
        edges = list(self.raw_edges)
        n = self.num_nodes
        srcs = [e[0] for e in edges]
        dsts = [e[1] for e in edges]
        signs = [e[2] for e in edges]
        weights = self.edge_prior_w.tolist()
        perm_dsts = rng.permutation(dsts).tolist()
        perm_signs = rng.permutation(signs).tolist()
        new_edges: List[Tuple[int, int, int]] = []
        new_weights: List[float] = []
        seen = set()
        for s, d, sg, wt in zip(srcs, perm_dsts, perm_signs, weights):
            if s != d and (s, d) not in seen:
                seen.add((s, d))
                new_edges.append((s, d, int(sg)))
                new_weights.append(float(wt))
        adj_act, adj_inh = _build_normalized_adjacencies(n, new_edges, new_weights)
        return CausalSignalingGraphV8(
            nodes=self.nodes,
            node_to_idx=self.node_to_idx,
            adj_act=adj_act,
            adj_inh=adj_inh,
            raw_edges=new_edges,
            pro_survival_idx=self.pro_survival_idx,
            pro_death_idx=self.pro_death_idx,
            allele_node_indices=self.allele_node_indices,
            allele_parent_idx=self.allele_parent_idx,
            edge_src=np.array([e[0] for e in new_edges], dtype=np.int64),
            edge_dst=np.array([e[1] for e in new_edges], dtype=np.int64),
            edge_sign=np.array([e[2] for e in new_edges], dtype=np.float32),
            edge_prior_w=np.array(new_weights, dtype=np.float32),
        )


def build_signaling_graph_v8(
    extra_drug_targets: Optional[Set[str]] = None,
    rppa_genes: Optional[Set[str]] = None,
    max_base_nodes: int = 450,
    min_curation_effort: int = 3,
) -> CausalSignalingGraphV8:
    """Build the 475-node Phase D allele-specific signed directed causal signaling graph.

    Preserves the exact Phase C base node universe (plus any new Phase D drug targets like PKMYT1),
    then appends the 17 explicit allele-specific mutant oncogene nodes with curated signed edges
    and stores sparse edge index arrays for Upgrade 2's self-pruning signed edge gates!
    """
    base_targets = set(extra_drug_targets or set()) - set(ALLELE_NODES)
    # Build Phase C base graph first to preserve exact base nodes & edges
    base_g = build_signaling_graph(
        extra_drug_targets=base_targets,
        rppa_genes=rppa_genes,
        max_nodes=max_base_nodes,
        min_curation_effort=min_curation_effort,
    )

    # Combine base nodes (sorted) + allele nodes (appended in deterministic order)
    base_nodes = list(base_g.nodes)
    nodes = base_nodes + [a for a in ALLELE_NODES if a not in base_g.node_to_idx]
    node_to_idx = {g: i for i, g in enumerate(nodes)}
    n_nodes = len(nodes)

    # Start with all base edges & weights reconstructed from OmniPath/CollecTRI + canonical
    # Re-extract weights cleanly by starting from base_g.raw_edges
    edge_sign_map: Dict[Tuple[int, int], int] = {}
    edge_wt_map: Dict[Tuple[int, int], float] = {}
    canonical_set = {(s, t) for s, t, _ in CANONICAL_FEEDBACK_EDGES}
    for s_idx, t_idx, sg in base_g.raw_edges:
        sn, tn = base_g.nodes[s_idx], base_g.nodes[t_idx]
        si, ti = node_to_idx[sn], node_to_idx[tn]
        edge_sign_map[(si, ti)] = int(sg)
        edge_wt_map[(si, ti)] = 8.0 if (sn, tn) in canonical_set else 2.5

    # Add allele-specific & Phase D curated signaling edges with strong biophysical weight
    for sn, tn, sg in ALLELE_SIGNALING_EDGES:
        if sn in node_to_idx and tn in node_to_idx:
            si, ti = node_to_idx[sn], node_to_idx[tn]
            if si != ti:
                edge_sign_map[(si, ti)] = int(sg)
                edge_wt_map[(si, ti)] = max(edge_wt_map.get((si, ti), 0.0), 8.0)

    keys_sorted = sorted(edge_sign_map.keys())
    raw_edges = [(s, t, edge_sign_map[(s, t)]) for (s, t) in keys_sorted]
    weights = [edge_wt_map[(s, t)] for (s, t) in keys_sorted]
    adj_act, adj_inh = _build_normalized_adjacencies(n_nodes, raw_edges, weights)

    pro_surv = [node_to_idx[g] for g in PRO_SURVIVAL_NODES if g in node_to_idx]
    pro_death = [node_to_idx[g] for g in PRO_DEATH_NODES if g in node_to_idx]
    allele_indices = [node_to_idx[a] for a in ALLELE_NODES]
    allele_parent_idx = {
        node_to_idx[a]: node_to_idx[ALLELE_PARENT_GENE[a]]
        for a in ALLELE_NODES
        if ALLELE_PARENT_GENE[a] in node_to_idx
    }

    edge_src = np.array([e[0] for e in raw_edges], dtype=np.int64)
    edge_dst = np.array([e[1] for e in raw_edges], dtype=np.int64)
    edge_sign = np.array([e[2] for e in raw_edges], dtype=np.float32)
    edge_prior_w = np.array(weights, dtype=np.float32)

    return CausalSignalingGraphV8(
        nodes=nodes,
        node_to_idx=node_to_idx,
        adj_act=adj_act,
        adj_inh=adj_inh,
        raw_edges=raw_edges,
        pro_survival_idx=pro_surv,
        pro_death_idx=pro_death,
        allele_node_indices=allele_indices,
        allele_parent_idx=allele_parent_idx,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_sign=edge_sign,
        edge_prior_w=edge_prior_w,
    )


def verify_canonical_loops_v8(g: CausalSignalingGraphV8) -> Dict[str, bool]:
    """Verify all 21 Phase C canonical loops + 12 Phase D allele-specific & clinical bypass loops."""
    checks = verify_canonical_loops(g)
    edge_dict = {(g.nodes[s], g.nodes[t]): sg for s, t, sg in g.raw_edges}
    v8_checks = {
        "EGFR -> KRAS_G12C": edge_dict.get(("EGFR", "KRAS_G12C")) == 1,
        "KRAS_G12C -> RAF1": edge_dict.get(("KRAS_G12C", "RAF1")) == 1,
        "KRAS_G12D -> RAF1": edge_dict.get(("KRAS_G12D", "RAF1")) == 1,
        "BRAF_V600E -> MAP2K1": edge_dict.get(("BRAF_V600E", "MAP2K1")) == 1,
        "MAPK1 -| EGFR": edge_dict.get(("MAPK1", "EGFR")) == -1,
        "EGFR -> RAF1": edge_dict.get(("EGFR", "RAF1")) == 1,
        "EGFR_EX19DEL -> ERBB3": edge_dict.get(("EGFR_EX19DEL", "ERBB3")) == 1,
        "MET -> ERBB3": edge_dict.get(("MET", "ERBB3")) == 1,
        "PIK3CA_H1047R -> AKT1": edge_dict.get(("PIK3CA_H1047R", "AKT1")) == 1,
        "ESR1_MUT -> CCND1": edge_dict.get(("ESR1_MUT", "CCND1")) == 1,
        "PKMYT1 -| CDK1": edge_dict.get(("PKMYT1", "CDK1")) == -1,
        "FGFR2_3_ALT -> PIK3CA": edge_dict.get(("FGFR2_3_ALT", "PIK3CA")) == 1,
    }
    checks.update(v8_checks)
    return checks


if __name__ == "__main__":
    ab = pd.read_csv(PHASEC_DIR / "CCLE_RPPA_Ab_info_20180123.csv")
    rppa_genes = {g.strip() for t in ab["Target_Genes"].dropna() for g in str(t).split()}
    g = build_signaling_graph_v8(rppa_genes=rppa_genes, max_base_nodes=450)
    checks = verify_canonical_loops_v8(g)
    print(f"CausalSignalingGraphV8: {g.num_nodes} nodes ({len(g.allele_node_indices)} allele nodes), {g.num_edges} signed edges")
    print(f"Canonical & Allele Loops Passed: {sum(checks.values())}/{len(checks)}")
    for k, v in checks.items():
        if not v:
            print("  FAILED:", k)
