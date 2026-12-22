# CausalSim

**A biologically-constrained neural simulator for predicting cancer drug-combination response — that generalizes to drug pairs it has never seen.**

CausalSim predicts how a cancer cell line responds to a *combination* of two drugs. Unlike standard ML models that memorize patterns in drugs they were trained on, CausalSim routes each drug through a **real map of human cell signaling**, so it extrapolates to drug pairs that appear nowhere in training — the regime that actually matters for discovery.

On strict, leakage-free held-out splits it beats XGBoost, LightGBM, DeepSynergy, and Ridge, and on a **separate experimental validation screen** its top-ranked picks hit real synergy at **~4.5× the random base rate**.

> **Honest scope up front:** every number here is *retrospective and computational*. CausalSim is validated against real public experimental datasets, but it has **never been tested prospectively at a wet-lab bench**, and its ground truth is **cancer cell lines**, not human patients. See [Limitations](#limitations). This repository is released as research code, not clinical or commercial software.

---

## Table of contents
- [The idea](#the-idea)
- [Architecture](#architecture)
- [Training data](#training-data)
- [Results](#results)
- [The sim-to-real benchmark](#the-sim-to-real-benchmark)
- [ADMET-Gym (companion module)](#admet-gym-companion-module)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Reproducing](#reproducing)
- [Data access & licensing](#data-access--licensing)
- [Citation & license](#citation--license)

---

## The idea

Standard synergy models (gradient-boosted trees, DeepSynergy-style MLPs) treat a drug as a bag of chemical features and learn a function from `(features_A, features_B, cell_features) → synergy`. They are excellent at interpolating within the drugs they have seen and **fall apart on new drugs**, because nothing constrains them to the underlying biology.

CausalSim takes the opposite approach. It encodes a **signed signaling network** of ~470 proteins/genes (wired from the [OmniPath](https://omnipathdb.org/) interaction database), places each drug onto the specific nodes it actually binds (via measured or predicted drug–target affinities), and **propagates the perturbation through the network** for a few steps before reading out a predicted change in cell viability. Because a new drug enters the model through *its binding targets in a fixed, known biology graph*, the model can reason about drugs it never saw in training.

This is why the headline result isn't "high accuracy" — it's **generalization to unseen drug pairs**, which is the honest test of whether a model learned biology or memorized a dataset.

---

## Architecture

![How CausalSim works: cell-state omics and a drug feed a signed cell-signaling graph; the drug inhibits its target, the signal propagates through known biology with mutant-allele isolation, and the model reads out a predicted combination synergy.](docs/figures/architecture.svg)

*A drug perturbs its target inside a signed map of cell signaling; the effect propagates through known biology (5 steps), with hard constraints like mutant-allele isolation, to a calibrated synergy prediction.*

CausalSim (`CausalSignalingSimulatorV8`, [`simulator/model_v8.py`](simulator/model_v8.py)) is a **graph neural network with hard biological constraints**, not a hand-derived system of ODEs (the "ODE" label in some earlier docs is a simplification). What makes it mechanistic is that the biology is baked in as constraints the network *cannot* violate:

| Component | What it is | Why it matters |
|---|---|---|
| **Signed interaction graph** | ~467 nodes, edges from OmniPath with activate/inhibit signs; learnable, prunable edge weights over a fixed topology prior | Signal only flows along known biology; the model can't invent fake pathways to fit the data |
| **Per-node cell state** | 13-dim features per node: RNA, copy number, mutation (hotspot/damaging), CRISPR dependency, RPPA total/phospho protein, ProCan proteomics, allele mask + observation masks | The same drug acts differently in different genetic backgrounds |
| **Drug → target binding** | Each drug perturbs only the nodes it binds, by measured pIC50 (+ a cold-start DTI blend for unseen molecules), with an activation/inhibition sign | New drugs generalize through their targets rather than through memorized fingerprints |
| **Mutant-allele isolation** | 17 explicit mutant-oncogene nodes (`KRAS_G12C/D/V/R/Q61`, `NRAS_Q61`, `BRAF_V600E`, …); an `allele_mask` gates activity so an allele-specific drug mathematically cannot affect the wrong allele | A KRAS-G12C inhibitor has provably zero effect on a G12D tumor — a guarantee a black-box model can't make |
| **Multi-step damped propagation** | 5 iterative signed-propagation steps (`dynamics_mode="damped_eq"`) toward a damped equilibrium | Captures downstream/indirect pathway effects of a perturbation |
| **ESM-2 node embeddings** | Frozen 480-dim protein-sequence embeddings projected into each node's positional encoding | Lets the graph place proteins it has limited data on |
| **5-seed ensemble + calibration** | 5 independently-seeded models; split-conformal 90% intervals; Platt probability calibration; epistemic std as an uncertainty signal | Gives honest uncertainty and a conservative lower bound for ranking |

The model obeys exact physical laws that are unit-tested as **mechanistic trust gates**: zero dose ⇒ exactly zero predicted effect; a nonsense/zero-target drug ⇒ zero effect; mutant-allele isolation; and counterfactual consistency under simulated CRISPR knockouts.

---

## Training data

CausalSim v9.0 is trained on **415,685 real drug-combination experiments** pooled across **five independent consortia**, plus cell-line multi-omics and proteomics:

- **GDSC** (Genomics of Drug Sensitivity in Cancer) — combination screens
- **Merck / O'Neil 2016** — Loewe synergy screen
- **AstraZeneca–Sanger DREAM** challenge screen
- **NCI-ALMANAC** — large NCI combination screen (+18,084 rows over v8.2's 397,601)
- **Bashi 2024** — pan-cancer combination matrix
- **Cell context:** DepMap (RNA, CN, mutations, CRISPR), PRISM, RPPA, ProCan-DepMapSanger proteomics
- **Human alignment:** 3,417 TCGA patient tumor profiles (8 tumor types), CORAL-aligned from cell lines for patient-stratification experiments

All datasets are third-party and **not redistributed here** — see [Data access & licensing](#data-access--licensing).

---

## Results

All comparisons use **strict, leakage-free splits** and **cluster-bootstrap confidence intervals / p-values** (clustering by drug pair or cell line so the significance test isn't inflated by correlated rows). Baseline numbers are in [`docs/BENCHMARKS_FULL.md`](docs/BENCHMARKS_FULL.md).

![CausalSim master leaderboard vs ML baselines](docs/figures/leaderboard.png)

### Beats standard ML on every split

| Split | n | Metric | CausalSim | Best baseline | Δ | p |
|---|---|---|---|---|---|---|
| **R2** — 5-fold leave-**pair**-out | 69,235 | Pearson r | **0.5108** | XGBoost 0.4603 | **+0.0506** | **0.0005** |
| | | AUROC | **0.8109** | XGBoost 0.7733 | +0.0376 | **0.0005** |
| **R3A** — 5-fold leave-**drug**-out | 125,340 | Pearson r | **0.3940** | XGBoost 0.3748 | +0.0193 | 0.018 |
| **R3A_unseen2** — **double-unseen** drug pairs | 13,130 | Pearson r | **0.3176** | XGBoost 0.2168 | **+0.1008 (+46.5%)** | **0.0005** |
| | | | | DeepSynergy MLP 0.1842 | **+0.1334 (+72.4%)** | **0.0005** |
| **R3B** — 8 flagship unseen-drug LODO | 22,911 | Pearson r | **0.4629** | — | beats XGBoost **8/8 drugs** | **0.0005** |

**The takeaway:** the harder and more out-of-distribution the split (the more the test drugs are *unseen*), the larger CausalSim's advantage over feature-based ML — exactly the signature of a model that learned transferable biology rather than dataset-specific shortcuts.

### Mechanistic trust gates (all pass)
- Exact zero-dose and zero-target laws (prediction identically 0)
- Exact mutant-allele isolation (G12C drug ⇏ G12D effect)
- CRISPR-knockout counterfactual consistency
- **0.956 AUROC** separating 26 known-truth clinical regimens (positives vs allele/negative controls)

---

## The sim-to-real benchmark

The practical question for a wet lab: *"if I can only run K combination experiments, how many real hits do I get if CausalSim picks them?"*

[`simulator/benchmark_sim2real.py`](simulator/benchmark_sim2real.py) answers this on **44,216 held-out experiments** across four datasets whose **synergy labels are real experimental measurements, not model output**:

- **Sanger GDSC Validation** — a *physically separate screen* from the GDSC Original training data (the model is trained on Original, evaluated on Validation)
- **Merck/O'Neil 2016**, **AstraZeneca–Sanger DREAM** — external consortia
- **26 known-truth clinical regimens**

**Headline:** on the held-out GDSC Validation screen, CausalSim's top-20 ranked combinations hit real synergy at **4.47× the random base rate**.

> **A caveat I want to be explicit about:** the repo also reports a "Safe & Efficacious Hit Rate" of 85% vs 17.5% for a naive baseline. That metric mixes in the model's *own* uncertainty/toxicity filters, which structurally penalizes the unfiltered baseline — so it overstates the gap. **The honest, defensible number is the ~4.5× raw enrichment**, and that's what I lead with. The code for both is included so you can check.

---

## ADMET-Gym (companion module)

A separate, standard piece: [`simulator/biogym/admet_engine.py`](simulator/biogym/admet_engine.py) trains a stacked ensemble (LightGBM + XGBoost + residual MLP, ChemBERTa + RDKit features) to predict **23 ADMET endpoints** (hERG, DILI, AMES, BBB, CYP3A4/2D6/2C9, …) with conformal uncertainty.

On the **22 official frozen TDC scaffold splits** (5-seed), it beats published **RDKit2D+MLP on 20/22** and **Chemprop on 17/22**. This is solid, reproducible engineering — but ADMET on TDC is a **crowded commodity benchmark**, not a novel contribution. It's included because it's a useful safety filter, not because it's a moat.

---

## Limitations

Read this before citing any number above.

- **Retrospective only.** Zero prospective wet-lab validation. Nothing here has been tested at a bench by the author.
- **Ground truth is cell lines.** CausalSim is trained and validated on cancer *cell-line* data. Cell lines are precisely the preclinical models that often fail to predict human response, so strong cell-line performance does **not** imply clinical translation. The model inherits the translational gap of its training data.
- **Unseen *proteins* are still hard.** The cold-start DTI component is good on new molecules against *known* targets (r ≈ 0.74) but weak on truly unseen proteins (r ≈ 0.30).
- **The broader "BioGym" modules in this repo are experimental.** The `simulator/biogym/` package contains additional prototypes (pan-disease repurposing, de-novo generation, PK-PD, a cell foundation-model bridge) that are **not** at the same level of validation as the core simulator. Treat them as research scaffolding.
- **This is solo research code.** Expect rough edges, repo-relative paths, and version sprawl (v7→v9.1).

---

## Repository layout

```
simulator/
  model_v8.py            # CausalSim: the biologically-constrained GNN
  graph_v8.py            # signed signaling graph construction (OmniPath prior)
  data_v8.py             # harmonized multi-consortium data bundle
  train_v8.py            # training loop, ensembling, calibration
  oracle_v8.py           # 5-seed inference ensemble + conformal intervals
  causalgym.py           # Gym-style decision environment over the simulator
  benchmark_sim2real.py  # held-out wet-lab transfer benchmark
  run_benchmark.py       # leakage-free split evaluation vs ML baselines
  run_baselines.py       # XGBoost / LightGBM / DeepSynergy / Ridge baselines
  biogym/                # experimental modules (ADMET-Gym, DTI, PK-PD, …)
docs/
  BENCHMARKS_FULL.md     # full result tables and methodology
```

## Reproducing

CausalSim needs the third-party datasets, which you must obtain yourself (see below), plus the trained checkpoints (not redistributed — retrain with `train_v8.py`).

```bash
pip install -r requirements.txt
export CAUSALSIM_ROOT=/path/to/your/data-root   # paths in the code are repo-relative by default
# place datasets under data_external/ (see DATA.md), then:
python -m simulator.run_benchmark      # leakage-free evaluation vs baselines
python -m simulator.benchmark_sim2real # sim-to-real wet-lab transfer
```

## Data access & licensing

**No third-party data or model weights are included in this repository.** You must download each dataset from its source and comply with its license. See [`DATA.md`](DATA.md) for links. Summary of terms:

- **DepMap / PRISM** — CC BY 4.0 (attribution)
- **NCI-ALMANAC** — public (US NCI)
- **ChEMBL** — CC BY-SA 3.0
- **TDC** — permissive, per-dataset
- **GDSC** — free for academic/non-commercial use; do not redistribute bulk data
- **TCGA** — open-access tier only (no controlled-access germline data is used)
- **AstraZeneca–Sanger DREAM**, **O'Neil 2016**, **Bashi 2024** — per original publication / challenge terms
- **ESM-2** — MIT (Meta)

If you are a data provider and believe something here is out of line with your terms, please open an issue.

## Citation & license

Code is released under the **MIT License** (see [`LICENSE`](LICENSE)). The trained models, datasets, and any derived biological claims are **not** covered by MIT and are subject to the upstream data licenses above.

```bibtex
@software{hajari_causalsim_2026,
  author  = {Hajari, Arad},
  title   = {CausalSim: a biologically-constrained neural simulator for cancer drug-combination response},
  year    = {2026},
  url      = {https://github.com/AradHajari/causalsim}
}
```

Built and maintained by [Arad Hajari](https://github.com/AradHajari). Issues and corrections welcome.
