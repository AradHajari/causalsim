# Data access

CausalSim is trained and evaluated on third-party datasets that are **not redistributed** in this repository, for both licensing and size reasons (~28 GB raw). Download each from its source and comply with its license. Place files under `data_external/` (paths in the code are repo-relative; override the root with the `CAUSALSIM_ROOT` environment variable).

| Dataset | Use | Source | License / terms |
|---|---|---|---|
| **GDSC** (combination screens + GDSC Validation) | Core training + held-out validation | https://gdsc.cancerrxgene.org/ | Free for academic / non-commercial use; do not redistribute bulk data |
| **DepMap 24Q4** (RNA, CN, mutations, CRISPR) | Cell-line context | https://depmap.org/portal/download/ | CC BY 4.0 |
| **PRISM** (19Q4 / 24Q2) | Drug sensitivity | https://depmap.org/portal/ | CC BY 4.0 |
| **Merck / O'Neil 2016** | External synergy screen | O'Neil et al., *Mol Cancer Ther* 2016 (supplementary) | Per publication terms |
| **AstraZeneca–Sanger DREAM** | External synergy screen | https://www.synapse.org/ (DREAM challenge) | Challenge data use terms (registration) |
| **NCI-ALMANAC** | Combination training | https://wiki.nci.nih.gov/display/NCIDTPdata/NCI-ALMANAC | Public (US NCI) |
| **Bashi 2024** | Pan-cancer combination matrix | Per publication | Per publication terms |
| **ProCan-DepMapSanger** | Proteomics | https://cell-model-passports.sanger.ac.uk/ | Per source terms |
| **TCGA** | Patient alignment (open-access tier only) | https://portal.gdc.cancer.gov/ | Open-access tier only — no controlled-access germline data |
| **ChEMBL 37** | DTI training | https://www.ebi.ac.uk/chembl/ | CC BY-SA 3.0 |
| **TDC (Therapeutics Data Commons)** | ADMET benchmarks | https://tdcommons.ai/ | Permissive, per-dataset |
| **ESM-2** | Protein node embeddings | https://github.com/facebookresearch/esm | MIT (Meta) |

## Trained checkpoints

The 5-seed CausalSim ensembles, ADMET models, and DTI weights are **not** distributed (they are derived from the licensed data above). Retrain with:

```bash
python -m simulator.train_v8        # core CausalSim ensemble
python -m simulator.biogym.train_admet_gym   # ADMET-Gym
```

If you only want to inspect the method and benchmark code, no data is required — read `simulator/model_v8.py`, `simulator/benchmark_sim2real.py`, and `docs/BENCHMARKS_FULL.md`.
