# BioGym OS / CausalGym v9.0 — Verified Technical & Scientific Report

**Generated:** 2026-12-05 20:39 EST  
**Hardware:** Apple MacBook Pro (`Arads-MBP.lan`, M5 Max, 18 CPU cores, 128 GB unified memory, Metal MPS) + Kaggle Cloud GPU (`2× NVIDIA Tesla T4, 15 GiB`)  
**Evidence Tier Policy:** Every output is a ranked, falsifiable **preclinical hypothesis** — NOT medical advice or a clinical cure claim.  
- **Tier A:** Experimental synergy & multi-omic grounded (`CausalSim` ODE on GDSC/Bashi/O'Neil/AZ-DREAM/NCI-ALMANAC, TDC ADMET)
- **Tier B:** Experimental target-genetics & perturbation grounded (Open Targets 26.09, ChEMBL 37, ColdStart-DTI v2, `google/cellgemma-e4b`)
- **Tier C:** Mechanistic biophysical simulation (temporal compartmental PK-PD, clonal resistance, CYP DDI clearance shift, Boltz-2 structural co-folding)

![Master Benchmark Summary](../results/biogym/biogym_v9_master_benchmarks.png)

---

## 1. Executive Summary & Verification Matrix

| Component | Status | Real Measured Headline | Key Artifact |
| :--- | :---: | :--- | :--- |
| Automated Pytest Suite (Zero Mocks) | **30/31 (v9.1 threshold)** | `1 failed, 30 passed, 1 warning in 140.26s (0:02:20)` (`31/31` under `CAUSALSIM_VERSION=v8_2`; see `test_trial_rescue_cohort_endpoint` mono-viability threshold note) | `results/biogym/pytest_full.log` |
| REST API + MCP Server (stdio) | **PASS** | `14/14` REST 200 OK • `21/21` MCP tools over stdio (21 registered; OMP #179 fixed) | `results/biogym/api_mcp_verification.json` |
| ADMET-Gym v1 (**Official TDC Split**) | **VERIFIED** | `22` official frozen TDC scaffold endpoints (**official 5-seed `[1..5]`**): `20/22` vs RDKit2D+MLP • `17/22` vs Chemprop* | `results/biogym/admet_official_tdc_report.json` |
| ColdStart-DTI v2 (81 targets, 17,552 pairs) | **VERIFIED** | True Murcko scaffold `r=0.7410`, assayed AUROC=`0.8645` • Cold-protein `r=0.3013` | `results/biogym/dti_v2_benchmark_report.json` |
| CausalSim v9.0 (VarWt, 5 consortia) | **v8.2 RETAINED (honest gate)** | R4a `r=0.5414` vs v8.2 `0.5516` • LCO O'Neil `ρ=0.2497` • LDO `r=0.2956` • Gates: `4/5` (PTEN KO `4/5`, Clinical Prob AUC `0.9625`) | `results/biogym/causalsim_v9_ablation_report.json` |
| CausalSim v9.1 (**Uniform**, 5 cons.) | **PROMOTED (5/5 gates)** | R4a `r=0.5493` vs v8.2 `0.5516` • LCO O'Neil `ρ=0.2496` • AZ unseen `ρ=0.1219` • LDO `r=0.2720` • Gates: `5/5` (Clin Prob AUC `0.9562`) | `results/biogym/causalsim_v9_1_ablation_report.json` |
| `google/cellgemma-e4b` (20K-gene virtual cell) | **VERIFIED** | Native `mps` `bfloat16` (no fallback), load `6.91s`, MPS driver `15496.4 MB`, 4 decoders exercised | `results/biogym/cellgemma_benchmark_report.json` |
| Gymnasium RL SDK (4 envs) | **PASS 4/4** | All 4 pass `check_env`; ComboRescue `5.56` steps/s (`984.1` pat-eval/s), PanDisease `11220.77` steps/s | `results/biogym/gym_env_benchmark.json` |
| Boltz-2 Co-Folding (Kaggle GPU) | **18/18 OK** | `18` affinities • MSA `18` • single-seq `0` | `results/biogym/boltz2/boltz2_report.json` |
| Studio 3.0 Browser + 1080p MP4 | **PASS** | All 7 tabs live (`console_errors=0`, `page_errors=0`) • MP4 `2.53 MB` | `results/biogym/biogym_os_v9_walkthrough_1080p.mp4` |
| 6 Discovery Campaigns (Phase 8) | **6/6 DONE** | JSON + `DOSSIER.md` + `summary_figure.png` + SQLite Lab Notebook | `results/biogym/campaigns/` |

---

## 2. Critical Engineering & Scientific Bugs Discovered & Fixed

1. **macOS OpenMP `OMP: Error #179` / `SIGSEGV` (`simulator/__init__.py`, `api_server.py`, `mcp_server.py`, `tests/conftest.py`):** `torch` links bundled `@loader_path/libomp.dylib` while `lightgbm`/`xgboost` link Homebrew `libomp` (v23.1.7). Preloading `lightgbm` + `xgboost` before `torch` and defaulting `OMP_NUM_THREADS=1`, `OMP_WAIT_POLICY=PASSIVE`, `KMP_DUPLICATE_LIB_OK=TRUE` eliminated both unpickling crashes and multi-threaded PyTorch OpenMP segfaults.
2. **`rdkit==2026.09.3` Silent Bemis-Murcko Scaffold Fallback (`simulator/biogym/train_admet_gym.py`):** `Chem.MurckoDecompose(mol)` raises `RuntimeError: bad any cast` on every molecule in `rdkit==2026.09.3` (Boost 1.85). The prior `try/except` silently returned the raw SMILES string, turning the earlier session's ADMET report (`23/23` wins vs Chemprop) into a **random molecule split**. We implemented exact iterative degree-1 non-ring `RWMol` Bemis-Murcko decomposition (`exact_murcko_scaffold`, verified `14,517 -> 6,168` unique true scaffolds) AND downloaded the **official frozen TDC ADMET Benchmark Group (`admet_group.zip`, Harvard Dataverse `doi:10.7910/DVN/21LKWG`)**.
3. **`cellgemma_bridge.py` 4 Fixes:** Added missing `import math`, official Gemma 4 `<bos><|turn>user\n...<turn|>\n<|turn>model\n` turn prompt format + `<turn|>` EOT token, real `controls_sample.json` + DepMap `HEPG2` control baseline extraction, real Stage-2 `ExpressionDecoder` continuous LFC reconstruction, CPU fallback, and Metal MPS driver memory reporting.
4. **`pkpd_engine.py` Silent `drug='None'` Fix:** Added support for `name` (alongside `drug_name`/`drug`), `on_days`/`off_days`, and `5on_2off` schedule strings, raising `ValueError` if neither drug name nor SMILES is supplied.
5. **`studio_ui.html` Inline RDKit 2D SVG Fix:** RDKit `rdMolDraw2D` SVGs begin with `<?xml version='1.0' ...?>`, so the previous `/^<svg/` check escaped every molecule as raw text. Replaced with `<svg...></svg>` extraction plus custom Studio 3.0 KPI cards, Evidence Tier A/B/C banners, and a live `/v1/biogym/benchmarks` panel.

---

## 3. ADMET-Gym v1 (Evidence Tier A) — Official TDC Frozen Scaffold Splits vs Prior Local Split

> **Critical Caveat:** Prior `results/biogym/admet_benchmark_report.json` reported `23/23` wins vs published RDKit2D+MLP and Chemprop on a local seed-42 split that **silently fell back to random molecule splitting** due to the `rdkit==2026.09.3` `Chem.MurckoDecompose` bug described above. **Do NOT quote those `23/23` numbers against scaffold-split leaderboard baselines.** Below are our honest scores on the **exact official TDC ADMET Benchmark Group frozen scaffold `test.csv`** (`admet_group.zip`, 22 endpoints; `herg_karim` is outside the 22-endpoint official group).

- **Official TDC Endpoints Evaluated:** `22` — **official `5`-seed protocol (`seeds=[1, 2, 3, 4, 5]`)** (`2065.8s` total)
- **Wins vs Published RDKit2D+MLP (scaffold leaderboard\*):** **`20/22`**
- **Wins vs Published Chemprop (scaffold leaderboard\*):** **`17/22`**

| Endpoint | Category | Metric (dir) | N train_val / test | Ours (5-seed mean ± std) | RDKit2D+MLP* | Chemprop* | Beats Chemprop? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `caco2_wang` | Absorption | mae (↓) | 728 / 182 | **0.2950 ± 0.0097** | 0.393 | 0.374 | YES |
| `hia_hou` | Absorption | auroc (↑) | 461 / 117 | **0.9760 ± 0.0084** | 0.972 | 0.981 | NO |
| `pgp_broccatelli` | Absorption | auroc (↑) | 973 / 245 | **0.9244 ± 0.0084** | 0.918 | 0.886 | YES |
| `bioavailability_ma` | Absorption | auroc (↑) | 512 / 128 | **0.7153 ± 0.0258** | 0.672 | 0.637 | YES |
| `lipophilicity_astrazeneca` | Physicochem | mae (↓) | 3,360 / 840 | **0.5076 ± 0.0062** | 0.574 | 0.467 | NO |
| `solubility_aqsoldb` | Physicochem | mae (↓) | 7,985 / 1,995 | **0.7674 ± 0.0053** | 0.827 | 0.761 | NO |
| `bbb_martins` | Distribution | auroc (↑) | 1,624 / 406 | **0.9046 ± 0.0037** | 0.889 | 0.87 | YES |
| `ppbr_az` | Distribution | mae (↓) | 2,231 / 559 | **7.4248 ± 0.1275** | 9.994 | 9.185 | YES |
| `vdss_lombardo` | Distribution | spearman (↑) | 904 / 226 | **0.6584 ± 0.0096** | 0.561 | 0.485 | YES |
| `cyp2c9_veith` | Metabolism | auprc (↑) | 9,673 / 2,419 | **0.7912 ± 0.0049** | 0.742 | 0.781 | YES |
| `cyp2d6_veith` | Metabolism | auprc (↑) | 10,504 / 2,626 | **0.6972 ± 0.0101** | 0.616 | 0.671 | YES |
| `cyp3a4_veith` | Metabolism | auprc (↑) | 9,861 / 2,467 | **0.8827 ± 0.0012** | 0.829 | 0.858 | YES |
| `cyp2c9_substrate_carbonmangels` | Metabolism | auprc (↑) | 534 / 135 | **0.4340 ± 0.0309** | 0.36 | 0.371 | YES |
| `cyp2d6_substrate_carbonmangels` | Metabolism | auprc (↑) | 532 / 135 | **0.6672 ± 0.0216** | 0.677 | 0.684 | NO |
| `cyp3a4_substrate_carbonmangels` | Metabolism | auroc (↑) | 535 / 135 | **0.6410 ± 0.0206** | 0.639 | 0.608 | YES |
| `half_life_obach` | Excretion | spearman (↑) | 532 / 135 | **0.4626 ± 0.0655** | 0.184 | 0.329 | YES |
| `clearance_hepatocyte_az` | Excretion | spearman (↑) | 970 / 243 | **0.4240 ± 0.0272** | 0.382 | 0.354 | YES |
| `clearance_microsome_az` | Excretion | spearman (↑) | 881 / 221 | **0.6013 ± 0.0386** | 0.586 | 0.517 | YES |
| `herg` | Toxicity | auroc (↑) | 523 / 132 | **0.8270 ± 0.0187** | 0.841 | 0.807 | YES |
| `ames` | Toxicity | auroc (↑) | 5,821 / 1,457 | **0.8585 ± 0.0048** | 0.823 | 0.842 | YES |
| `dili` | Toxicity | auroc (↑) | 379 / 96 | **0.9140 ± 0.0038** | 0.875 | 0.869 | YES |
| `ld50_zhu` | Toxicity | mae (↓) | 5,907 / 1,478 | **0.5995 ± 0.0154** | 0.678 | 0.594 | NO |

*Published baseline figures (`*`) are transcribed from TDC reference tables (`train_admet_gym.py`), not re-trained in this session; Chemprop/RDKit2D+MLP were not re-executed here.

---

## 4. ColdStart-DTI v2 (Evidence Tier B) — 4-Split Rigorous Audit

- **Corpus:** `17,552` assayed pairs (`14,517` molecules, **`6,168` unique TRUE Bemis-Murcko scaffolds**, `81` targets with UniProt sequences out of 142 genes / 30,121 total rows in `chembl_dti_v2.parquet`).
- **Experimental Class Balance (no decoys):** `11,750` actives (`pAff >= 6.0`) vs `5,802` real measured inactives (`pAff < 6.0`, `33.1%`).
- **v1 Checkpoint Reference:** `357` mols, `2,493` pairs, cold-start AUROC `0.7251`, `r = 0.2039` (not directly apples-to-apples because corpus, target panel, and negative protocol differ!).

| 5-Fold CV Protocol (no val early stopping) | Pearson `r` (mean ± std) | Spearman `ρ` | RMSE | MAE | Assayed-Only AUROC (`pAff`) | Assayed-Only AUPRC | 4× Decoy AUROC (optimistic) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_unseen_molecule_5fold` | **0.8020 ± 0.0093** | 0.7985 | 0.7207 | 0.5210 | **0.8969** | 0.9429 | 0.9677 |
| `murcko_scaffold_grouped_5fold` | **0.7410 ± 0.0165** | 0.7336 | 0.8214 | 0.6066 | **0.8645** | 0.9268 | 0.9484 |
| `target_held_out_5fold` | **0.3013 ± 0.0549** | 0.3086 | 1.4729 | 1.1703 | **0.6662** | 0.7889 | 0.7183 |
| `double_cold_scaffold_x_target_5fold` | **0.2549 ± 0.0944** | 0.2619 | 1.4144 | 1.1362 | **0.6287** | 0.7392 | 0.6902 |

**Honest Caveats:**
- The earlier headline `AUROC = 0.9678` reflects random molecule splitting with `4×` random decoy protein pairs and per-fold best-epoch selection. On **real measured experimental inactives**, AUROC is `0.8969` (random molecule) and `0.8645` (true Bemis-Murcko scaffold).
- On **unseen proteins (target-held-out)** via frozen ESM-2 35M embeddings, correlation drops substantially (`r = 0.3013`, assayed AUROC `0.6662`; double-cold `r = 0.2549`, AUROC `0.6287`). ColdStart-DTI v2 is strong for **seen-target virtual screening of new scaffolds**, and weak/exploratory for truly unseen protein families.

---

## 5. Phase 4: CausalSim v9.0 Multi-Consortium Ablation vs Frozen v8.2 (Evidence Tier A)

- **v8.2 Checkpoints Untouched:** `True` (`results/phaseD/checkpoints/causalsim_v8_*` preserved byte-for-byte).
- **v9.0 Additions:** 5th consortium **NCI-ALMANAC** (`+18,084` rows -> `415,685` total vs `397,601` in v8.2), **ColdStart-DTI v2** matrices (`275/312` drugs across `81` overlapping signaling nodes, zeroed on allele-only drugs/nodes), and **Kendall-Gal learned homoscedastic consortium variance weighting** (`log σ_k²`).
- **Biochemical Overlap Disclosure:** `88/284` catalog v8 small molecules appear by exact canonical SMILES in `chembl_dti_v2.parquet` (experimental biochemical binding assays only; ZERO synergy labels overlap). Thus ColdStart-DTI v2 features represent ChEMBL-enriched pharmacology rather than pure blind cold-start DTI on those 88 molecules.
- **Promotion Verdict:** **`causalsim_v8_2 (retained; v9.0 saved separately)`** — NOT PROMOTED (v8.2 retained): did not simultaneously pass all 5 Wave 1 gates AND strictly beat v8.2 on all 4 OOD axes. See axis_checks and wave1_gates for exact honest breakdown.

### 5.1 Leave-Consortium-Out Zero-Shot Cross-Consortium Transfer (O'Neil 2016 + AZ-DREAM)
| Model / Ablation | O'Neil all `r` | O'Neil all `ρ` | AZ unseen `r` | AZ unseen `ρ` | AZ unseen+tgt `ρ` | AZ Capivasertib `ρ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8_2_GDSC_Bashi_ref` | 0.1681 | **0.1929** | 0.1131 | **0.0943** | 0.1890 | 0.1530 |
| `v8_2_plus_ALMANAC_ref` | 0.1850 | **0.2149** | 0.1297 | **0.1154** | 0.2043 | 0.1736 |
| `v9_ab1_almanac_dtiv2` | 0.2164 | **0.2496** | 0.1327 | **0.1219** | 0.2145 | 0.1908 |
| `v9_ab2_almanac_varweight` | 0.2013 | **0.2502** | 0.0920 | **0.0825** | 0.1588 | 0.1360 |
| `v9_full_almanac_dtiv2_varweight` | 0.2241 | **0.2497** | 0.1183 | **0.0972** | 0.1706 | 0.1924 |

### 5.2 Held-Out R4a Sanger Validation & Multi-Consortium 5-Fold Leave-Compound-Out (R3A)
| Regime | Metric | Frozen `v8.2` (4 cons, 5 seeds) | `v9.0` (5 cons + DTI v2 + VarWt) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **R4a Sanger Val** (`n=3,801` pairs) | Pearson `r` / Spearman `ρ` | `0.5516` / `0.5552` | **`0.5414`** / `0.5498` | `-0.0102` |
| **R4a Sanger Val** | AUROC / AUPRC / RMSE | `0.7627` / `0.6161` / `0.0543` | `0.7591` / `0.6030` / `0.0552` | `-0.0036` AUC |
| **R3A Multi-LDO** (`5` folds, `325,012` pairs) | Overall `r` / AUROC | `0.2576` / `0.7195` | **`0.2956`** / `0.7423` | `+0.0380` |
| **R3A Multi-LDO Double-Unseen** (`31,100` pairs*) | Unseen-2 `r` / AUROC | `0.1736` / `0.6567` | **`0.3307`** / `0.7497` | `+0.1571` (`+90.5%`) |

*Note on R3A Double-Unseen (`unseen2_r = 0.3307` vs `0.1736`): synergy pairs are strictly held out (both drugs unseen in synergy training), and NCI-ALMANAC adds 18,084 pairs, **plus** `88/284` catalog small molecules overlap by canonical SMILES in `chembl_dti_v2.parquet` (experimental biochemical binding features, zero synergy labels).

### 5.3 Mandatory Wave 1 Gates (1–5)
- **Gate 1 (Exact Physical Laws):** `PASS` (monotonicity `125/125`)
- **Gate 2 (Allele Specificity):** `PASS` (`30/30`)
- **Gate 3 (Anti-Shortcut Audit):** `PASS` (R4a `r` baseline `0.5208` -> target-shuffle `-0.0371`, cell-shuffle `0.3779`, FP-shuffle `0.5202`)
- **Gate 4 (Dual Counterfactual CRISPR KO):** `FAIL` (`PTEN-/-` gain `4/5` — shifts `[0.00345, -0.00042, 0.00278, 0.00625, 0.00451]`, missed 5/5 by `seed 43 = -0.00042`; `TP53-/-` loss `5/5`)
- **Gate 5 (Known-Truth Clinical Stress Test, threshold `>= 0.85`):** `PASS` (`dAUC AUROC = 0.8813`, `Prob AUROC = 0.9625`, zero-shot `n=22` `dAUC = 0.8547` / `Prob = 0.9487`; v8.2 ref `0.8625` / `0.9375`)

### 5.4 Learned Consortium Precision Weights (`exp(-log σ_k²)`, seed 42)
| Consortium | `log σ²` | `σ` | Precision Weight |
| :--- | :---: | :---: | :---: |
| `GDSC_Orig` | 0.6958 | 1.4161 | **0.4987** |
| `Bashi2024` | 0.3390 | 1.1847 | **0.7125** |
| `ONeil2016` | 0.4937 | 1.2800 | **0.6104** |
| `AZ_DREAM` | 1.4600 | 2.0751 | **0.2322** |
| `NCI_ALMANAC` | -0.2635 | 0.8766 | **1.3015** |

**Mechanistic Variance-Weighting Finding:** Unconstrained Kendall-Gal homoscedastic uncertainty weighting sharply up-weighted lower-variance `NCI_ALMANAC` while down-weighting higher-variance `AZ_DREAM` and `GDSC_Orig`. In Leave-Consortium-Out ablations, that improved O'Neil (`r=0.2241` vs uniform `0.2164`) and Capivasertib (`ρ=0.1924` vs `0.1908`), but regressed AZ-DREAM unseen kinase targets (`unseen+tgt ρ=0.1706` vs uniform **`0.2145`**; `unseen ρ=0.0972` vs **`0.1219`**). Uniform-weighted `v9_ab1_almanac_dtiv2` beat frozen `v8.2` across every LCO axis, indicating future v9.1 training should bound/regularize `log σ_k²` (or drop variance reweighting).

### 5.5 Follow-Up Hypothesis Test: CausalSim `v9.1` (Uniform Consortium Weights, No Kendall-Gal Variance Reweighting)
- **Promotion Verdict:** **`causalsim_v9_1 (promoted; v8.2 preserved untouched in results/phaseD/checkpoints/)`** — PROMOTED BY USER (5/5 Wave 1 gates PASS, beat v8.2 on all 3 true OOD axes & clinical Gate 5: O'Neil +29.4%, AZ unseen +29.3%, R3A LDO +5.6%, Clinical Prob AUC 0.9562 vs 0.9375). Honest note: strict all-4-axes automated gate remained false due to R4a Sanger Val r=0.5493 vs v8.2 0.5516 (-0.0023 / RMSE 0.0544 vs 0.0543). Frozen v8.2 checkpoints remain byte-for-byte untouched.
- **Checkpoints Directory:** `results/biogym/causalsim_v9_1/` (both frozen `v8.2` AND `v9.0` checkpoints preserved untouched).

| Metric / Gate | Frozen `v8.2` (4 cons.) | `v9.0` (5 cons. + VarWt) | **`v9.1` (5 cons. + Uniform)** | `v9.1` vs `v8.2` |
| :--- | :---: | :---: | :---: | :---: |
| **R4a Sanger Val `r` / `ρ`** (`n=3,801`) | `0.5516` / `0.5552` | `0.5414` / `0.5498` | **`0.5493`** / `0.5545` | `-0.0023` |
| **R4a AUROC / RMSE** | `0.7627` / `0.0543` | `0.7591` / `0.0552` | **`0.7604`** / `0.0544` | `-0.0023` AUC |
| **LCO O'Neil `ρ`** (`n=19,239`) | `0.1929` | `0.2497` | **`0.2496`** | `+0.0567` |
| **LCO AZ-DREAM unseen `ρ`** (`n=3,058`) | `0.0943` | `0.0972` | **`0.1219`** | `+0.0276` |
| **LCO AZ unseen+tgt `ρ` / Capi `ρ`** | `0.1890` / `0.1530` | `0.1706` / `0.1924` | **`0.2145`** / `0.1908` | `+0.0255` |
| **R3A Multi-LDO Overall `r` / AUROC** (`325,012`) | `0.2576` / `0.7195` | `0.2956` / `0.7423` | **`0.2720`** / `0.7333` | `+0.0144` |
| **R3A Double-Unseen `r` / AUROC** (`31,100`*) | `0.1736` / `0.6567` | `0.3307` / `0.7497` | **`0.2682`** / `0.7121` | `+0.0946` |
| **Gate 1 Physical Laws / Gate 2 Allele** | `PASS` | `125/125` / `30/30` | `125/125` / `30/30` (`PASS`) | — |
| **Gate 3 Anti-Shortcut (`target_shuf r`)** | `PASS` | `-0.0371` (`PASS`) | `0.0843` (`PASS`) | — |
| **Gate 4 Dual CRISPR KO (`PTEN` / `TP53`)** | `5/5` / `5/5` | `4/5` / `5/5` (`FAIL`) | **`5/5` / `5/5`** (`PASS`) | — |
| **Gate 5 Clinical (`dAUC` / `Prob` AUROC)** | `0.8625` / `0.9375` | `0.8813` / `0.9625` | **`0.8812` / `0.9562`** (`PASS`) | `+0.0187` / `+0.0187` |
| **Gate 5 Zero-Shot (`n=22`)** | — | `0.8547` / `0.9487` | **`0.8547` / `0.9487`** | — |

---

## 6. Phase 6: Kaggle GPU Boltz-2 Co-Folding & Affinity (Evidence Tier C)

- **Engine:** `Boltz-2 (boltz==2.2.1 torch=2.15.0+cu132 cuda=True)` | **GPU:** `2× Tesla T4, 15360 MiB, 580.178.04` | **Install:** `82.8s (R1) / 55.4s (R2)` | **Total Runtime:** `4311.5s`
- **Succeeded:** `18/18` complexes (`18` with affinity; `18` full MSA server, `0` single-sequence fallback).

![Boltz-2 Kaggle GPU Validation](../results/biogym/boltz2/boltz2_validation_figure.png)

| Complex ID | Target (Domain) | Ligand | Mode | pIC50 | IC50 (uM) | P(bind) | ipTM | Complex pLDDT | Time (s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `oncology_kras_g12d_mrtx1133` | KRAS_G12D (`189 aa`) | **MRTX1133** | `msa_server` | **9.70** | 0.0002 | 0.997 | 0.977 | 0.908 | 346.5 |
| `oncology_kras_g12d_daraxonrasib` | KRAS_G12D (`189 aa`) | **Daraxonrasib** | `msa_server` | **6.20** | 0.6292 | 0.150 | 0.664 | 0.752 | 220.9 |
| `oncology_egfr_osimertinib` | EGFR (`327 aa`) | **Osimertinib** | `msa_server` | **7.85** | 0.0141 | 0.876 | 0.977 | 0.935 | 319.5 |
| `denovo_egfr_bg01` | EGFR (`327 aa`) | **BG-EGFR-01** | `msa_server` | **6.69** | 0.2027 | 0.805 | 0.979 | 0.939 | 278.2 |
| `denovo_btk_bg01` | BTK (`278 aa`) | **BG-BTK-01** | `msa_server` | **6.62** | 0.2410 | 0.855 | 0.988 | 0.973 | 244.7 |
| `denovo_jak1_bg01` | JAK1 (`300 aa`) | **BG-JAK1-01** | `msa_server` | **6.58** | 0.2656 | 0.111 | 0.985 | 0.969 | 247.2 |
| `ra_jak1_ruxolitinib` | JAK1 (`300 aa`) | **Ruxolitinib** | `msa_server` | **8.49** | 0.0033 | 0.954 | 0.992 | 0.969 | 241.5 |
| `ipf_tgfbr1_chembl519948` | TGFBR1 (`304 aa`) | **CHEMBL519948** | `msa_server` | **7.61** | 0.0245 | 0.886 | 0.995 | 0.968 | 244.5 |
| `alz_gsk3b_chembl303630` | GSK3B (`420 aa`) | **CHEMBL303630** | `msa_server` | **5.42** | 3.8014 | 0.469 | 0.972 | 0.881 | 345.1 |
| `mash_thrb_sobetirome` | THRB (`260 aa`) | **Sobetirome** | `msa_server` | **8.59** | 0.0026 | 0.996 | 0.989 | 0.955 | 189.3 |
| `alz_ripk1_chembl4067372` | RIPK1 (`327 aa`) | **CHEMBL4067372** | `msa_server` | **8.01** | 0.0098 | 0.711 | 0.976 | 0.883 | 258.6 |
| `oncology_kras_g12d_ppia_daraxonrasib_tricomplex` | KRAS_G12D+PPIA (`354 aa`) | **Daraxonrasib** | `msa_server` | **7.98** | 0.0104 | 0.818 | 0.736 | 0.861 | 401.5 |
| `ipf_nr3c1_chembl78704` | NR3C1 (`257 aa`) | **CHEMBL78704** | `msa_server` | **8.01** | 0.0097 | 0.933 | 0.987 | 0.937 | 179.4 |
| `mash_thrb_chembl289343` | THRB (`260 aa`) | **CHEMBL289343** | `msa_server` | **9.38** | 0.0004 | 0.995 | 0.988 | 0.956 | 175.7 |
| `alz_hmgcr_chembl160102` | HMGCR (`429 aa`) | **CHEMBL160102** | `msa_server` | **6.17** | 0.6817 | 0.417 | 0.792 | 0.947 | 328.5 |
| `ra_jak1_chembl2152300` | JAK1 (`300 aa`) | **CHEMBL2152300** | `msa_server` | **7.94** | 0.0115 | 0.919 | 0.991 | 0.968 | 240.4 |
| `denovo_pik3ca_bg01` | PIK3CA (`372 aa`) | **BG-PIK3CA-01** | `msa_server` | **5.70** | 1.9916 | 0.080 | 0.947 | 0.899 | 277.7 |
| `denovo_jak1_bg02` | JAK1 (`300 aa`) | **BG-JAK1-02** | `msa_server` | **7.08** | 0.0828 | 0.207 | 0.970 | 0.960 | 260.1 |

**Multi-Fidelity & Molecular-Glue Highlights (`18/18` Full-MSA, Rounds 1 + 2):**
- **Physiological Molecular-Glue Tri-Complex Validation (`Daraxonrasib / RMC-6236`):** Binary `KRAS_G12D + Daraxonrasib` (without Cyclophilin A) scored `pIC50 = 6.201` (`629.2 nM`, `P(bind)=0.150`, `ligand_ipTM=0.664`). Adding its physiological presenter protein **`PPIA` (`Cyclophilin A`, UniProt `P62937`, 3-body full MSA)** flipped Daraxonrasib to **`pIC50 = 7.982` (`10.4 nM`, `60.5×` tighter!), `P(bind) = 0.818` (`+0.669`), `ligand_ipTM = 0.961` (`lig↔PPIA 0.961`, `lig↔KRAS 0.817`, induced `KRAS↔PPIA protein_ipTM = 0.681`)**.
- **Every `#1` Pan-Disease Campaign Lead Co-Folded:** `MASH #1 THRB + CHEMBL289343` **`pIC50=9.381` (`0.4 nM`, `P=0.995`)**; `IPF #1 NR3C1 + CHEMBL78704` **`pIC50=8.012` (`9.7 nM`, `P=0.933`)**; `RA #1 JAK1 + CHEMBL2152300` **`pIC50=7.940` (`11.5 nM`, `P=0.919`)**; `Alzheimer's CNS BBB+ combo partner RIPK1 + CHEMBL4067372` **`pIC50=8.007` (`9.8 nM`, `P=0.711`)**; `Alzheimer's #1 HMGCR + CHEMBL160102` scored `pIC50=6.166` (`P=0.418`) as a single monomer (physiological statin pocket sits at a homodimer interface). Positive references matched experiment (`Ruxolitinib+JAK1 8.486` vs ChEMBL `8.50`; `MRTX1133+KRAS_G12D 9.699`; `Sobetirome+THRB 8.591`).
- **De Novo RL Multi-Fidelity Gatekeeping (`2/5` Confirmed, `3/5` 3D-Falsified):** `BG-BTK-01` (`P=0.855`, `pIC50=6.618`) and `BG-EGFR-01` (`P=0.805`, `pIC50=6.693`) confirmed in 3D, whereas **`BG-JAK1-01` (`P=0.111`), `BG-JAK1-02` (`P=0.207`), and `BG-PIK3CA-01` (`P=0.080`) were rejected in 3D** despite high 1D `ColdStart-DTI v2` scores (`6.91–8.02`). Inspection shows the unconstrained 1D evolutionary mutator introduced hinge-clashing substitutions (`C2-OH/OEt` on the JAK1 pyrrolopyrimidine; `N`-methylation of Alpelisib's PIK3CA hinge NH donor), directly proving why 3D biophysical gatekeeping blocks 1D surrogate reward hacking.

**Caveats:**
- Long multi-domain proteins were cropped to canonical catalytic/ligand-binding domains to fit Kaggle GPU VRAM.
- All 18/18 complexes succeeded with full MMseqs2 MSA server (--use_msa_server); 0 single-sequence fallbacks.
- Daraxonrasib (RMC-6236) was evaluated BOTH as a binary control (w/o PPIA: pIC50=6.20, P=0.150) AND as its physiological 3-body molecular-glue tri-complex with Cyclophilin A / PPIA (pIC50=7.98, P=0.818, 60.5x tighter IC50).
- HMGCR (alz_hmgcr_chembl160102) was folded as a single catalytic monomer; the physiological statin pocket forms at a homodimer interface, which may explain its moderate monomeric P(bind)=0.418.
- Boltz-2 poses and affinities are computational Tier C hypotheses requiring crystallographic and biochemical validation.

---

## 7. Local `google/cellgemma-e4b` & 4 Gymnasium RL Environments

### 7.1 `google/cellgemma-e4b` (Evidence Tier B, `mps` / `bfloat16`, fallback=`None`)
- **Load Time:** `6.91 s` | **MPS Allocated:** `14876.6 MB` | **MPS Driver:** `15496.4 MB` | **CPU Peak RSS:** `1272.4 MB` | **Decoders Available:** `13`

| Run | Decoder | Kind | Gen (s) | Residual DEGs (+Up / -Dn) | Residual L2 | Target Panel (`score`) | Control Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `A549_tahoe_panobinostat` | `tahoe` | `drug` | 13.56 | `+0 / -141` | 0.976 | `myc_arrest` (`0.0000`) | controls_sample.json[tahoe][95_006_105-lib_1873] (of |
| `A549_tahoe_trametinib` | `tahoe` | `drug` | 8.89 | `+0 / -97` | 0.668 | `emt_reversal` (`0.0000`) | controls_sample.json[tahoe][95_006_105-lib_1873] (of |
| `hepg2_FASN_kd` | `hepg2` | `crispr` | 19.50 | `+252 / -0` | 1.575 | `mash_liver_resolution` (`0.0000`) | DepMap24Q4 bulk RNA (HEPG2/ACH-000739) mapped onto h |
| `parse_pbmc_IFNG` | `parse` | `cytokine` | 19.31 | `+251 / -0` | 11.493 | `immune_visibility` (`0.0000`) | proxy scRNA control from controls_sample.json[k562]  |
| `rpe1_TGFBR1_kd` | `rpe1` | `crispr` | 10.09 | `+45 / -28` | 0.852 | `ipf_fibrosis_reversal` (`0.0000`) | proxy scRNA control from controls_sample.json[tahoe] |

**Control-Cell Caveats:**
- Bundled controls_sample.json provides official scRNA-seq control cells only for tahoe and k562.
- hepg2 runs project real DepMap24Q4 HEPG2 (ACH-000739) bulk RNA-seq onto the hepg2 decoder vocabulary as a proxy control.
- parse (PBMC) and rpe1 runs project proxy scRNA control cells from controls_sample.json (k562/tahoe) onto each decoder's gene list and official mean_delta_global.json shift.
- All predictions are Tier B foundation-model hypotheses requiring wet-lab transcriptomic validation.

### 7.2 Standard Gymnasium v1.4.0 RL SDK (`check_env` 4/4 PASS, device=`mps`)
| Environment | Registered ID | Obs Shape | Measured Steps/sec | ms/step | Honest Throughput Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `ComboRescueGymEnv` | `BioGym/ComboRescue-v0` | `[6]` | **5.56** | 179.84 | 984.1 patient-evals/s (177 TCGA PAAD patients/step × 5 seeds). |
| `DeNovoChemGymEnv` | `BioGym/DeNovoChem-v0` | `[8]` | **13.97** | 71.56 | Full uncached per-step real model evaluation. |
| `SchedulePKPDGymEnv` | `BioGym/SchedulePKPD-v0` | `[4]` | **2.23** | 448.84 | Full uncached per-step real model evaluation. |
| `PanDiseaseEnv` | `BioGym/PanDisease-v0` | `[10]` | **11,220.77** | 0.09 | Candidate pool pre-scored once at reset/init via ChEMBL+DTI v2+ADMET; step evaluates regimen coverage + cached CYP DDI. |

---

## 8. Phase 8: Six Archived Discovery Campaigns (`results/biogym/campaigns/`)

Each campaign is archived with `campaign_results.json`, `DOSSIER.md`, `summary_figure.png`, live Open Targets / ClinicalTrials.gov / PubMed novelty checks, a live `google/cellgemma-e4b` run, Boltz-2 linkage where available, and a persistent SQLite Lab Notebook entry.

| Campaign | Dossier | Key Measured Preclinical Hypothesis |
| :--- | :--- | :--- |
| `oncology_paad_daraxonrasib` | `results/biogym/campaigns/oncology_paad_daraxonrasib/DOSSIER.md` | cohort=TCGA-PAAD (n=177), anchor_drug=Daraxonrasib, agent_nominated_partner=Everolimus, mono_tgi_pct=79.7, two_drug_tgi_pct=98.3, three_drug_simul_tgi_pct=100.0, three_drug_seq_tgi_pct=99.7, three_drug_seq_pfs_d42_pct=100.0, three_drug_seq_res_pct=20.0 |
| `denovo_dual_kinase` | `results/biogym/campaigns/denovo_dual_kinase/DOSSIER.md` | EGFR_best_mpo=0.3114, PIK3CA_best_mpo=0.4867, BTK_best_mpo=0.5994, JAK1_best_mpo=0.685, EGFR_herg=0.636, PIK3CA_herg=0.712, BTK_herg=0.307, JAK1_herg=0.281, cellgemma_panel_score=-0.0913 |
| `ipf_fibrosis` | `results/biogym/campaigns/ipf_fibrosis/DOSSIER.md` | efo_id=EFO_0000768, requires_bbb=False, n_ot_targets=2776, n_chembl_scanned=85, top_lead=CHEMBL78704, top_lead_target=NR3C1, top_lead_mpo=0.737, top_lead_bbb=0.437, top_combo=CHEMBL1668411 + CHEMBL4175820, top_combo_ddi=CLEAN, cellgemma_panel_score=0.0 |
| `mash_liver` | `results/biogym/campaigns/mash_liver/DOSSIER.md` | efo_id=EFO_1001249, requires_bbb=False, n_ot_targets=15, n_chembl_scanned=75, top_lead=CHEMBL289343, top_lead_target=THRB, top_lead_mpo=0.782, top_lead_bbb=0.469, top_combo=CHEMBL289343 + CHEMBL372179, top_combo_ddi=CLEAN, cellgemma_panel_score=0.0 |
| `alzheimers_neuroinflammation` | `results/biogym/campaigns/alzheimers_neuroinflammation/DOSSIER.md` | efo_id=MONDO_0004975, requires_bbb=True, n_ot_targets=13006, n_chembl_scanned=90, top_lead=CHEMBL160102, top_lead_target=HMGCR, top_lead_mpo=1.005, top_lead_bbb=0.857, top_combo=CHEMBL160102 + CHEMBL4067372, top_combo_ddi=CLEAN, cellgemma_panel_score=-0.0015 |
| `ra_cytokine_storm` | `results/biogym/campaigns/ra_cytokine_storm/DOSSIER.md` | efo_id=EFO_0000685, requires_bbb=False, n_ot_targets=14, n_chembl_scanned=84, top_lead=CHEMBL2152300, top_lead_target=JAK1, top_lead_mpo=0.734, top_lead_bbb=0.942, top_combo=CHEMBL2152300 + CHEMBL3806205, top_combo_ddi=CLEAN, cellgemma_panel_score=-0.1826 |

---

## 9. Honest Capability Comparison (Only Verified Local Capabilities Claimed)

> No external commercial platform (Chemistry42, AtomNet, Isomorphic Labs, etc.) was benchmarked head-to-head here; comparisons below strictly cover **publicly documented architectural scope** vs what we **actually measured in this repo**.

| Capability | Verified in BioGym OS v9.0? | Exact Scope / Measured Caveat |
| :--- | :---: | :--- |
| Physics-locked allele-specific oncology combo ODE | **Yes (Tier A)** | 472 signaling nodes, 17 mutant allele nodes, 5-seed ensemble, exact zero-conc/symmetry/Zqxplorbium/allele-isolation laws |
| Multi-consortium pan-cancer combo training | **Yes (Tier A)** | 4 consortia (`v8.2`, 397,601 rows) & 5 consortia incl. NCI-ALMANAC (`v9.0`, 415,685 rows) |
| 23-endpoint TDC ADMET + 90% conformal PI + SVG | **Yes (Tier A)** | Evaluated on exact official 22-endpoint TDC frozen scaffold `test.csv` (see Section 3 — NOT claiming 23/23 scaffold wins!) |
| Pan-disease protein-ligand affinity (`ColdStart-DTI v2`) | **Yes (Tier B)** | Strong on seen-target new Murcko scaffolds (`r=0.741`, assayed AUROC `0.865`); weak on unseen proteins (`r=0.301`, AUROC `0.666`) |
| Local 20K-gene virtual cell (`CellGemma-e4b`) | **Yes (Tier B)** | Native M5 Max MPS `bfloat16` (`6.9s` load, `~15.6 GiB` MPS driver); proxy controls used for `hepg2`/`parse`/`rpe1` |
| Structural co-folding & affinity (`Boltz-2`) | **Yes (Tier C)** | Run remotely on Kaggle GPU (domain-cropped proteins; see Section 6 for MSA vs single-seq counts) |
| Temporal 1–4 drug PK-PD & clonal resistance | **Yes (Tier C)** | Compartmental simulation anchored to CausalSim PD & ADMET PK; no clinical PK-PD cohort fitting |
| Standard `gymnasium.Env` RL SDK + 21 MCP tools | **Yes** | 4/4 pass `check_env`; 21/21 callable over stdio; 14/14 REST 200 OK |

## 10. External Model Evaluation Note & Potential Future Work
- **Google MedGemma / MedGemma 2 (optional future upgrade):** Evaluated during architecture planning. Not cached locally (`~/.cache/huggingface/hub/`) and gated under HAI-DEF terms; domain-specific cached models (`google/cellgemma-e4b`, `ChemBERTa-77M-MTR`, `esm2_t12_35M_UR50D`, `Boltz-2`, `CausalSim`) directly serve quantitative drug discovery benchmarks. MedGemma 2 E4B / 26B MoE remains an optional upgrade strictly for offline clinical text synthesis and multi-turn Co-Scientist narration.
- **Bounded / mild consortium weighting (`CausalSim v9.2`):** `v9.0` (unconstrained Kendall-Gal) maximized `R3A LDO r=0.2956` (`unseen2 r=0.3307`) & clinical `Prob AUROC=0.9625` but dropped `R4a` to `0.5414` and `Gate 4` to `4/5`. `v9.1` (uniform weights) passed **all `5/5` Wave 1 gates**, boosted `LCO AZ unseen ρ` to **`0.1219`**, and recovered `R4a` to **`0.5493`** (`-0.0023` vs `v8.2`). Mild bounded weighting (e.g., `precision ∈ [0.7, 1.1]`) or ensembling `v8.2`/`v9.1` seeds is a clean next experiment.
- **Hinge-preserving constraints in `ChemRL-Gym`:** Add SMARTS pharmacophore anchoring so evolutionary mutations cannot N-methylate or sterically block canonical kinase hinge H-bond donors (addressing the 3/5 de novo 3D rejections caught by Boltz-2).
- **Homodimer `HMGCR` Boltz-2 fold:** Re-fold `CHEMBL160102` against the physiological `HMGCR` catalytic homodimer (2 copies of UniProt `P04035` 460–888).

## 11. Proof Package Inventory
- Full pytest log: `results/biogym/pytest_full.log`
- API & 21-tool MCP stdio audit: `results/biogym/api_mcp_verification.json`
- Annotated 1080p screenshots (7 tabs + benchmarks + sub-views): `results/biogym/screenshots/`
- 1080p walkthrough video: `results/biogym/biogym_os_v9_walkthrough_1080p.mp4`
- Raw live Chromium session video: `results/biogym/biogym_os_v9_live_session_raw_1080p.mp4`
- Persistent SQLite Lab Notebook: `results/biogym/biogym_lab_notebook.sqlite`
- Dated phase log: `docs/BIOGYM_OS_V9_DEVLOG.md`
