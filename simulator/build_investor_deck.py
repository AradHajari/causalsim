#!/usr/bin/env python3
"""
Build the complete CausalSim v8.2 Investor & Research Package:
1. Interactive 15-slide HTML Pitch Deck (arrow-key navigable + print-ready 16:9 CSS)
2. Print-ready 16:9 PDF Pitch Deck (via headless Google Chrome)
3. Native editable 16:9 PowerPoint Pitch Deck (.pptx) with embedded figures & speaker notes
4. Publication-styled PDFs of the Research Manuscript & PoC Differentiation Dossier
"""
from __future__ import annotations

import base64
import html
import json
import re
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(".")
PHASED = ROOT / "results" / "phaseD"
FIGS = PHASED / "figures"
OUT = PHASED / "investor_package"
OUT.mkdir(parents=True, exist_ok=True)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_live_demo() -> dict:
    return json.loads((OUT / "live_demo_capture.json").read_text())


def build_html_deck() -> Path:
    live = load_live_demo()
    f1 = img_data_uri(FIGS / "fig1_trackA_master_leaderboard.png")
    f2 = img_data_uri(FIGS / "fig2_ablation_and_antishortcut.png")
    f3 = img_data_uri(FIGS / "fig3_mechanistic_trust_and_clinical_stress.png")
    f4 = img_data_uri(FIGS / "fig4_trackB_pancancer_multiconsortium.png")
    f5 = img_data_uri(FIGS / "fig5_wave2_discovery_and_tcga.png")
    f6 = img_data_uri(FIGS / "fig6_lead_causal_traces_and_dose_surfaces.png")
    f7 = img_data_uri(FIGS / "fig7_wave3_pancancer_breakthroughs.png")

    slides_html = f"""
<!-- SLIDE 1: TITLE -->
<section class="slide hero-slide">
  <div class="badge">SERIES-READY PLATFORM &amp; THERAPEUTIC PORTFOLIO &bull; AUDIT-VERIFIED DEC 2026</div>
  <h1 class="hero-title">CausalSim <span class="accent">v8.2</span></h1>
  <p class="hero-sub">The Physics-Locked, Allele-Specific Virtual Cell &amp; Agentic Oncology Combination Oracle</p>
  <p class="hero-desc">Eliminating black-box AI shortcuts to discover first-in-class, clinical-trial-novel oncology combinations and companion diagnostics in milliseconds.</p>
  <div class="kpi-row">
    <div class="kpi"><div class="kpi-val">+46.5%</div><div class="kpi-lbl">Double-Unseen OOD Lift vs XGBoost (p=0.0005)</div></div>
    <div class="kpi"><div class="kpi-val">0.8625 / 0.9375</div><div class="kpi-lbl">Clinical Stress Test AUROC (dAUC / syn_prob)</div></div>
    <div class="kpi"><div class="kpi-val">100%</div><div class="kpi-lbl">Physics (125/125) &amp; Allele Locks (30/30)</div></div>
    <div class="kpi"><div class="kpi-val">32 CT=0</div><div class="kpi-lbl">Live-Verified Novel Wave 2 + Wave 3 Leads</div></div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Confidential Investor &amp; Pharma-BD Presentation</span><span>1 / 15</span></div>
</section>

<!-- SLIDE 2: THE PROBLEM -->
<section class="slide">
  <div class="eyebrow">01 &bull; THE $50B+ ONCOLOGY BOTTLENECK</div>
  <h2>Why 95% of Oncology Combinations Fail Before Reaching Patients</h2>
  <div class="grid-2">
    <div class="card card-red">
      <h3>1. Combinatorial Impossibility in Wet Labs</h3>
      <ul>
        <li>Modern precision oncology stratifies tumors by exact mutant alleles (<code>KRAS G12C/D/V</code>, <code>NRAS Q61</code>, <code>PIK3CA/PTEN</code>, <code>EGFR/MET</code>, <code>STK11/KEAP1</code>).</li>
        <li>Testing <strong>300+ clinical assets &times; 50+ genotypes</strong> requires <strong>&gt;4.5 million</strong> pair-cohort dose matrices — costing billions and decades empirically.</li>
        <li>Result: Pharma tests obvious vertical or overlapping-toxicity doublets and misses sub-<em>C</em><sub>max</sub> cross-pathway breakthroughs.</li>
      </ul>
    </div>
    <div class="card card-amber">
      <h3>2. Black-Box AI Fails the Real-World OOD Test</h3>
      <ul>
        <li>Standard synergy ML (<code>XGBoost</code>, <code>DeepSynergy</code>, GNNs) memorizes drug IDs &amp; cell-line averages (<em>Bioinformatics</em> 2026 "One-Hot News").</li>
        <li>When tested strictly zero-shot on clinical AKT inhibitor <strong>Capivasertib (AZ-DREAM)</strong>, <strong>every standard ML model scores worse than random</strong>:
          <div class="mini-stat-row">
            <span class="pill pill-red">XGBoost: &rho; = -0.1336</span>
            <span class="pill pill-red">LightGBM: &rho; = -0.0806</span>
            <span class="pill pill-red">Ridge: &rho; = -0.0820</span>
          </div>
        </li>
        <li>Black boxes hallucinate synergy for fabricated molecules and leak <code>KRAS G12C</code> drug activity into <code>KRAS G12D</code> tumors.</li>
      </ul>
    </div>
  </div>
  <div class="callout"><strong>The Opportunity:</strong> Replace uncalibrated black-box correlation with a <strong>differentiable, physics-locked virtual cell</strong> that generalizes zero-shot to unseen drugs, unseen mutant alleles, and real TCGA patient cohorts.</div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Problem Statement</span><span>2 / 15</span></div>
</section>

<!-- SLIDE 3: ARCHITECTURAL BREAKTHROUGH -->
<section class="slide">
  <div class="eyebrow">02 &bull; THE SCIENTIFIC BREAKTHROUGH</div>
  <h2>Physics-Locked 472-Node Signaling ODE + 17 Hard-Isolated Alleles</h2>
  <div class="arch-flow">
    <div class="arch-box">
      <div class="arch-num">1</div>
      <h4>Multi-Omic Cell State</h4>
      <p>DepMap RNA/Mut/CNV fused with <strong>ProCan DIA-MS Global Proteomics</strong> (#1 OOD gain: <code>+0.0265 r</code>) + <strong>CORAL TCGA Alignment</strong> (3,417 patients, -73.5% MMD).</p>
    </div>
    <div class="arch-arrow">&rarr;</div>
    <div class="arch-box">
      <div class="arch-num">2</div>
      <h4>Cold-Start Kinome DTI</h4>
      <p><strong>Klaeger Kinobeads</strong> + <strong>ESM-2 / ChemBERTa</strong> cold-start target affinity (#2 OOD gain: <code>+0.0165 r</code>) feeding exact Hill–Langmuir receptor occupancy.</p>
    </div>
    <div class="arch-arrow">&rarr;</div>
    <div class="arch-box arch-highlight">
      <div class="arch-num">3</div>
      <h4>472-Node Signed ODE</h4>
      <p>455 WT signaling proteins + <strong>17 hard-isolated mutant allele nodes</strong> with binary mutation gates &amp; <strong>self-pruning causal edge gates</strong> (41–65% edge pruning).</p>
    </div>
    <div class="arch-arrow">&rarr;</div>
    <div class="arch-box">
      <div class="arch-num">4</div>
      <h4>Calibrated Causal Readout</h4>
      <p>Bliss &Delta;AUC, <strong>MuSyC (&beta;/&alpha;)</strong> efficacy/potency decoupling, <strong>Virtual CRISPR KO</strong>, <strong>90.07% Conformal PI</strong>, &amp; <strong>Platt ECE 0.0429</strong>.</p>
    </div>
  </div>
  <div class="grid-3 mt-16">
    <div class="card"><h4>Zero-Hallucination Invariant</h4><p>Zero concentration, unknown molecules (<code>Zqxplorbium</code>), or allele-mismatched drugs yield <strong>exact <code>0.0000</code></strong> mathematically.</p></div>
    <div class="card"><h4>Native Causal Counterfactuals</h4><p>Clamp any of 472 genes to <code>0</code> in <code>138 ms</code> to prove whether synergy is allele-exclusive or downstream pathway-driven.</p></div>
    <div class="card"><h4>Zero Cloud GPU Lock-In</h4><p>Full 5-seed ensemble (397,601 training rows, 4 consortia) runs live at <strong>16–257 ms</strong> on a single private workstation via REST &amp; MCP.</p></div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Architecture</span><span>3 / 15</span></div>
</section>

<!-- SLIDE 4: COMPETITIVE DIFFERENTIATION -->
<section class="slide">
  <div class="eyebrow">03 &bull; COMPETITIVE DIFFERENTIATION</div>
  <h2>Why CausalSim v8.2 Occupies an Uncontested Structural Moat</h2>
  <table class="comp-table">
    <thead>
      <tr>
        <th>Diligence Dimension</th>
        <th class="col-us">CausalSim v8.2 (Ours)</th>
        <th>Black-Box Synergy ML (XGB / DeepSynergy / GNN)</th>
        <th>Cell Foundation Models (Arc STATE SE-600M)</th>
        <th>Docking / Structure (AlphaFold / Schr&ouml;dinger)</th>
        <th>Phenomics / HTS (Recursion / Wet Lab)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>Double-Unseen Pairs</strong></td><td class="col-us"><strong>r = 0.3176 (+46.5% vs XGB)</strong></td><td>Collapses (0.18–0.23)</td><td>Degraded OOD (-0.0262)</td><td>1-protein binding only</td><td>Must synthesize &amp; screen</td></tr>
      <tr><td><strong>Zero-Shot External Drug</strong></td><td class="col-us"><strong>+&rho; 0.1579 / +r 0.1978</strong></td><td class="bad">Fails negative (-0.1336)</td><td>No Hill / K<sub>d</sub> dosing</td><td>No cellular rebound</td><td>Months / $500k+ per panel</td></tr>
      <tr><td><strong>Physics &amp; Allele Locks</strong></td><td class="col-us"><strong>125/125 &amp; 30/30 Exact 0.0</strong></td><td class="bad">Hallucinates synergy</td><td class="bad">Blurs point mutations</td><td>No viability laws</td><td>Cannot extrapolate doses</td></tr>
      <tr><td><strong>Anti-Shortcut Proof</strong></td><td class="col-us"><strong>Proven (-17.2% / -11.8%)</strong></td><td class="bad">Fails permutation audits</td><td>Opaque embeddings</td><td>N/A</td><td>Empirical only</td></tr>
      <tr><td><strong>Virtual CRISPR KO</strong></td><td class="col-us"><strong>Built-in (138 ms, 5-seed)</strong></td><td class="bad">Impossible</td><td>Uncoupled to drug dose</td><td class="bad">Impossible</td><td>$100k+ wet-lab screen</td></tr>
      <tr><td><strong>Clinical Stress AUROC</strong></td><td class="col-us"><strong>0.8625 (prob 0.9375)</strong></td><td>Uncalibrated</td><td>Unvalidated on combos</td><td>N/A</td><td>Only post-hoc</td></tr>
      <tr><td><strong>Uncertainty &amp; Deployment</strong></td><td class="col-us"><strong>90.07% PI &bull; ECE 0.043 &bull; MCP</strong></td><td>Overconfident scripts</td><td>Multi-GPU cluster</td><td>Heavy HPC compute</td><td>Robotics capex</td></tr>
    </tbody>
  </table>
  <div class="callout"><strong>Key Diligence Insight:</strong> We tested <strong>Arc STATE SE-600M</strong> head-to-head inside our own zero-leakage folds — it <em>degraded</em> OOD accuracy by <code>-0.0262</code>, while real <strong>ProCan DIA-MS proteomics</strong> lifted accuracy by <code>+0.0265</code> (a <strong>+0.0527 net win</strong> for causal proteomics over foundation-model hype).</div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Competitive Moat</span><span>4 / 15</span></div>
</section>

<!-- SLIDE 5: HARD PROOF 1 - TRACK A -->
<section class="slide">
  <div class="eyebrow">04 &bull; HARD PROOF #1 &mdash; ZERO-LEAKAGE OOD DOMINATION</div>
  <h2>Beats Frozen v7 &amp; Every ML Baseline Across All Regimes (2,000-Iter Bootstrap)</h2>
  <div class="fig-split">
    <div class="fig-box"><img src="{f1}" alt="Track A Master Leaderboard"/></div>
    <div class="side-metrics">
      <div class="stat-card"><span class="stat-big">+46.5%</span><span class="stat-txt"><strong>R3A_unseen2</strong> (Both Drugs New): <code>r=0.3176</code> vs XGB <code>0.2168</code> (<code>p=0.0005</code>) &amp; +72.4% vs MLP <code>0.1842</code></span></div>
      <div class="stat-card"><span class="stat-big">8 / 8</span><span class="stat-txt"><strong>R3B Flagship LODO</strong>: Sweeps all 8 held-out oncology drugs vs XGBoost (<code>+0.1059 r, p=0.0005</code>)</span></div>
      <div class="stat-card"><span class="stat-big">97.4%</span><span class="stat-txt"><strong>R4a Sanger Val Prec@1%</strong>: 37 of top 38 calls are true hits (<code>r=0.5945</code>, +13.2% vs v7)</span></div>
      <div class="stat-card"><span class="stat-big">5.0&times;</span><span class="stat-txt"><strong>R4b AZ-DREAM Zero-Shot</strong>: <code>&rho;=0.1924</code> vs XGB <code>0.0385</code>; Capivasertib <code>+0.1579</code> vs XGB <code>-0.1336</code></span></div>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Track A Verified Leaderboard</span><span>5 / 15</span></div>
</section>

<!-- SLIDE 6: HARD PROOF 2 - ABLATIONS & ANTI-SHORTCUT -->
<section class="slide">
  <div class="eyebrow">05 &bull; HARD PROOF #2 &mdash; REAL BIOLOGY, NOT SHORTCUTS</div>
  <h2>10-Model Ablation Ladder &amp; Gate 3 Anti-Shortcut Permutation Collapse</h2>
  <div class="fig-split">
    <div class="fig-box"><img src="{f2}" alt="Ablation and Anti-Shortcut Controls"/></div>
    <div class="side-metrics">
      <div class="stat-card stat-green"><span class="stat-big">+0.0265</span><span class="stat-txt"><strong>#1 Gain: ProCan DIA-MS Proteomics</strong> — real protein abundance beats transcriptomics alone</span></div>
      <div class="stat-card stat-green"><span class="stat-big">+0.0165</span><span class="stat-txt"><strong>#2 Gain: Kinobeads + Cold-Start DTI</strong> — enables scoring unseen drugs &amp; proprietary SMILES</span></div>
      <div class="stat-card stat-amber"><span class="stat-big">-0.0262</span><span class="stat-txt"><strong>Honest Negative: Arc STATE SE-600M</strong> — 600M cell FM degraded OOD; candidly dropped</span></div>
      <div class="stat-card stat-red"><span class="stat-big">-17.2% / -11.8%</span><span class="stat-txt"><strong>Anti-Shortcut Proof:</strong> Permuting targets (<code>0.3565</code>) or rewiring graph (<code>0.3800</code>) collapses <code>R3A</code> vs intact (<code>0.4308</code>)</span></div>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Ablation &amp; Anti-Shortcut Audit</span><span>6 / 15</span></div>
</section>

<!-- SLIDE 7: HARD PROOF 3 - MECHANISTIC & CLINICAL TRUST -->
<section class="slide">
  <div class="eyebrow">06 &bull; HARD PROOF #3 &mdash; CLINICAL &amp; PHYSICS TRUST GATES</div>
  <h2>100% Physics &amp; Allele Compliance + 0.8625 / 0.9375 Clinical Stress Test</h2>
  <div class="fig-split">
    <div class="fig-box"><img src="{f3}" alt="Mechanistic Trust and Clinical Stress Test"/></div>
    <div class="side-metrics">
      <div class="stat-card stat-green"><span class="stat-big">0.8625 / 0.9375</span><span class="stat-txt"><strong>Gate 5 Clinical Stress Test (n=26):</strong> Track B Prod <code>dAUC AUROC=0.8625</code>, <code>syn_prob AUROC=0.9375</code> (zero-shot <code>0.9231</code>)</span></div>
      <div class="stat-card"><span class="stat-big">125/125 &bull; 30/30</span><span class="stat-txt"><strong>Gates 1 &amp; 2 (All 5 Seeds):</strong> 100% Hill monotonicity, exact <code>0.0</code> zero-conc/Zqxplorbium, 100% allele isolation</span></div>
      <div class="stat-card"><span class="stat-big">5/5 &bull; 5/5</span><span class="stat-txt"><strong>Gate 4 Dual CRISPR KO:</strong> Track A <code>5/5 PTEN+</code> &amp; <code>5/5 TP53-</code>; Track B <code>5/5 TP53-</code> &amp; <code>+7.23%</code> ensemble <code>PTEN+</code></span></div>
      <div class="stat-card"><span class="stat-big">90.07% &bull; 0.043</span><span class="stat-txt"><strong>Dual Calibration:</strong> Split-conformal 90% PI empirical coverage + OOF Platt ECE cut <strong>-78.6%</strong> (<code>0.2006&rarr;0.0429</code>)</span></div>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Clinical &amp; Mechanistic Trust</span><span>7 / 15</span></div>
</section>

<!-- SLIDE 8: HARD PROOF 4 - TRACK B PAN-CANCER SCALE -->
<section class="slide">
  <div class="eyebrow">07 &bull; HARD PROOF #4 &mdash; PAN-CANCER MULTI-CONSORTIUM SCALE</div>
  <h2>397,601 Rows &bull; 778 Cell Lines &bull; 42 Tissues &bull; 206 Drugs &bull; 4 Consortia</h2>
  <div class="fig-split">
    <div class="fig-box"><img src="{f4}" alt="Track B Pan-Cancer Multi-Consortium"/></div>
    <div class="side-metrics">
      <div class="stat-card"><span class="stat-big">0.7195</span><span class="stat-txt"><strong>5-Fold Multi-LDO (n=290,257 OOF):</strong> <code>r=0.2576</code>, <code>Prec@1%=35.6%</code>, <code>obs_auc r=0.5754</code> across 206 held-out drugs</span></div>
      <div class="stat-card"><span class="stat-big">0.6567</span><span class="stat-txt"><strong>Multi-LDO Double-Unseen (n=29,687):</strong> <code>Prec@1%=33.5%</code>, conservative <code>q90=0.09002</code> wired into live oracle</span></div>
      <div class="stat-card stat-green"><span class="stat-big">0.2149</span><span class="stat-txt"><strong>LCO-2 Zero-Shot External:</strong> O'Neil <code>&rho;=0.2149 (p=9e-200)</code>; AZ Capivasertib <code>r=0.1978 (p=0.00056)</code></span></div>
      <div class="stat-card"><span class="stat-big">594 Lines</span><span class="stat-txt"><strong>LCO-3 Zero-Shot to Bashi 2024:</strong> Strictly unseen cell lines across 42 cancer tissues (<code>AUROC=0.6562</code>)</span></div>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Track B Pan-Cancer Validation</span><span>8 / 15</span></div>
</section>

<!-- SLIDE 9: LIVE PRODUCT DEMO -->
<section class="slide">
  <div class="eyebrow">08 &bull; ENTERPRISE PRODUCT LIVE TODAY (FASTAPI REST + MCP)</div>
  <h2>Unmocked Live Oracle Execution: 64–176 ms on 1 Private Workstation</h2>
  <div class="grid-2">
    <div class="terminal-card">
      <div class="term-bar"><span class="dot r"></span><span class="dot y"></span><span class="dot g"></span> <span>LIVE CAPTURE &bull; causalsim_v8_prod (5 seeds, MPS)</span></div>
      <pre class="term-body"><span class="c-dim"># 1. Allele-Lock Guardrail (Sotorasib [G12Ci] in KRAS G12D Panc 02.03)</span>
POST /v1/simulate_combo  <span class="c-cyan">[200 OK &bull; {live['allele_lock_guardrail']['ms']} ms]</span>
&rarr; engaged_targets_a: []  |  bliss_delta_auc: <span class="c-green">0.0000</span>
&rarr; synergy_prob: <span class="c-green">0.0000</span>   |  tier: <span class="c-green">"EXACT_PHYSICS_NULL"</span>

<span class="c-dim"># 2. Nonsense-Drug Guardrail (Zqxplorbium + Trametinib)</span>
POST /v1/simulate_combo  <span class="c-cyan">[200 OK &bull; {live['nonsense_drug_guardrail']['ms']} ms]</span>
&rarr; engaged_targets_a: []  |  bliss_delta_auc: <span class="c-green">0.0000</span>  |  prob: <span class="c-green">0.0000</span>

<span class="c-dim"># 3. FDA-Approved Repurposing Hit (Adagrasib + Inavolisib, KRAS G12C)</span>
POST /v1/simulate_combo  <span class="c-cyan">[200 OK &bull; {live['g12c_fda_repurposing']['ms']} ms]</span>
&rarr; bliss_delta_auc: <span class="c-amber">+0.10545</span>  |  PI90: <span class="c-amber">[+0.01543, +0.19547]</span>
&rarr; calibrated_prob: <span class="c-green">0.6036</span> (raw 0.9235) | viab: 0.72/0.81 &rarr; <span class="c-green">0.4813</span>

<span class="c-dim"># 4. Live Virtual CRISPR KRAS_G12C KO Counterfactual</span>
POST /v1/virtual_crispr_ko  <span class="c-cyan">[200 OK &bull; {live['g12c_crispr_ko']['ms']} ms]</span>
&rarr; wt: +0.10545 &rarr; ko: <span class="c-green">0.0000</span>  (<span class="c-green">-100.0% loss, 5/5 seeds negative</span>)</pre>
    </div>
    <div class="stack-col">
      <div class="card">
        <h4>6 Production REST &amp; MCP Co-Scientist Tools</h4>
        <ul>
          <li><code>/v1/simulate_combo</code> (<strong>64–176 ms</strong>): Calibrated synergy, 90% PI, MuSyC &beta;/&alpha;, DLT flags</li>
          <li><code>/v1/predict_dose_surface</code> (<strong>136 ms</strong>): 6&times;6 <em>C</em><sub>max</sub> grid (peak <code>+0.1202</code> at <strong>5% <em>C</em><sub>max</sub></strong>)</li>
          <li><code>/v1/virtual_crispr_ko</code> (<strong>138 ms</strong>): 5-seed counterfactual gene ablation</li>
          <li><code>/v1/trace_resistance_pathway</code> (<strong>17 ms</strong>): 472-node adaptive rebound trajectory</li>
          <li><code>/v1/evaluate_patient_panel</code> (<strong>56 ms</strong>): TCGA barcode or clinical NGS JSON</li>
          <li><code>/v1/screen_partners_for_asset</code> (<strong>251 ms</strong>): 312 drugs or proprietary SMILES via cold-start DTI</li>
        </ul>
      </div>
      <div class="card card-green">
        <h4>Enterprise Security &amp; Agentic Ready</h4>
        <p>Ships as a self-contained container behind Pharma VPC firewalls with native <strong>Model Context Protocol (MCP)</strong> so internal AI co-scientists query proprietary SMILES with zero external data egress. <strong>11/11 automated pytest tests passing.</strong></p>
      </div>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Live Unmocked Product Proof</span><span>9 / 15</span></div>
</section>

<!-- SLIDE 10: BLIND PROSPECTIVE PROOF + WAVE 2 -->
<section class="slide">
  <div class="eyebrow">09 &bull; BLIND PROSPECTIVE CORROBORATION &amp; WAVE 2 PORTFOLIO</div>
  <h2>Blind 2025–2026 Wet-Lab Corroboration + KRAS G12 Translational Leads</h2>
  <div class="grid-2-fig">
    <div class="fig-box"><img src="{f5}" alt="Wave 2 Discovery and TCGA"/></div>
    <div class="fig-box"><img src="{f6}" alt="Lead Causal Traces and Dose Surfaces"/></div>
  </div>
  <div class="grid-3 mt-12">
    <div class="card card-green">
      <h4>Blind Prospective Proof</h4>
      <p>Zero exposure to 2025–26 data, yet nominated <strong>MRTX1133 + Inavolisib</strong> (<code>+0.0985</code>, 5/5 KO) — independently corroborated in 2025–26 wet-lab 3D spheroids (<em>PMIDs 40625102, 39999911, 42841489</em>).</p>
    </div>
    <div class="card">
      <h4>FDA Fast-Track: Adagrasib + Inavolisib</h4>
      <p><strong>KRAS G12C NSCLC/CRC</strong> (~29,897 U.S. pts/yr). Both drugs FDA-approved, <code>CT=0, PM=0</code>, <code>-100%</code> KRAS G12C KO dependence, peak Bliss at <strong>5% free <em>C</em><sub>max</sub></strong>.</p>
    </div>
    <div class="card">
      <h4>Active RAS(ON): RMC-9805 + SHP2i</h4>
      <p><strong>KRAS G12D PDAC</strong> (~16,892/yr). Direct audit of <strong>all 8 active zoldonrasib trials</strong> (incl. <code>NCT06445062</code>, <code>NCT06162221</code>) confirms <strong>0/8 SHP2i arms</strong>; translates via recruiting <code>JAB-3312</code>.</p>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Wave 2 &amp; Prospective Corroboration</span><span>10 / 15</span></div>
</section>

<!-- SLIDE 11: WAVE 3 PAN-CANCER BREAKTHROUGHS -->
<section class="slide">
  <div class="eyebrow">10 &bull; WAVE 3 PAN-CANCER DISCOVERY CAMPAIGN (BEYOND KRAS G12)</div>
  <h2>16 Live-Verified CT=0 Programs Across 5 Indications (~191,615 U.S. Pts/Yr)</h2>
  <div class="fig-split">
    <div class="fig-box"><img src="{f7}" alt="Wave 3 Pan-Cancer Breakthroughs"/></div>
    <div class="side-metrics">
      <div class="stat-card stat-green"><span class="stat-big">Track 1 (FDA)</span><span class="stat-txt"><strong>Tovorafenib + Inavolisib</strong> (NRAS Q61 Mel, Tier 1A, <code>d=1.23, p=0.0005</code>); <strong>Inavolisib + Gefitinib</strong> (STK11/KEAP1 NSCLC, <strong>+TI 0.0124</strong>); <strong>Inavolisib + Binimetinib</strong> (EGFR/MET, Tier 1A)</span></div>
      <div class="stat-card"><span class="stat-big">Track 2 (Active)</span><span class="stat-txt"><strong>Inavolisib + Daraxonrasib</strong> (16 recruiting trials); <strong>Avutometinib + Inavolisib</strong> (Tier 1A, 12 recruiting); <strong>Inavolisib + Zongertinib</strong> (7 recruiting); <strong>Gedatolisib + Erlotinib</strong> (<strong>+TI 0.0083</strong>)</span></div>
      <div class="stat-card stat-amber"><span class="stat-big">Zero-Shot CDx</span><span class="stat-txt">Independently discovered <strong>PTEN-loss exclusion rule</strong> in UCEC (<code>p=0.0012</code> &amp; <code>p=0.0479</code>) &mdash; actionable NGS patient stratification</span></div>
      <div class="stat-card"><span class="stat-big">PI3K-Free #1</span><span class="stat-txt"><strong>Tovorafenib + SHP2i</strong> achieved campaign-high selectivity <strong>Cohen's d = 1.54 (p=0.0005)</strong> without PI3K hyperglycemia</span></div>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Wave 3 Pan-Cancer Portfolio</span><span>11 / 15</span></div>
</section>

<!-- SLIDE 12: COMMERCIAL DILIGENCE INTEGRITY -->
<section class="slide">
  <div class="eyebrow">11 &bull; INSTITUTIONAL DILIGENCE RIGOR</div>
  <h2>Zero Fabricated Claims &mdash; Live 2026 Audit Passed 100%</h2>
  <div class="grid-3">
    <div class="card card-green">
      <h3>26 / 26 NCT IDs Real</h3>
      <p>Every single clinical trial ID cited across our 5 deliverables was independently live-verified against ClinicalTrials.gov REST API v2. Zero hallucinations.</p>
    </div>
    <div class="card card-green">
      <h3>13 / 13 Alias CT=0 Verified</h3>
      <p>All flagship Wave 3 combinations checked with full drug synonym expansion (<code>GDC-0077</code>, <code>DAY101</code>, <code>RMC-6236</code>, <code>BI 1810631</code>, <code>VS-6766</code>) &rarr; <strong>0 registered trials</strong>; 2 non-novel hits strictly rejected.</p>
    </div>
    <div class="card card-amber">
      <h3>Honest Asset Pruning</h3>
      <p>Proactively flagged terminated/rollover assets (<code>MRTX1133</code> PK halt, Sanofi <code>RMC-4630</code> exit, Novartis <code>TNO155</code> rollover status) &amp; pivoted commercial leads exclusively to FDA-approved &amp; live-verified <code>RECRUITING</code> 2026 assets.</p>
    </div>
  </div>
  <div class="card mt-16">
    <h4>Why Pharma BD &amp; Biotech VCs Fund Radical Honesty</h4>
    <p>Most AI-bio pitches hide negative ablations, raw probability miscalibration, and discontinued drugs — failing technical diligence in week 1. CausalSim v8.2 publishes our negative <code>Arc STATE SE-600M</code> result, fixes raw <code>ECE</code> (<code>0.2006 &rarr; 0.0429</code>), enforces strict <code>p &lt; 0.05</code> CDx rules, discloses PI3K-hub enrichment, and pre-registers objective Stage 1A wet-lab kill criteria.</p>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Diligence Integrity</span><span>12 / 15</span></div>
</section>

<!-- SLIDE 13: BUSINESS MODEL -->
<section class="slide">
  <div class="eyebrow">12 &bull; DUAL-ENGINE BUSINESS MODEL</div>
  <h2>Immediate Enterprise Cashflow + Asymmetric Therapeutic Upside</h2>
  <div class="grid-2">
    <div class="card card-green">
      <h3>Engine 1: Pharma Co-Scientist Platform (SaaS + MCP)</h3>
      <ul>
        <li><strong>Target Buyers:</strong> Top-20 Oncology Pharma &amp; Precision Biotechs (Roche, AstraZeneca, BMS, Revolution Medicines, Boehringer Ingelheim, Lilly, Verastem).</li>
        <li><strong>Wedge:</strong> 60-day blinded retrospective + prospective bake-off on partner's proprietary Phase 1–3 compounds (including unpublished SMILES via cold-start DTI).</li>
        <li><strong>Contract Structure:</strong> <code>$500k–$1.5M/yr</code> private VPC enterprise license + <code>$2M–$10M</code> per clinical biomarker/partner nomination milestone.</li>
        <li><strong>Gross Margin:</strong> <code>&gt;85%</code> (runs on a single node; zero massive GPU inference burn).</li>
      </ul>
    </div>
    <div class="card">
      <h3>Engine 2: High-Conviction Asset &amp; Repurposing Pipeline</h3>
      <ul>
        <li><strong>Fast-Track FDA Repurposing (Track 1):</strong> Partner with oncology consortia / lifecycle teams on <code>Adagrasib + Inavolisib</code> (G12C) &amp; <code>Tovorafenib + Inavolisib</code> (NRAS Q61) &rarr; rapid Phase 1b/2 IITs after 4-week CRO proof.</li>
        <li><strong>Clinical-Stage Partnering (Track 2):</strong> Co-develop CDx-stratified combinations (<code>Inavolisib + Daraxonrasib</code>, <code>Inavolisib + Zongertinib</code>, <code>Gedatolisib + Erlotinib</code>) for upfronts + Phase 2/3 royalties.</li>
        <li><strong>IP Strategy:</strong> Capture narrow, high-value <strong>CDx-stratified (<code>PTEN</code>-intact) + sub-<em>C</em><sub>max</sub> dose-sparing</strong> method-of-use patents backed by prospective wet-lab data.</li>
      </ul>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Commercial Architecture</span><span>13 / 15</span></div>
</section>

<!-- SLIDE 14: 90-DAY VALUE INFLECTION -->
<section class="slide">
  <div class="eyebrow">13 &bull; 90-DAY EXECUTION &amp; ACTIVE-LEARNING FLYWHEEL</div>
  <h2>Turnkey Stage 1A Wet-Lab Falsification ($48k–$75k) Unlocks 10&times; Valuation Step-Up</h2>
  <div class="arch-flow">
    <div class="arch-box">
      <div class="arch-num">W1–4</div>
      <h4>Stage 1A CRO Screen</h4>
      <p>6&times;6 sub-<em>C</em><sub>max</sub> Bliss/Loewe checkerboards on 4 flagship programs + WT controls + <strong>primary human donor PBMCs</strong> + 24h phospho-PD markers (<code>$48k–$75k</code>).</p>
    </div>
    <div class="arch-arrow">&rarr;</div>
    <div class="arch-box arch-highlight">
      <div class="arch-num">W5–8</div>
      <h4>Strict Go/No-Go Gate</h4>
      <p><strong>GO only if:</strong> Bliss &ge; +0.08 at &le;0.7&times; <em>C</em><sub>max</sub>, &ge;1.8&times; WT selectivity, PBMC viability &ge;75%, &ge;60% dual phospho-PD suppression. 3D ULA spheroids on winners.</p>
    </div>
    <div class="arch-arrow">&rarr;</div>
    <div class="arch-box">
      <div class="arch-num">W9–12</div>
      <h4>Active-Learning v8.3 &amp; BD</h4>
      <p>Feed prospective 6&times;6 &amp; phospho-PD data into <strong>CausalSim v8.3</strong>; file provisional CDx/dose-sparing IP; launch 3 Pharma blinded bake-offs &amp; Series A raise.</p>
    </div>
  </div>
  <div class="callout mt-16"><strong>Why This Is Capital-Efficient:</strong> One prospectively confirmed <code>CT = 0</code> wet-lab hit with verified PBMC Therapeutic Index (&gt;2&times;) and phospho-PD confirmation unlocks both clinical partnering deals and Tier-1 Pharma platform licenses for less than <code>$75k</code> in wet-lab spend.</div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; 90-Day Roadmap</span><span>14 / 15</span></div>
</section>

<!-- SLIDE 15: INVESTMENT ASK & DATA ROOM -->
<section class="slide hero-slide">
  <div class="eyebrow">14 &bull; INVESTMENT ASK &amp; COMPLETE DATA ROOM</div>
  <h2>Milestone-Gated Seed / Series A to Scale the First Physics-Locked Virtual Cell</h2>
  <div class="grid-2 mt-16">
    <div class="card card-green" style="text-align:left;">
      <h3>Recommended Capital Allocation (18-Month Runway)</h3>
      <ul>
        <li><strong>35% Wet-Lab Validation &amp; Active Learning:</strong> Stage 1A/1B 2D+3D spheroid &amp; PDX validation across top 6 Wave 2/3 programs + primary PBMC TI + phospho-proteomics loop for <code>v8.3</code>.</li>
        <li><strong>35% Platform &amp; Causal Engine Expansion:</strong> Expand ODE graph to immuno-oncology/ADC/epigenetic pathways, enterprise VPC/MCP hardening, &amp; Pharma onboarding engineers.</li>
        <li><strong>20% Pharma BD, IP &amp; Clinical Translation:</strong> Formal FTO &amp; provisional CDx/dose-sparing filings, 3+ Top-20 Pharma blinded bake-offs, Phase 1b IIT protocol setup.</li>
        <li><strong>10% Operations &amp; Regulatory Advisory:</strong> Clinical oncology SAB &amp; pre-IND strategy.</li>
      </ul>
    </div>
    <div class="card" style="text-align:left;">
      <h3>Audit-Ready Data Room Included Today</h3>
      <ul>
        <li><code>CAUSALSIM_V8_2_RESEARCH_MANUSCRIPT.pdf</code> &mdash; Full scientific manuscript</li>
        <li><code>PROOF_OF_CONCEPT_AND_DIFFERENTIATION.pdf</code> &mdash; Competitive proof &amp; live API capture</li>
        <li><code>CausalSim_v8_2_Investor_Demo.mp4</code> &mdash; 1080p narrated product &amp; proof demo</li>
        <li><code>PHASE_D_REPORT.md</code> &amp; <code>INVESTOR_PHARMA_DILIGENCE_V8.md</code> &mdash; Complete audit logs</li>
        <li><code>WAVE3_BREAKTHROUGH_DOSSIERS.md</code> &amp; <code>WETLAB_CRO_PLAYBOOK_V8.md</code> &mdash; Turnkey CRO protocols</li>
        <li><strong>Live Sandbox:</strong> Interactive FastAPI REST + MCP server ready for live diligence testing on your own drug pairs today.</li>
      </ul>
    </div>
  </div>
  <div class="slide-footer"><span>CausalSim v8.2 &bull; Ready for Technical Diligence &amp; Live Blinded Bake-Off</span><span>15 / 15</span></div>
</section>
"""

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CausalSim v8.2 — Investor &amp; Pharma-BD Pitch Deck</title>
<style>
  :root {{
    --bg: #070d19;
    --card: #0f192d;
    --card-border: #1e2f4f;
    --text: #edf2f7;
    --muted: #94a3b8;
    --accent: #10b981;
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --red: #f43f5e;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: #030712;
    color: var(--text);
    line-height: 1.42;
  }}
  .nav-bar {{
    position: fixed; top: 12px; right: 18px; z-index: 999;
    display: flex; gap: 8px; align-items: center;
    background: rgba(15, 25, 45, 0.92); border: 1px solid var(--card-border);
    padding: 6px 12px; border-radius: 999px; font-size: 12px; color: var(--muted);
    backdrop-filter: blur(8px);
  }}
  .nav-bar button {{
    background: #1e293b; color: #fff; border: 1px solid #334155; border-radius: 6px;
    padding: 4px 10px; cursor: pointer; font-size: 12px;
  }}
  .nav-bar button:hover {{ background: var(--accent); color: #04130d; border-color: var(--accent); }}
  .slide {{
    width: 1280px; height: 720px; margin: 20px auto; padding: 38px 48px 46px;
    background: radial-gradient(circle at 85% 12%, rgba(16,185,129,0.10), transparent 42%),
                radial-gradient(circle at 12% 88%, rgba(56,189,248,0.08), transparent 40%),
                var(--bg);
    border: 1px solid var(--card-border); border-radius: 14px;
    position: relative; overflow: hidden;
    display: flex; flex-direction: column; justify-content: flex-start;
    page-break-after: always; break-after: page;
  }}
  .hero-slide {{ justify-content: center; text-align: center; }}
  .badge {{
    display: inline-block; margin: 0 auto 18px; padding: 6px 16px; border-radius: 999px;
    background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.45);
    color: #34d399; font-size: 12px; font-weight: 700; letter-spacing: 0.1em;
  }}
  .hero-title {{ font-size: 72px; font-weight: 800; letter-spacing: -0.03em; margin-bottom: 10px; }}
  .accent {{ color: var(--accent); }}
  .hero-sub {{ font-size: 26px; font-weight: 600; color: var(--cyan); margin-bottom: 14px; }}
  .hero-desc {{ font-size: 17px; color: var(--muted); max-width: 820px; margin: 0 auto 30px; }}
  .eyebrow {{
    font-size: 12px; font-weight: 700; letter-spacing: 0.14em; color: var(--accent);
    margin-bottom: 6px; text-transform: uppercase;
  }}
  h2 {{ font-size: 29px; font-weight: 750; letter-spacing: -0.02em; margin-bottom: 16px; color: #ffffff; }}
  h3 {{ font-size: 17px; font-weight: 700; margin-bottom: 10px; color: #f8fafc; }}
  h4 {{ font-size: 15px; font-weight: 700; margin-bottom: 6px; color: var(--cyan); }}
  p, li {{ font-size: 13.5px; color: #cbd5e1; }}
  ul {{ padding-left: 18px; }}
  li {{ margin-bottom: 7px; }}
  code {{
    background: rgba(56,189,248,0.12); color: #7dd3fc; padding: 1px 5px;
    border-radius: 4px; font-family: "SF Mono", Menlo, monospace; font-size: 12px;
  }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 12px; }}
  .kpi {{
    background: rgba(15,25,45,0.85); border: 1px solid var(--card-border);
    border-radius: 12px; padding: 18px 14px;
  }}
  .kpi-val {{ font-size: 30px; font-weight: 800; color: var(--accent); margin-bottom: 4px; }}
  .kpi-lbl {{ font-size: 12px; color: var(--muted); }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .grid-2-fig {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; height: 375px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .card {{
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 12px; padding: 16px 18px;
  }}
  .card-green {{ border-color: rgba(16,185,129,0.5); background: rgba(16,185,129,0.06); }}
  .card-red {{ border-color: rgba(244,63,94,0.45); background: rgba(244,63,94,0.05); }}
  .card-amber {{ border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.05); }}
  .callout {{
    margin-top: 14px; padding: 12px 16px; border-radius: 10px;
    background: rgba(56,189,248,0.09); border-left: 4px solid var(--cyan);
    font-size: 13.5px; color: #e2e8f0;
  }}
  .mini-stat-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0; }}
  .pill {{ font-size: 12px; font-weight: 700; padding: 4px 10px; border-radius: 999px; }}
  .pill-red {{ background: rgba(244,63,94,0.18); color: #fda4af; border: 1px solid rgba(244,63,94,0.45); }}
  .arch-flow {{ display: flex; align-items: stretch; gap: 10px; margin-top: 8px; }}
  .arch-box {{
    flex: 1; background: var(--card); border: 1px solid var(--card-border);
    border-radius: 12px; padding: 16px; position: relative;
  }}
  .arch-highlight {{ border-color: var(--accent); background: rgba(16,185,129,0.09); }}
  .arch-num {{
    display: inline-block; padding: 2px 9px; border-radius: 999px;
    background: var(--accent); color: #04130d; font-weight: 800; font-size: 11px; margin-bottom: 8px;
  }}
  .arch-arrow {{ display: flex; align-items: center; font-size: 24px; color: var(--cyan); font-weight: 700; }}
  .mt-12 {{ margin-top: 12px; }}
  .mt-16 {{ margin-top: 16px; }}
  .comp-table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
  .comp-table th, .comp-table td {{
    border: 1px solid var(--card-border); padding: 8px 10px; text-align: left; vertical-align: middle;
  }}
  .comp-table th {{ background: #13213a; color: #e2e8f0; font-weight: 700; }}
  .comp-table .col-us {{ background: rgba(16,185,129,0.12); color: #a7f3d0; border-color: rgba(16,185,129,0.4); }}
  .comp-table .bad {{ color: #fda4af; }}
  .fig-split {{ display: grid; grid-template-columns: 1.72fr 1fr; gap: 16px; flex: 1; min-height: 0; }}
  .fig-box {{
    background: #ffffff; border-radius: 10px; padding: 6px;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
    border: 1px solid #334155;
  }}
  .fig-box img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .side-metrics {{ display: flex; flex-direction: column; justify-content: space-between; gap: 10px; }}
  .stat-card {{
    background: var(--card); border: 1px solid var(--card-border); border-left: 4px solid var(--cyan);
    border-radius: 10px; padding: 11px 13px; display: flex; flex-direction: column; gap: 3px;
  }}
  .stat-green {{ border-left-color: var(--accent); }}
  .stat-amber {{ border-left-color: var(--amber); }}
  .stat-red {{ border-left-color: var(--red); }}
  .stat-big {{ font-size: 22px; font-weight: 800; color: #ffffff; }}
  .stat-txt {{ font-size: 12.3px; color: #cbd5e1; }}
  .terminal-card {{
    background: #020617; border: 1px solid #1e3a5f; border-radius: 12px; overflow: hidden;
    display: flex; flex-direction: column;
  }}
  .term-bar {{
    background: #0f172a; padding: 8px 14px; font-size: 11.5px; color: #94a3b8;
    display: flex; align-items: center; gap: 7px; border-bottom: 1px solid #1e293b;
  }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .dot.r {{ background: #ef4444; }} .dot.y {{ background: #f59e0b; }} .dot.g {{ background: #10b981; }}
  .term-body {{
    padding: 14px 16px; font-family: "SF Mono", Menlo, monospace; font-size: 11.8px;
    line-height: 1.5; color: #e2e8f0; white-space: pre-wrap;
  }}
  .c-dim {{ color: #64748b; }} .c-cyan {{ color: #38bdf8; }} .c-green {{ color: #34d399; font-weight: 700; }}
  .c-amber {{ color: #fbbf24; font-weight: 700; }}
  .stack-col {{ display: flex; flex-direction: column; gap: 14px; }}
  .slide-footer {{
    position: absolute; bottom: 14px; left: 48px; right: 48px;
    display: flex; justify-content: space-between; font-size: 11px; color: #64748b;
    border-top: 1px solid rgba(148,163,184,0.14); padding-top: 6px;
  }}
  @media print {{
    @page {{ size: 1280px 720px; margin: 0; }}
    body {{ background: var(--bg); }}
    .nav-bar {{ display: none !important; }}
    .slide {{ margin: 0; border: none; border-radius: 0; }}
  }}
</style>
</head>
<body>
<div class="nav-bar">
  <button onclick="go(-1)">&larr; Prev</button>
  <span id="counter">Slide 1 / 15</span>
  <button onclick="go(1)">Next &rarr;</button>
  <button onclick="window.print()">Print / PDF</button>
</div>
{slides_html}
<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  let idx = 0;
  function show(i) {{
    idx = Math.max(0, Math.min(slides.length - 1, i));
    slides[idx].scrollIntoView({{ behavior: 'smooth', block: 'center' }});
    document.getElementById('counter').textContent = `Slide ${{idx + 1}} / ${{slides.length}}`;
  }}
  function go(d) {{ show(idx + d); }}
  window.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') {{ e.preventDefault(); go(1); }}
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(-1); }}
  }});
</script>
</body>
</html>"""

    html_path = OUT / "CausalSim_v8_2_Investor_Pitch_Deck.html"
    html_path.write_text(full_html)
    print(f"Wrote {html_path} ({html_path.stat().st_size/1e6:.2f} MB)")
    return html_path


def chrome_html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome PDF export failed: {res.stderr}")
    print(f"Exported PDF -> {pdf_path} ({pdf_path.stat().st_size/1e6:.2f} MB)")


def md_to_styled_pdf(md_path: Path, pdf_path: Path, doc_title: str) -> None:
    """Clean lightweight Markdown -> publication HTML -> Chrome PDF converter."""
    raw = md_path.read_text()
    lines = raw.splitlines()
    html_parts = []
    in_ul = False
    in_table = False
    table_rows = []

    def inline_fmt(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', s)
        s = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', s)
        s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
        def _clean_tex(m):
            t = m.group(1)
            for a, b in [
                (r'\max', 'max'), (r'\text{Bliss}', 'Bliss'), (r'\text{eff}', 'eff'),
                (r'\Delta', '&Delta;'), (r'\alpha', '&alpha;'), (r'\beta', '&beta;'),
                (r'\gamma', '&gamma;'), (r'\sigma', '&sigma;'), (r'\tau', '&tau;'),
                (r'\theta', '&theta;'), (r'\ge', '&ge;'), (r'\le', '&le;'),
                (r'\equiv', '&equiv;'), (r'\in', '&isin;'), (r'\forall', '&forall;'),
                (r'\cdot', '&middot;'), (r'\mathcal{G}', 'G'), (r'\mathcal{V}', 'V'),
                (r'\mathcal{E}', 'E'), (r'\mathbb{R}', 'R'), (r'\mathbf{0}', '0'),
                ('{', ''), ('}', ''),
            ]:
                t = t.replace(a, b)
            t = re.sub(r'_([A-Za-z0-9,]+)', r'<sub>\1</sub>', t)
            t = re.sub(r'\^([A-Za-z0-9,-]+)', r'<sup>\1</sup>', t)
            return f'<span class="math">{t}</span>'
        s = re.sub(r'\$([^$]+)\$', _clean_tex, s)
        return s

    def flush_table():
        nonlocal in_table, table_rows
        if not table_rows:
            return
        t = ['<table>']
        for i, row in enumerate(table_rows):
            cells = [c.strip() for c in row.strip('|').split('|')]
            if i == 1 and all(re.match(r'^:?-+:?$', c) for c in cells):
                continue
            tag = 'th' if i == 0 else 'td'
            t.append('<tr>' + ''.join(f'<{tag}>{inline_fmt(c)}</{tag}>' for c in cells) + '</tr>')
        t.append('</table>')
        html_parts.append('\n'.join(t))
        in_table = False
        table_rows = []

    for line in lines:
        s = line.strip()
        if s.startswith('|') and s.endswith('|'):
            if in_ul:
                html_parts.append('</ul>'); in_ul = False
            in_table = True
            table_rows.append(s)
            continue
        elif in_table:
            flush_table()

        img_m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', s)
        if img_m:
            if in_ul:
                html_parts.append('</ul>'); in_ul = False
            alt, rel = img_m.group(1), img_m.group(2)
            p = (md_path.parent / rel).resolve()
            if p.exists():
                uri = img_data_uri(p)
                html_parts.append(f'<figure><img src="{uri}" alt="{html.escape(alt)}"/><figcaption>{html.escape(alt)}</figcaption></figure>')
            continue

        if s == '---':
            if in_ul:
                html_parts.append('</ul>'); in_ul = False
            html_parts.append('<hr/>')
        elif s.startswith('### '):
            if in_ul: html_parts.append('</ul>'); in_ul = False
            html_parts.append(f'<h3>{inline_fmt(s[4:])}</h3>')
        elif s.startswith('## '):
            if in_ul: html_parts.append('</ul>'); in_ul = False
            html_parts.append(f'<h2>{inline_fmt(s[3:])}</h2>')
        elif s.startswith('# '):
            if in_ul: html_parts.append('</ul>'); in_ul = False
            html_parts.append(f'<h1>{inline_fmt(s[2:])}</h1>')
        elif s.startswith('- ') or re.match(r'^\d+\.\s+', s):
            if not in_ul:
                html_parts.append('<ul>'); in_ul = True
            item = re.sub(r'^(-|\d+\.)\s+', '', s)
            html_parts.append(f'<li>{inline_fmt(item)}</li>')
        elif s.startswith('$$') and s.endswith('$$'):
            if in_ul: html_parts.append('</ul>'); in_ul = False
            html_parts.append(f'<div class="eq">{html.escape(s[2:-2])}</div>')
        elif s == '':
            if in_ul: html_parts.append('</ul>'); in_ul = False
        else:
            if in_ul: html_parts.append('</ul>'); in_ul = False
            html_parts.append(f'<p>{inline_fmt(s)}</p>')

    if in_table:
        flush_table()
    if in_ul:
        html_parts.append('</ul>')

    doc_html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>{html.escape(doc_title)}</title>
<style>
  @page {{ size: letter; margin: 0.65in 0.7in; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", Arial, sans-serif;
    color: #0f172a; font-size: 9.8pt; line-height: 1.5; max-width: 820px; margin: 0 auto;
  }}
  h1 {{ font-size: 18pt; color: #064e3b; border-bottom: 2px solid #10b981; padding-bottom: 6px; margin: 0 0 12px; }}
  h2 {{ font-size: 13pt; color: #0f172a; border-bottom: 1px solid #cbd5e1; padding-bottom: 3px; margin: 18px 0 8px; page-break-after: avoid; }}
  h3 {{ font-size: 11pt; color: #0369a1; margin: 12px 0 5px; page-break-after: avoid; }}
  p {{ margin: 0 0 8px; text-align: justify; }}
  ul {{ margin: 4px 0 10px; padding-left: 18px; }}
  li {{ margin-bottom: 4px; }}
  code {{ font-family: "SF Mono", Menlo, monospace; font-size: 8.5pt; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; color: #0f766e; }}
  .math {{ font-family: Georgia, serif; font-style: italic; }}
  .eq {{ font-family: "SF Mono", Menlo, monospace; font-size: 8.6pt; background: #f8fafc; border-left: 3px solid #10b981; padding: 8px 12px; margin: 8px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 8pt; page-break-inside: auto; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 5px 6px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #ffffff; font-weight: 600; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  figure {{ margin: 12px 0 14px; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; max-height: 4.3in; object-fit: contain; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figcaption {{ font-size: 8.5pt; color: #475569; margin-top: 4px; font-style: italic; }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 12px 0; }}
</style></head><body>
{''.join(html_parts)}
</body></html>"""
    tmp_html = OUT / f".tmp_{pdf_path.stem}.html"
    tmp_html.write_text(doc_html)
    try:
        chrome_html_to_pdf(tmp_html, pdf_path)
    finally:
        tmp_html.unlink(missing_ok=True)


def build_pptx_deck() -> Path:
    """Build native editable 16:9 PowerPoint deck (.pptx) with embedded figures & speaker notes."""
    live = load_live_demo()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    BG = RGBColor(7, 13, 25)
    CARD = RGBColor(15, 25, 45)
    BORDER = RGBColor(30, 47, 79)
    WHITE = RGBColor(248, 250, 252)
    MUTED = RGBColor(148, 163, 184)
    EMERALD = RGBColor(16, 185, 129)
    CYAN = RGBColor(56, 189, 248)
    AMBER = RGBColor(245, 158, 11)
    RED = RGBColor(244, 63, 94)

    def set_bg(slide):
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = BG

    def add_header(slide, eyebrow: str, title: str, num: int):
        set_bg(slide)
        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.32))
        p = tb.text_frame.paragraphs[0]
        p.text = eyebrow
        p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = EMERALD

        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.56), Inches(12.2), Inches(0.58))
        p2 = tb2.text_frame.paragraphs[0]
        p2.text = title
        p2.font.size = Pt(25); p2.font.bold = True; p2.font.color.rgb = WHITE

        ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(12.2), Inches(0.28))
        pf = ft.text_frame.paragraphs[0]
        pf.text = f"CausalSim v8.2  •  Audit-Verified Investor & Pharma-BD Deck                                                                                            Slide {num} / 15"
        pf.font.size = Pt(9.5); pf.font.color.rgb = MUTED

    def add_card(slide, x, y, w, h, title, bullets, accent=CYAN, body_size=12):
        shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shp.fill.solid(); shp.fill.fore_color.rgb = CARD
        shp.line.color.rgb = accent; shp.line.width = Pt(1.2)
        tf = shp.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.18); tf.margin_right = Inches(0.16)
        tf.margin_top = Inches(0.14); tf.margin_bottom = Inches(0.10)
        p0 = tf.paragraphs[0]
        p0.text = title; p0.font.size = Pt(14); p0.font.bold = True; p0.font.color.rgb = accent
        for b in bullets:
            p = tf.add_paragraph()
            p.text = f"• {b}"
            p.font.size = Pt(body_size); p.font.color.rgb = WHITE; p.space_before = Pt(5)

    def add_notes(slide, text: str):
        slide.notes_slide.notes_text_frame.text = text

    def add_fig_slide(eyebrow, title, num, fig_path, cards, notes):
        s = prs.slides.add_slide(blank)
        add_header(s, eyebrow, title, num)
        # White panel behind figure
        bg_box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.22), Inches(8.15), Inches(5.65))
        bg_box.fill.solid(); bg_box.fill.fore_color.rgb = RGBColor(255, 255, 255)
        bg_box.line.color.rgb = BORDER
        s.shapes.add_picture(str(fig_path), Inches(0.65), Inches(1.30), width=Inches(7.95))
        y = 1.22
        h = (5.65 - 0.14 * (len(cards) - 1)) / len(cards)
        for big, txt, col in cards:
            add_card(s, 8.90, y, 3.88, h, big, [txt], accent=col, body_size=11)
            y += h + 0.14
        add_notes(s, notes)

    # Slide 1: Hero
    s = prs.slides.add_slide(blank)
    set_bg(s)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(1.1), Inches(11.7), Inches(0.5))
    p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    p.text = "SERIES-READY PLATFORM & THERAPEUTIC PORTFOLIO  •  AUDIT-VERIFIED DEC 2026"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = EMERALD

    tb = s.shapes.add_textbox(Inches(0.8), Inches(1.7), Inches(11.7), Inches(1.1))
    p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    p.text = "CausalSim v8.2"
    p.font.size = Pt(58); p.font.bold = True; p.font.color.rgb = WHITE

    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.85), Inches(11.7), Inches(0.6))
    p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    p.text = "The Physics-Locked, Allele-Specific Virtual Cell & Agentic Oncology Combination Oracle"
    p.font.size = Pt(21); p.font.bold = True; p.font.color.rgb = CYAN

    tb = s.shapes.add_textbox(Inches(1.4), Inches(3.55), Inches(10.5), Inches(0.8))
    p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    p.text = "Eliminating black-box AI shortcuts to discover first-in-class, clinical-trial-novel oncology combinations and companion diagnostics in milliseconds."
    p.font.size = Pt(15); p.font.color.rgb = MUTED

    kpis = [
        ("+46.5%", "Double-Unseen OOD Lift vs XGBoost (p=0.0005)"),
        ("0.8625 / 0.9375", "Clinical Stress Test AUROC (dAUC / syn_prob)"),
        ("100%", "Physics (125/125) & Allele Locks (30/30)"),
        ("32 CT=0", "Live-Verified Novel Wave 2 + Wave 3 Leads"),
    ]
    for i, (val, lbl) in enumerate(kpis):
        add_card(s, 0.55 + i * 3.10, 4.75, 2.92, 1.70, val, [lbl], accent=EMERALD, body_size=12)
    add_notes(s, "Open with the headline proof: CausalSim v8.2 is a physics-locked virtual cell delivering +46.5% double-unseen OOD lift over XGBoost, 0.8625/0.9375 clinical stress-test AUROC, 100% physics/allele safety, and 32 live-verified CT=0 therapeutic hypotheses.")

    # Slide 2: Problem
    s = prs.slides.add_slide(blank)
    add_header(s, "01  •  THE $50B+ ONCOLOGY BOTTLENECK", "Why 95% of Oncology Combinations Fail Before Reaching Patients", 2)
    add_card(s, 0.55, 1.30, 5.95, 4.35, "1. Combinatorial Impossibility in Wet Labs", [
        "Precision oncology stratifies tumors by exact mutant alleles (KRAS G12C/D/V, NRAS Q61, PIK3CA/PTEN, EGFR/MET, STK11/KEAP1).",
        "Screening 300+ clinical assets × 50+ genotypes requires >4.5 million pair-cohort matrices — economically impossible empirically.",
        "Pharma defaults to obvious vertical combinations and misses sub-Cmax cross-pathway synergies."
    ], accent=RED, body_size=13)
    add_card(s, 6.80, 1.30, 5.98, 4.35, "2. Black-Box AI Fails Real-World OOD Diligence", [
        "Standard synergy ML (XGBoost, DeepSynergy, GNNs) memorizes drug IDs & cell averages (Bioinformatics 2026 'One-Hot News').",
        "On zero-shot external Capivasertib (AZ-DREAM), EVERY standard ML baseline scores worse than random: XGBoost -0.1336, LightGBM -0.0806, Ridge -0.0820.",
        "Black boxes hallucinate synergy for fabricated molecules and leak KRAS G12C activity into KRAS G12D tumors."
    ], accent=AMBER, body_size=13)
    add_card(s, 0.55, 5.85, 12.23, 1.00, "The Opportunity", [
        "Replace uncalibrated black-box correlation with a differentiable, physics-locked virtual cell that generalizes zero-shot to unseen drugs, unseen mutant alleles, and real TCGA patients."
    ], accent=EMERALD, body_size=13)
    add_notes(s, "Contrast combinatorial impossibility with the proven failure of black-box synergy ML on zero-shot clinical drugs like Capivasertib.")

    # Slide 3: Architecture
    s = prs.slides.add_slide(blank)
    add_header(s, "02  •  THE SCIENTIFIC BREAKTHROUGH", "Physics-Locked 472-Node Signaling ODE + 17 Hard-Isolated Mutant Alleles", 3)
    steps = [
        ("1. Multi-Omic State", ["DepMap RNA/Mut/CNV + ProCan DIA-MS Global Proteomics (#1 gain: +0.0265 r)", "CORAL TCGA Alignment: 3,417 patients (-73.5% MMD, 100% allele match)"]),
        ("2. Cold-Start Kinome DTI", ["Klaeger Kinobeads + ESM-2/ChemBERTa cold-start affinity (#2 gain: +0.0165 r)", "Exact Hill–Langmuir receptor occupancy; scores unseen SMILES"]),
        ("3. 472-Node Signed ODE", ["455 WT signaling proteins + 17 hard-isolated mutant allele nodes", "Self-pruning edge gates remove 41–65% noisy edges; exact 0.0 allele lock"]),
        ("4. Calibrated Readout", ["Bliss ΔAUC + MuSyC (β/α) efficacy/potency decoupling", "Native Virtual CRISPR KO + 90.07% Conformal PI + Platt ECE 0.0429"]),
    ]
    for i, (t, b) in enumerate(steps):
        add_card(s, 0.55 + i * 3.10, 1.30, 2.92, 3.65, t, b, accent=EMERALD if i == 2 else CYAN, body_size=12)
    add_card(s, 0.55, 5.20, 3.92, 1.65, "Un-Hallucinatable by Construction", ["Zero dose, Zqxplorbium, or wrong mutant allele yield exact 0.0000 mathematically."], accent=EMERALD, body_size=11.5)
    add_card(s, 4.70, 5.20, 3.92, 1.65, "Native Virtual CRISPR KO", ["Clamp any of 472 genes to 0 in 138 ms to prove allele vs downstream mechanism."], accent=CYAN, body_size=11.5)
    add_card(s, 8.85, 5.20, 3.93, 1.65, "Zero Cloud GPU Lock-In", ["5-seed pan-cancer ensemble runs live at 16–257 ms on 1 private workstation (REST+MCP)."], accent=AMBER, body_size=11.5)
    add_notes(s, "Walk through the 4-stage differentiable architecture emphasizing why physics and allele locks are enforced mathematically, not learned approximately.")

    # Slide 4: Competitive Moat Table
    s = prs.slides.add_slide(blank)
    add_header(s, "03  •  COMPETITIVE DIFFERENTIATION", "Why CausalSim v8.2 Occupies an Uncontested Structural Moat", 4)
    rows_data = [
        ["Diligence Dimension", "CausalSim v8.2 (Ours)", "Black-Box Synergy ML", "Cell FMs (Arc STATE)", "Docking / Structure", "Phenomics / HTS"],
        ["Double-Unseen Pairs", "r=0.3176 (+46.5% vs XGB)", "Collapses (0.18–0.23)", "Degraded OOD (-0.0262)", "1-protein binding only", "Must screen physically"],
        ["Zero-Shot External Drug", "+rho 0.1579 / +r 0.1978", "Negative (-0.1336)", "No Hill / Kd dosing", "No cellular rebound", "Months / $500k+"],
        ["Physics & Allele Locks", "125/125 & 30/30 Exact 0.0", "Hallucinates synergy", "Blurs point mutations", "No viability physics", "Cannot extrapolate"],
        ["Anti-Shortcut Proof", "Proven (-17.2% / -11.8%)", "Fails permutation tests", "Opaque embeddings", "N/A", "Empirical only"],
        ["Virtual CRISPR KO", "Built-in (138 ms, 5-seed)", "Impossible", "Uncoupled to drug dose", "Impossible", "$100k+ wet-lab screen"],
        ["Clinical Stress AUROC", "0.8625 (prob 0.9375)", "Uncalibrated", "Unvalidated on combos", "N/A", "Only post-hoc"],
        ["Enterprise Readiness", "90.07% PI • ECE 0.043 • MCP", "Fragile batch scripts", "Heavy GPU cluster", "Heavy HPC compute", "Wet-lab robotics capex"],
    ]
    tbl_shape = s.shapes.add_table(len(rows_data), 6, Inches(0.55), Inches(1.25), Inches(12.23), Inches(4.55))
    tbl = tbl_shape.table
    for r_i, row in enumerate(rows_data):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.text = val
            cell.fill.solid()
            if r_i == 0:
                cell.fill.fore_color.rgb = RGBColor(19, 33, 58) if c_i != 1 else RGBColor(6, 78, 59)
            elif c_i == 1:
                cell.fill.fore_color.rgb = RGBColor(10, 48, 40)
            else:
                cell.fill.fore_color.rgb = CARD if r_i % 2 == 1 else RGBColor(11, 20, 36)
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10.5)
            p.font.bold = (r_i == 0 or c_i in (0, 1))
            p.font.color.rgb = EMERALD if (c_i == 1 and r_i > 0) else WHITE
    add_card(s, 0.55, 5.95, 12.23, 0.92, "Empirical Proof Over Hype", [
        "Head-to-head inside identical zero-leakage folds, Arc STATE SE-600M degraded OOD accuracy (-0.0262 r) while real ProCan DIA-MS proteomics delivered +0.0265 r (+0.0527 net advantage)."
    ], accent=EMERALD, body_size=12)
    add_notes(s, "Highlight our head-to-head empirical test against Arc STATE SE-600M and classical ML — proving structural superiority rather than claiming it.")

    # Slides 5–8: Figure-backed proofs
    add_fig_slide("04  •  HARD PROOF #1 — ZERO-LEAKAGE OOD DOMINATION",
                  "Beats Frozen v7 & Every ML Baseline Across All Regimes (2,000-Iter Bootstrap)", 5,
                  FIGS / "fig1_trackA_master_leaderboard.png", [
                      ("+46.5% vs XGBoost", "R3A_unseen2 (both drugs new): r=0.3176 vs XGB 0.2168 (p=0.0005) & +72.4% vs MLP 0.1842", EMERALD),
                      ("8 / 8 Flagship LODO", "Sweeps every held-out drug vs XGBoost (+0.1059 r, p=0.0005) & 7/8 vs v7 (p=0.0010)", CYAN),
                      ("97.4% Prec@1% (R4a)", "37 of top 38 Sanger Validation calls are true hits (r=0.5945, +13.2% vs v7)", EMERALD),
                      ("5.0x AZ-DREAM Zero-Shot", "Unseen rho=0.1924 vs XGB 0.0385; Capivasertib +0.1579 while all ML baselines fail negative", AMBER),
                  ], "Walk investors through the widening advantage as OOD difficulty increases from R2 to R3A_unseen2 and external Capivasertib.")

    add_fig_slide("05  •  HARD PROOF #2 — MECHANISM, NOT SHORTCUTS",
                  "10-Model Ablation Ladder & Gate 3 Anti-Shortcut Permutation Collapse", 6,
                  FIGS / "fig2_ablation_and_antishortcut.png", [
                      ("#1 Gain: +0.0265 r", "ProCan DIA-MS global proteomics delivers the single largest OOD generalization gain", EMERALD),
                      ("#2 Gain: +0.0165 r", "Klaeger Kinobeads + ESM-2/ChemBERTa cold-start DTI powers unseen-drug scoring", CYAN),
                      ("Honest Negative: -0.0262", "Arc STATE SE-600M degraded OOD accuracy (0.4046 vs 0.4308); candidly rejected", AMBER),
                      ("Anti-Shortcut: -17.2%", "Permuting drug targets (-17.2%) or rewiring graph (-11.8%) collapses accuracy", RED),
                  ], "Show why permutation controls answer the 2026 Bioinformatics critique and why dropping SE-600M proves scientific rigor.")

    add_fig_slide("06  •  HARD PROOF #3 — CLINICAL & PHYSICS TRUST GATES",
                  "100% Physics & Allele Compliance + 0.8625 / 0.9375 Clinical Stress Test", 7,
                  FIGS / "fig3_mechanistic_trust_and_clinical_stress.png", [
                      ("AUROC 0.8625 / 0.9375", "Gate 5 Known-Truth Clinical Stress Test (n=26): dAUC 0.8625, syn_prob 0.9375 (ZS 0.9231)", EMERALD),
                      ("125/125 & 30/30", "100% Hill monotonicity, exact 0.0 zero-conc/Zqxplorbium, 100% allele locks (all 5 seeds)", CYAN),
                      ("5/5 Dual CRISPR KO", "Track A 5/5 PTEN+ & 5/5 TP53-; Track B 5/5 TP53- & +7.23% ensemble PTEN+", EMERALD),
                      ("90.07% PI • ECE 0.043", "Split-conformal 90% empirical coverage + zero-leakage OOF Platt calibration (-78.6% ECE)", AMBER),
                  ], "Emphasize that multi-consortium scaling pushed continuous clinical stress-test AUROC above 0.85 while preserving exact physical laws.")

    add_fig_slide("07  •  HARD PROOF #4 — PAN-CANCER MULTI-CONSORTIUM SCALE",
                  "397,601 Rows • 778 Cell Lines • 42 Tissues • 206 Drugs • 4 Consortia", 8,
                  FIGS / "fig4_trackB_pancancer_multiconsortium.png", [
                      ("Multi-LDO AUROC 0.7195", "290,257 OOF pairs across 206 held-out drugs: r=0.2576, Prec@1%=35.6%, obs_auc r=0.5754", CYAN),
                      ("Double-Unseen 0.6567", "29,687 unseen-2 pairs: Prec@1%=33.5%, conservative q90=0.09002 deployed live", EMERALD),
                      ("LCO-2 External +0.2149", "O'Neil zero-shot rho=0.2149 (p=9e-200); AZ Capivasertib r=0.1978 (p=0.00056)", EMERALD),
                      ("594 Unseen Bashi Lines", "LCO-3 zero-shot across 42 cancer tissues achieves AUROC=0.6562", AMBER),
                  ], "Detail Track B generalization across 4 distinct consortia and 594 completely unseen pan-cancer lines.")

    # Slide 9: Live Product Demo
    s = prs.slides.add_slide(blank)
    add_header(s, "08  •  ENTERPRISE PRODUCT LIVE TODAY (FASTAPI REST + MCP)",
               "Unmocked Live Oracle Execution: 64–176 ms on 1 Private Workstation", 9)
    add_card(s, 0.55, 1.25, 6.45, 5.60, "LIVE CAPTURE — causalsim_v8_prod (5 Seeds, MPS)", [
        f"Allele-Lock Guardrail (Sotorasib [G12Ci] in G12D Panc 02.03, {live['allele_lock_guardrail']['ms']} ms): engaged=[], dAUC=0.0000, prob=0.0000, EXACT_PHYSICS_NULL.",
        f"Nonsense-Drug Guardrail (Zqxplorbium + Trametinib, {live['nonsense_drug_guardrail']['ms']} ms): engaged=[], dAUC=0.0000, prob=0.0000, EXACT_PHYSICS_NULL.",
        f"FDA Repurposing Hit (Adagrasib + Inavolisib, G12C NCI-H2122, {live['g12c_fda_repurposing']['ms']} ms): dAUC=+0.10545, PI90=[+0.0154,+0.1955], cal_prob=0.6036, viab 0.72/0.81 -> 0.4813.",
        f"Live Virtual CRISPR KRAS_G12C KO ({live['g12c_crispr_ko']['ms']} ms): wt +0.10545 -> ko 0.0000 (-100.0% loss, 5/5 seeds negative).",
        f"Live 6x6 Dose Surface ({live['g12c_dose_surface']['ms']} ms): max Bliss +0.1202 at 11 nM + 7 nM (5% free Cmax), boundary err = 0.0."
    ], accent=EMERALD, body_size=11.5)
    add_card(s, 7.20, 1.25, 5.58, 3.45, "6 Production REST & MCP Co-Scientist Tools", [
        "/v1/simulate_combo (64–176 ms): Calibrated prob, 90% PI, MuSyC, DLTs",
        "/v1/predict_dose_surface (136 ms): 6x6 Cmax-anchored Bliss grid",
        "/v1/virtual_crispr_ko (138 ms): 5-seed counterfactual ablation",
        "/v1/trace_resistance_pathway (17 ms): 472-node adaptive rebound trace",
        "/v1/evaluate_patient_panel (56 ms): TCGA barcode or clinical NGS JSON",
        "/v1/screen_partners_for_asset (251 ms): 312 drugs or novel SMILES"
    ], accent=CYAN, body_size=11.5)
    add_card(s, 7.20, 4.90, 5.58, 1.95, "Private Pharma VPC & Agentic Ready", [
        "Self-contained container with native Model Context Protocol (MCP) — internal AI co-scientists query proprietary SMILES with zero external egress.",
        "11/11 automated pytest integration & physics tests passing."
    ], accent=AMBER, body_size=11.5)
    add_notes(s, "Offer to run a live blinded query right in the investor meeting using the live FastAPI / MCP server.")

    # Slide 10: Wave 2 + Blind Prospective Proof
    s = prs.slides.add_slide(blank)
    add_header(s, "09  •  BLIND PROSPECTIVE CORROBORATION & WAVE 2 PORTFOLIO",
               "Blind 2025–2026 Wet-Lab Corroboration + KRAS G12 Translational Leads", 10)
    for x, fp in [(0.55, FIGS / "fig5_wave2_discovery_and_tcga.png"), (6.75, FIGS / "fig6_lead_causal_traces_and_dose_surfaces.png")]:
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.22), Inches(6.02), Inches(3.75))
        b.fill.solid(); b.fill.fore_color.rgb = RGBColor(255, 255, 255); b.line.color.rgb = BORDER
        s.shapes.add_picture(str(fp), Inches(x + 0.08), Inches(1.28), height=Inches(3.62))
    add_card(s, 0.55, 5.12, 3.92, 1.82, "Blind Prospective Proof", [
        "Nominated MRTX1133 + Inavolisib (+0.0985, 5/5 KO) with zero 2025–26 training data — independently confirmed in 2025–26 wet-lab spheroids (PMIDs 40625102, 39999911, 42841489)."
    ], accent=EMERALD, body_size=10.8)
    add_card(s, 4.70, 5.12, 3.92, 1.82, "FDA Fast-Track: Adagrasib + Inavolisib", [
        "KRAS G12C NSCLC/CRC (~29,897/yr). Both FDA-approved, CT=0, PM=0, -100% KRAS G12C KO dependence, peak Bliss at 5% free Cmax."
    ], accent=CYAN, body_size=10.8)
    add_card(s, 8.85, 5.12, 3.93, 1.82, "Active RAS(ON): RMC-9805 + SHP2i", [
        "KRAS G12D PDAC (~16,892/yr). Audit of all 8 active zoldonrasib trials confirms 0/8 SHP2i arms; translates via recruiting JAB-3312."
    ], accent=AMBER, body_size=10.8)
    add_notes(s, "Highlight the blind retrospective-to-prospective validation of MRTX1133 + Inavolisib and the immediate FDA repurposing path of Adagrasib + Inavolisib.")

    # Slide 11: Wave 3 Pan-Cancer Breakthroughs
    add_fig_slide("10  •  WAVE 3 PAN-CANCER DISCOVERY CAMPAIGN (BEYOND KRAS G12)",
                  "16 Live-Verified CT=0 Programs Across 5 Indications (~191,615 U.S. Pts/Yr)", 11,
                  FIGS / "fig7_wave3_pancancer_breakthroughs.png", [
                      ("Track 1: FDA Repurposing", "Tovorafenib+Inavolisib (NRAS Q61, Tier 1A, d=1.23); Inavolisib+Gefitinib (+TI 0.0124); Inavolisib+Binimetinib (Tier 1A)", EMERALD),
                      ("Track 2: Recruiting BD", "Inavolisib+Daraxonrasib (16 trials); Avutometinib+Inavolisib (Tier 1A, 12 trials); Inavolisib+Zongertinib (7); Gedatolisib+Erlotinib (+TI)", CYAN),
                      ("Zero-Shot PTEN CDx", "Statistically significant PTEN-loss exclusion rule in UCEC (p=0.0012 & p=0.0479) enriching PIK3CA-mut/PTEN-WT", AMBER),
                      ("PI3K-Free #1 Standout", "Tovorafenib + SHP2i achieved campaign-high selectivity Cohen's d = 1.54 (p=0.0005) without PI3K hyperglycemia", EMERALD),
                  ], "Showcase Wave 3 expansion beyond KRAS G12 into 5 major solid tumor indications with live-verified CT=0 novelty and actionable CDx stratification.")

    # Slide 12: Diligence Integrity
    s = prs.slides.add_slide(blank)
    add_header(s, "11  •  INSTITUTIONAL DILIGENCE RIGOR", "Zero Fabricated Claims — Live 2026 Audit Passed 100%", 12)
    add_card(s, 0.55, 1.30, 3.92, 3.15, "26 / 26 NCT IDs Real", [
        "Every single clinical trial ID cited across all 5 Phase D deliverables was independently live-verified against ClinicalTrials.gov REST API v2.",
        "Zero hallucinated NCT IDs, DOIs, or PMIDs."
    ], accent=EMERALD, body_size=12.5)
    add_card(s, 4.70, 1.30, 3.92, 3.15, "13 / 13 Alias CT=0 Verified", [
        "All Wave 3 flagship pairs checked with full synonym expansion (GDC-0077, DAY101, RMC-6236, BI 1810631, VS-6766) -> 0 trials.",
        "2 non-novel candidates (Venetoclax+Dasatinib CT=11; Inavolisib+Erlotinib CT=1) strictly rejected."
    ], accent=CYAN, body_size=12.5)
    add_card(s, 8.85, 1.30, 3.93, 3.15, "Honest Asset Pruning", [
        "Explicitly flagged MRTX1133 oral-PK halt, Sanofi RMC-4630 exit, and Novartis TNO155 rollover status.",
        "Commercial flagships restricted exclusively to FDA-approved & live-verified RECRUITING 2026 drugs."
    ], accent=AMBER, body_size=12.5)
    add_card(s, 0.55, 4.70, 12.23, 2.15, "Why Radical Honesty Wins Tier-1 Pharma & VC Diligence", [
        "Most AI-bio pitches fail technical diligence in week 1 by hiding negative ablations, raw probability miscalibration, or discontinued assets.",
        "CausalSim v8.2 discloses the negative Arc STATE SE-600M result, fixes raw ECE (0.2006 -> 0.0429), enforces strict p<0.05 CDx rules, discloses PI3K-hub concentration, and pre-registers objective Stage 1A wet-lab kill criteria."
    ], accent=EMERALD, body_size=12.5)
    add_notes(s, "Explain how institutional diligence teams immediately respect transparent negative controls and live-verified asset pruning.")

    # Slide 13: Business Model
    s = prs.slides.add_slide(blank)
    add_header(s, "12  •  DUAL-ENGINE BUSINESS MODEL", "Immediate Enterprise Cashflow + Asymmetric Therapeutic Upside", 13)
    add_card(s, 0.55, 1.30, 5.95, 5.45, "Engine 1: Pharma Co-Scientist Platform (SaaS + MCP)", [
        "Buyers: Top-20 Oncology Pharma & Precision Biotechs (Roche, AZ, BMS, Revolution Medicines, Boehringer Ingelheim, Lilly, Verastem).",
        "Commercial Wedge: 60-day blinded retrospective + prospective bake-off on partner's proprietary Phase 1–3 compounds (including unpublished SMILES).",
        "Pricing: $500k–$1.5M/yr private VPC enterprise license + $2M–$10M clinical partner/biomarker nomination milestones.",
        "Gross Margin: >85% — runs on a single workstation/node with zero massive cloud GPU burn."
    ], accent=EMERALD, body_size=13)
    add_card(s, 6.80, 1.30, 5.98, 5.45, "Engine 2: High-Conviction Asset & Repurposing Pipeline", [
        "Track 1 FDA Repurposing: Rapid Phase 1b/2 IITs on Adagrasib+Inavolisib (G12C) & Tovorafenib+Inavolisib (NRAS Q61) after 4-week CRO proof.",
        "Track 2 Clinical Partnering: Co-develop CDx-stratified combinations (Inavolisib+Daraxonrasib, Inavolisib+Zongertinib, Gedatolisib+Erlotinib) for upfronts + milestones + royalties.",
        "IP Moat: Capture narrow, defensible CDx-stratified (PTEN-intact) + sub-Cmax dose-sparing method-of-use claims backed by prospective wet-lab data."
    ], accent=CYAN, body_size=13)
    add_notes(s, "Detail how Engine 1 generates near-term non-dilutive revenue while Engine 2 captures high-multiple therapeutic upside.")

    # Slide 14: 90-Day Value Inflection
    s = prs.slides.add_slide(blank)
    add_header(s, "13  •  90-DAY EXECUTION & ACTIVE-LEARNING FLYWHEEL",
               "Turnkey Stage 1A Wet-Lab Falsification ($48k–$75k) Unlocks 10x Valuation Step-Up", 14)
    add_card(s, 0.55, 1.35, 3.92, 3.85, "Weeks 1–4: Stage 1A CRO Screen", [
        "Execute 6x6 sub-Cmax Bliss/Loewe checkerboards on top 4 flagship programs (Adagrasib+Inavolisib, Tovorafenib+Inavolisib, Inavolisib+Zongertinib/Gedatolisib+Erlotinib, RMC-9805+JAB-3312).",
        "Include matched WT negative controls, primary human donor PBMCs, and 24h phospho-PD markers ($48k–$75k turnkey)."
    ], accent=CYAN, body_size=12)
    add_card(s, 4.70, 1.35, 3.92, 3.85, "Weeks 5–8: Objective Go/No-Go", [
        "GO only if: Bliss >= +0.08 at <=0.7x free Cmax in >=2/3 lines, >=1.8x WT selectivity, PBMC viability >=75%, >=60% dual phospho-PD suppression.",
        "Advance passing hits directly into 120h 3D ULA tumor spheroids & PDX planning."
    ], accent=EMERALD, body_size=12)
    add_card(s, 8.85, 1.35, 3.93, 3.85, "Weeks 9–12: v8.3 Flywheel & BD", [
        "Feed prospective 6x6 & phospho-PD data into CausalSim v8.3 active-learning loop.",
        "File provisional CDx + dose-sparing IP and kick off 3 Top-20 Pharma blinded bake-offs."
    ], accent=AMBER, body_size=12)
    add_card(s, 0.55, 5.45, 12.23, 1.40, "Capital Efficiency Thesis", [
        "One prospectively confirmed CT=0 wet-lab hit with verified PBMC Therapeutic Index (>2x) and phospho-PD confirmation multiplies enterprise value 10x for less than $75k in wet-lab spend."
    ], accent=EMERALD, body_size=13)
    add_notes(s, "Show how minimal capital ($48k-$75k) retires the #1 diligence risk — prospective wet-lab validation — within 30 days.")

    # Slide 15: Investment Ask & Data Room
    s = prs.slides.add_slide(blank)
    add_header(s, "14  •  INVESTMENT ASK & COMPLETE DATA ROOM",
               "Milestone-Gated Seed / Series A to Scale the First Physics-Locked Virtual Cell", 15)
    add_card(s, 0.55, 1.30, 5.95, 5.45, "Recommended Capital Allocation (18-Month Runway)", [
        "35% Wet-Lab Validation & Active Learning: Stage 1A/1B 2D+3D spheroid & PDX validation across top 6 Wave 2/3 programs + primary PBMC TI + phospho-proteomics loop for v8.3.",
        "35% Platform & Causal Engine Expansion: Expand ODE graph to immuno-oncology/ADC/epigenetic pathways, enterprise VPC/MCP hardening, & Pharma onboarding engineers.",
        "20% Pharma BD, IP & Clinical Translation: Formal FTO & provisional CDx/dose-sparing filings, 3+ Top-20 Pharma blinded bake-offs, Phase 1b IIT protocol setup.",
        "10% Operations & Clinical Oncology SAB."
    ], accent=EMERALD, body_size=12.5)
    add_card(s, 6.80, 1.30, 5.98, 5.45, "Complete Audit-Ready Data Room Included Today", [
        "CAUSALSIM_V8_2_RESEARCH_MANUSCRIPT.pdf — Full publication manuscript",
        "PROOF_OF_CONCEPT_AND_DIFFERENTIATION.pdf — Competitive proof & live capture",
        "CausalSim_v8_2_Investor_Demo.mp4 — 1080p narrated executive & live product demo",
        "PHASE_D_REPORT.md & INVESTOR_PHARMA_DILIGENCE_V8.md — Complete audit logs",
        "WAVE3_BREAKTHROUGH_DOSSIERS.md & WETLAB_CRO_PLAYBOOK_V8.md — CRO protocols",
        "Live Sandbox: Interactive FastAPI + MCP server ready for live diligence testing today."
    ], accent=CYAN, body_size=12.5)
    add_notes(s, "Close with the concrete ask, milestone-gated capital efficiency, and invite investors to test the live REST/MCP server directly.")

    pptx_path = OUT / "CausalSim_v8_2_Investor_Pitch_Deck.pptx"
    prs.save(str(pptx_path))
    print(f"Wrote PPTX -> {pptx_path} ({pptx_path.stat().st_size/1e6:.2f} MB)")
    return pptx_path


if __name__ == "__main__":
    html_deck = build_html_deck()
    chrome_html_to_pdf(html_deck, OUT / "CausalSim_v8_2_Investor_Pitch_Deck.pdf")
    build_pptx_deck()
    md_to_styled_pdf(
        OUT / "CAUSALSIM_V8_2_RESEARCH_MANUSCRIPT.md",
        OUT / "CAUSALSIM_V8_2_RESEARCH_MANUSCRIPT.pdf",
        "CausalSim v8.2 — Full Research Manuscript",
    )
    md_to_styled_pdf(
        OUT / "PROOF_OF_CONCEPT_AND_DIFFERENTIATION.md",
        OUT / "PROOF_OF_CONCEPT_AND_DIFFERENTIATION.pdf",
        "CausalSim v8.2 — Proof of Concept & Competitive Differentiation",
    )
    print("ALL DECK & DOCUMENT ARTIFACTS GENERATED SUCCESSFULLY!")
