"""Publication-grade 300-DPI Figure 7: Wave 3 Pan-Cancer Breakthrough Discovery Campaign."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

PHASED_DIR = Path("./results/phaseD")
FIG_DIR = PHASED_DIR / "figures"

# Clean Nature/Science-inspired styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

COHORT_SHORT = {
    "EGFR_MET_NSCLC": "EGFR/MET NSCLC",
    "NRAS_Q61_MELANOMA": "NRAS Q61 Mel",
    "PIK3CA_PTEN_TNBC": "PIK3CA/PTEN TNBC",
    "PIK3CA_PTEN_ENDOMETRIAL": "PIK3CA/PTEN UCEC",
    "STK11_KEAP1_NSCLC": "STK11/KEAP1 NSCLC",
    "RB1_MYC_LUNG": "RB1/MYC Lung",
}

COHORT_COLORS = {
    "EGFR_MET_NSCLC": "#1B4F72",
    "NRAS_Q61_MELANOMA": "#B03A2E",
    "PIK3CA_PTEN_TNBC": "#7D3C98",
    "PIK3CA_PTEN_ENDOMETRIAL": "#117864",
    "STK11_KEAP1_NSCLC": "#B9770E",
    "RB1_MYC_LUNG": "#566573",
}


def _check_figure_qa(fig: plt.Figure) -> List[str]:
    """Strict renderer bounding-box QA: detects text-text, text-legend, and tick-tick overlaps."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    issues: List[str] = []

    def _overlap_frac(b1, b2) -> float:
        x0 = max(b1.x0, b2.x0)
        y0 = max(b1.y0, b2.y0)
        x1 = min(b1.x1, b2.x1)
        y1 = min(b1.y1, b2.y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        inter = (x1 - x0) * (y1 - y0)
        min_a = min(b1.width * b1.height, b2.width * b2.height)
        return inter / max(min_a, 1e-9)

    for ax_i, ax in enumerate(fig.axes):
        # Skip tiny colorbar axes
        if ax.get_position().width < 0.04:
            continue
        items: List[Tuple[str, Any]] = []
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                bb = t.get_window_extent(renderer=ren)
                if bb.width > 1 and bb.height > 1:
                    items.append((f"txt:{t.get_text()[:22]}", bb))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            items.append(("legend", leg.get_window_extent(renderer=ren)))
        ttl = ax.title
        if ttl.get_visible() and ttl.get_text().strip():
            items.append((f"title:{ttl.get_text()[:22]}", ttl.get_window_extent(renderer=ren)))

        # Check pairwise collisions among texts/legend/title
        for i in range(len(items)):
            n1, b1 = items[i]
            # Clipping check against figure boundary
            if b1.x0 < fig_bb.x0 - 2 or b1.x1 > fig_bb.x1 + 2 or b1.y0 < fig_bb.y0 - 2 or b1.y1 > fig_bb.y1 + 2:
                issues.append(f"Ax{ax_i} CLIPPED: {n1}")
            for j in range(i + 1, len(items)):
                n2, b2 = items[j]
                if _overlap_frac(b1, b2) > 0.04:
                    issues.append(f"Ax{ax_i} OVERLAP: {n1} <-> {n2}")

        # Check x-tick & y-tick collisions
        xt = [t.get_window_extent(renderer=ren) for t in ax.get_xticklabels() if t.get_visible() and t.get_text().strip()]
        for i in range(len(xt)):
            for j in range(i + 1, len(xt)):
                if _overlap_frac(xt[i], xt[j]) > 0.05:
                    issues.append(f"Ax{ax_i} XTICK OVERLAP #{i}-#{j}")
        yt = [t.get_window_extent(renderer=ren) for t in ax.get_yticklabels() if t.get_visible() and t.get_text().strip()]
        for i in range(len(yt)):
            for j in range(i + 1, len(yt)):
                if _overlap_frac(yt[i], yt[j]) > 0.05:
                    issues.append(f"Ax{ax_i} YTICK OVERLAP #{i}-#{j}")

    return issues


def make_fig7_wave3() -> Tuple[Path, List[str]]:
    data = json.loads((PHASED_DIR / "wave3_discoveries.json").read_text())
    discs = data["discoveries"]
    passed = [d for d in discs if d["gates_passed"]["all_7_gates_pass"]]
    held = [d for d in discs if not d["gates_passed"]["all_7_gates_pass"]]
    q90 = float(data["conformal_q90_used"])

    fig = plt.figure(figsize=(17.5, 11.2), dpi=300)
    gs = gridspec.GridSpec(
        2, 3,
        height_ratios=[1.18, 0.92],
        width_ratios=[1.12, 1.12, 1.05],
        hspace=0.36,
        wspace=0.32,
        left=0.06, right=0.97, top=0.91, bottom=0.07,
    )

    fig.suptitle(
        "CausalSim v8.2 Wave 3 Pan-Cancer Breakthrough Discovery Campaign (16 Seven-Gate CT=0 Hits Across 5 Non-KRAS-G12 Cohorts)",
        fontsize=12.5, fontweight="bold", y=0.965, color="#102030",
    )

    # =========================================================================
    # PANEL A: DepMap vs CORAL-Aligned TCGA Synergy Landscape (Track 1 vs Track 2)
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    axA.set_title("A. DepMap vs TCGA-Aligned Synergy Landscape (n=18 Audited)", pad=8, loc="left")
    axA.axvline(q90, color="#C0392B", ls="--", lw=1.1, alpha=0.85, zorder=1)
    axA.axvspan(q90, 0.132, color="#FDEDEC", alpha=0.45, zorder=0)
    axA.plot([0.035, 0.130], [0.035, 0.130], color="#BDC3C7", ls=":", lw=1.0, zorder=1)

    for d in passed:
        is_t1 = d["track"] == "Track1_FDA_Repurposing"
        col = "#0E7490" if is_t1 else "#D97706"
        mk = "o" if is_t1 else "D"
        sz = 45 + (d["est_us_annual_patients"] / 66234.0) * 165
        axA.scatter(
            d["depmap_delta_auc"], d["tcga_aligned_delta_auc"],
            s=sz, c=col, marker=mk, edgecolors="#111827", linewidths=0.7, alpha=0.92, zorder=4,
        )
    for d in held:
        axA.scatter(
            d["depmap_delta_auc"], d["tcga_aligned_delta_auc"],
            s=70, c="#7F8C8D", marker="X", edgecolors="#2C3E50", linewidths=0.7, alpha=0.85, zorder=3,
        )

    # Curated non-overlapping callouts for 6 diverse showcase hits
    callouts_A = [
        ("TNO155", "Inavolisib", "EGFR_MET_NSCLC", "TNO155+Inav\n(EGFR/MET)", (-54, 12)),
        ("Inavolisib", "Binimetinib", "EGFR_MET_NSCLC", "Inav+Bini\n(FDA, EGFR/MET)", (-10, -34)),
        ("Tovorafenib", "Inavolisib", "NRAS_Q61_MELANOMA", "Tovo+Inav\n(FDA, NRAS)", (-68, 10)),
        ("Gedatolisib", "TNO155", "PIK3CA_PTEN_TNBC", "Geda+TNO155\n(TNBC)", (-62, -16)),
        ("Gedatolisib", "Erlotinib", "PIK3CA_PTEN_ENDOMETRIAL", "Geda+Erlo\n(UCEC, TI>0)", (10, 14)),
        ("Inavolisib", "Gefitinib", "STK11_KEAP1_NSCLC", "Inav+Gefi\n(FDA, STK11, TI>0)", (12, -16)),
    ]
    for da, db, cid, lbl, (dx, dy) in callouts_A:
        match = [x for x in discs if x["drug_a"] == da and x["drug_b"] == db and x["cohort_id"] == cid]
        if match:
            m = match[0]
            axA.annotate(
                lbl,
                xy=(m["depmap_delta_auc"], m["tcga_aligned_delta_auc"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.8, fontweight="bold", color="#1F2937",
                arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.7),
                zorder=6,
            )

    axA.text(q90 + 0.0018, 0.036, "Tier 1A:\nsingle-pair\nPI90 > 0", fontsize=6.9, color="#922B21", fontweight="bold", va="bottom")
    axA.set_xlabel("DepMap Biomarker+ Mean ΔAUC (5-Seed)")
    axA.set_ylabel("CORAL-Aligned TCGA Patient Mean ΔAUC")
    axA.set_xlim(0.040, 0.130)
    axA.set_ylim(0.032, 0.125)
    leg_A = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0E7490", markeredgecolor="#111827", markersize=6.5, label="Track 1: FDA-FDA (CT=0)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#D97706", markeredgecolor="#111827", markersize=6.0, label="Track 2: Active Clinical (CT=0)"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#7F8C8D", markeredgecolor="#2C3E50", markersize=6.5, label="Gate 5 HOLD (CT>0)"),
    ]
    axA.legend(handles=leg_A, loc="upper left", frameon=True, framealpha=0.92, edgecolor="#E5E7EB", fontsize=7.0)
    axA.grid(alpha=0.22, lw=0.6)

    # =========================================================================
    # PANEL B: Biomarker Selectivity Forest Plot (Top 10 Diverse 7-Gate PASS Hits)
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    axB.set_title("B. Biomarker Selectivity (2,000-Iter Bootstrap 95% CI)", pad=8, loc="left")

    # Select 10 showcase CT=0 hits spanning all 5 cohorts & diverse mechanism classes
    showcase_keys = [
        ("TNO155", "Inavolisib", "EGFR_MET_NSCLC"),
        ("Inavolisib", "Binimetinib", "EGFR_MET_NSCLC"),
        ("Inavolisib", "Daraxonrasib", "EGFR_MET_NSCLC"),
        ("Tovorafenib", "Inavolisib", "NRAS_Q61_MELANOMA"),
        ("Tovorafenib", "TNO155", "NRAS_Q61_MELANOMA"),
        ("Avutometinib", "Inavolisib", "NRAS_Q61_MELANOMA"),
        ("Gedatolisib", "TNO155", "PIK3CA_PTEN_TNBC"),
        ("Gedatolisib", "Erlotinib", "PIK3CA_PTEN_ENDOMETRIAL"),
        ("Inavolisib", "Zongertinib", "PIK3CA_PTEN_ENDOMETRIAL"),
        ("Inavolisib", "Gefitinib", "STK11_KEAP1_NSCLC"),
    ]
    show_B = []
    for da, db, cid in showcase_keys:
        m = [x for x in passed if x["drug_a"] == da and x["drug_b"] == db and x["cohort_id"] == cid]
        if m:
            show_B.append(m[0])
    # Sort descending by selectivity delta
    show_B.sort(key=lambda x: x["selectivity"]["selectivity_delta"])

    y_pos = np.arange(len(show_B))
    axB.axvline(0.0, color="#374151", ls="--", lw=0.9, zorder=1)
    for idx_y, d in enumerate(show_B):
        s = d["selectivity"]
        col = COHORT_COLORS[d["cohort_id"]]
        val = s["selectivity_delta"]
        lo = max(0.0, val - s["ci95_low"])
        hi = max(0.0, s["ci95_high"] - val)
        mk = "o" if d["track"] == "Track1_FDA_Repurposing" else "D"
        axB.errorbar(
            val, idx_y, xerr=[[lo], [hi]], fmt=mk, color=col,
            ecolor=col, elinewidth=1.4, capsize=2.8, markersize=5.5,
            markeredgecolor="#111827", markeredgewidth=0.6, zorder=4,
        )
        p_txt = "p<.001" if s["p_boot_one_sided"] < 0.001 else f"p={s['p_boot_one_sided']:.3f}"
        axB.text(s["ci95_high"] + 0.0012, idx_y, f"+{val:.3f} ({p_txt})", va="center", fontsize=6.9, color="#1F2937")

    y_labels_B = [
        f"{d['drug_a']}+{d['drug_b']} [{COHORT_SHORT[d['cohort_id']]}]"
        for d in show_B
    ]
    axB.set_yticks(y_pos)
    axB.set_yticklabels(y_labels_B, fontsize=7.2)
    axB.set_xlabel("Biomarker+ minus Matched WT Control ΔAUC (95% CI)")
    axB.set_xlim(-0.002, 0.048)
    axB.grid(axis="x", alpha=0.22, lw=0.6)

    # =========================================================================
    # PANEL C: Therapeutic Index (Target vs Lymphoid) & CDx Resistance Markers
    # =========================================================================
    axC = fig.add_subplot(gs[0, 2])
    axC.set_title("C. Therapeutic Index & CDx Co-Mutation Attenuation", pad=8, loc="left")

    # Show 7 key hits: left bars = TI margin vs lymphoid, right annotations = CDx resistance marker
    cdx_show_keys = [
        ("Inavolisib", "Gefitinib", "STK11_KEAP1_NSCLC", "Inav+Gefi (STK11)"),
        ("Gedatolisib", "Erlotinib", "PIK3CA_PTEN_ENDOMETRIAL", "Geda+Erlo (UCEC)"),
        ("Inavolisib", "Zongertinib", "PIK3CA_PTEN_ENDOMETRIAL", "Inav+Zong (UCEC)"),
        ("TNO155", "Erlotinib", "STK11_KEAP1_NSCLC", "TNO+Erlo (STK11)"),
        ("Inavolisib", "Binimetinib", "EGFR_MET_NSCLC", "Inav+Bini (EGFR)"),
        ("TNO155", "Inavolisib", "EGFR_MET_NSCLC", "TNO+Inav (EGFR)"),
        ("Gedatolisib", "TNO155", "PIK3CA_PTEN_TNBC", "Geda+TNO (TNBC)"),
    ]
    rows_C = []
    for da, db, cid, short_l in cdx_show_keys:
        m = [x for x in passed if x["drug_a"] == da and x["drug_b"] == db and x["cohort_id"] == cid]
        if m:
            r = m[0]
            cdx_m = r["cdx_depmap_stratification"].get("top_resistance_marker")
            cdx_d = float(cdx_m["delta_mut_minus_wt"]) if cdx_m else 0.0
            cdx_g = f"{cdx_m['gene']} (p={cdx_m['p_value']:.2f})" if cdx_m else "Broadly active"
            rows_C.append((short_l, float(r["ti_margin_vs_lymphoid"]), cdx_d, cdx_g))

    yC = np.arange(len(rows_C))
    h = 0.36
    ti_vals = [r[1] for r in rows_C]
    cdx_vals = [r[2] for r in rows_C]
    ti_cols = ["#117864" if v >= 0 else "#D97706" for v in ti_vals]
    axC.axvline(0.0, color="#1F2937", lw=0.9, zorder=2)
    axC.barh(yC + h / 2, ti_vals, height=h, color=ti_cols, edgecolor="#111827", lw=0.5, label="TI Margin (Target − Lymphoid)")
    axC.barh(yC - h / 2, cdx_vals, height=h, color="#8E44AD", alpha=0.85, edgecolor="#111827", lw=0.5, label="CDx Co-Mut Attenuation (Mut − WT)")

    for i, (_, tv, cv, cg) in enumerate(rows_C):
        if tv >= 0:
            axC.text(tv + 0.0012, i + h / 2, f"{tv:+.3f}", va="center", ha="left", fontsize=6.6, color="#0B5345", fontweight="bold")
        else:
            axC.text(0.0012, i + h / 2, f"{tv:+.3f}", va="center", ha="left", fontsize=6.5, color="#935116")
        if cv < 0:
            axC.text(0.0012, i - h / 2, cg, va="center", ha="left", fontsize=6.5, color="#5B2C6F")

    axC.set_yticks(yC)
    axC.set_yticklabels([r[0] for r in rows_C], fontsize=7.2)
    axC.invert_yaxis()
    axC.set_xlim(-0.036, 0.036)
    axC.set_xlabel("ΔAUC Shift (TI Margin or CDx Attenuation)")
    axC.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#E5E7EB", fontsize=6.7)
    axC.grid(axis="x", alpha=0.22, lw=0.6)

    # =========================================================================
    # PANELS D, E, F: Real 6x6 Cmax-Anchored 2D Bliss Dose Surfaces (Top 3 Archetypes)
    # =========================================================================
    surf_specs = [
        (gs[1, 0], "D. Tier 1A Track 2 Flagship (EGFR/MET NSCLC)", "TNO155", "Inavolisib", "EGFR_MET_NSCLC"),
        (gs[1, 1], "E. Tier 1A Track 1 FDA Lead (NRAS Q61 Mel)", "Tovorafenib", "Inavolisib", "NRAS_Q61_MELANOMA"),
        (gs[1, 2], "F. Positive-TI Track 2 Lead (PIK3CA/PTEN UCEC)", "Gedatolisib", "Erlotinib", "PIK3CA_PTEN_ENDOMETRIAL"),
    ]
    frac_labels = ["0", "0.05×", "0.15×", "0.35×", "0.7×", "1×"]

    for spec, title_s, da, db, cid in surf_specs:
        ax = fig.add_subplot(spec)
        m = [x for x in passed if x["drug_a"] == da and x["drug_b"] == db and x["cohort_id"] == cid][0]
        ds = m["dose_surface_summary"]
        grid = np.array(ds["bliss_excess_grid"], dtype=float)
        vmax = max(0.14, float(grid.max()) * 1.05)
        im = ax.imshow(grid, origin="lower", cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")

        # Mark peak & clinical 1x Cmax crosshair
        pk_r, pk_c = np.unravel_index(int(np.argmax(grid)), grid.shape)
        ax.scatter([pk_c], [pk_r], marker="*", s=160, c="#00E5FF", edgecolors="#0F172A", linewidths=0.9, zorder=6)
        ax.axhline(4.5, color="#0284C7", ls="--", lw=0.9, alpha=0.85)
        ax.axvline(4.5, color="#0284C7", ls="--", lw=0.9, alpha=0.85)

        # Annotate cell values only on key diagonal/peak entries or cleanly across all non-zero cells
        for r_i in range(6):
            for c_i in range(6):
                val = grid[r_i, c_i]
                if r_i == 0 or c_i == 0:
                    continue
                txt_col = "white" if val > 0.62 * vmax else "#111827"
                ax.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color=txt_col)

        ax.set_xticks(range(6))
        ax.set_xticklabels(frac_labels, fontsize=7.2)
        ax.set_yticks(range(6))
        ax.set_yticklabels(frac_labels, fontsize=7.2)
        ax.set_xlabel(f"{db} (×Cmax,free = {m['conc_b_cmax_uM']*1000:.0f} nM)", fontsize=8.0)
        ax.set_ylabel(f"{da} (×Cmax,free = {m['conc_a_cmax_uM']*1000:.0f} nM)", fontsize=8.0)
        ax.set_title(
            f"{title_s}\n{da} + {db} in {m['rep_cell_display']} | Sub-0.7×Cmax Peak={ds['sub_cmax_07x_max_bliss']:+.3f} | CT=0",
            fontsize=8.3, fontweight="bold", pad=6, loc="left",
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("Bliss Excess", fontsize=7.2)
        cbar.ax.tick_params(labelsize=6.8)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig7_wave3_pancancer_breakthroughs.png"
    issues = _check_figure_qa(fig)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[Fig7] Saved {out_path} | QA issues={len(issues)}")
    for iss in issues:
        print("  QA:", iss)
    return out_path, issues


if __name__ == "__main__":
    make_fig7_wave3()
