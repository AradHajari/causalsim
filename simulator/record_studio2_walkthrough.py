#!/usr/bin/env python3
"""
Record a REAL, UNMOCKED 1080p 30fps Live Product Walkthrough Video of CausalGym + CausalSim Studio 2.0.

Launches the actual FastAPI + 5-seed CausalSim v8.2 MPS server, drives real Google Chrome via
Playwright with smooth cursor motion, live SSE streaming, interactive tooltips, Virtual CRISPR
bypass graphs, PyTorch autograd continuous dose optimization, Cold-Start SMILES DTI projection,
and verified 44,216-experiment Sim-to-Real proof.

Output:
    results/phaseD/investor_package/CausalGym_Studio_v2_Live_Walkthrough.mp4
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(".")
OUT = ROOT / "results" / "phaseD" / "investor_package"
OUT.mkdir(parents=True, exist_ok=True)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PORT = 8786
URL = f"http://127.0.0.1:{PORT}/"


def wait_for_health(timeout: float = 45.0) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return r.read().decode()
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("uvicorn failed to become healthy within timeout")


def smooth_move(page, tx: float, ty: float, cur: list, steps: int = 16):
    sx, sy = cur[0], cur[1]
    for i in range(1, steps + 1):
        u = i / steps
        u = u * u * (3 - 2 * u)
        nx, ny = sx + (tx - sx) * u, sy + (ty - sy) * u
        page.evaluate("([x,y]) => window.moveDemoCursor(x, y, false)", [nx, ny])
        page.mouse.move(nx, ny)
        time.sleep(0.016)
    cur[0], cur[1] = tx, ty


def glide_and_click(page, selector: str, cur: list, steps: int = 16, pause_after: float = 0.45):
    loc = page.locator(selector).first
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if not box:
        raise RuntimeError(f"Element not visible: {selector}")
    tx, ty = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
    smooth_move(page, tx, ty, cur, steps=steps)
    page.evaluate("([x,y]) => window.moveDemoCursor(x, y, true)", [tx, ty])
    loc.click()
    time.sleep(0.14)
    page.evaluate("([x,y]) => window.moveDemoCursor(x, y, false)", [tx, ty])
    time.sleep(pause_after)


def glide_hover_locator(page, loc, cur: list, steps: int = 14, pause_after: float = 1.6):
    box = loc.bounding_box()
    if not box:
        return
    tx, ty = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
    smooth_move(page, tx, ty, cur, steps=steps)
    page.mouse.move(tx, ty)
    time.sleep(pause_after)


def set_caption(page, step: str, msg: str):
    page.evaluate("([s, m]) => window.setWalkthroughCaption(s, m)", [step, msg])


def wait_idle(page, btn_selector: str, timeout: int = 60000):
    page.wait_for_function(
        "(sel) => { const b = document.querySelector(sel); return b && !b.disabled; }",
        arg=btn_selector,
        timeout=timeout,
    )


def main():
    print("Starting real live FastAPI + 5-seed CausalSim v8.2 MPS server...")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "simulator.api_server:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        health = wait_for_health()
        print("Live server healthy:", health)

        with tempfile.TemporaryDirectory() as tmpdir:
            vdir = Path(tmpdir)
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path=CHROME,
                    headless=True,
                    args=["--window-size=1920,1080", "--disable-gpu-sandbox"],
                )
                context = browser.new_context(
                    viewport={"width": 1920, "height": 1080},
                    device_scale_factor=1,
                    record_video_dir=str(vdir),
                    record_video_size={"width": 1920, "height": 1080},
                )
                page = context.new_page()
                page.goto(URL, wait_until="networkidle")
                time.sleep(1.8)

                cur = [960.0, 540.0]

                # =====================================================================
                # ACT 1: TAB 1 — LIVE AUTONOMOUS RESCUE AGENT IN CAUSALGYM (~24s)
                # =====================================================================
                set_caption(
                    page,
                    "01 • CAUSALGYM AUTONOMOUS AGENT",
                    "Live 4-stage AI Scientist solving PAAD trial rescue (177 real TCGA patients • 5-seed MPS ODE)",
                )
                glide_and_click(page, "#btn-launch-agent", cur, pause_after=0.3)
                # Watch real-time SSE streaming across Stages 1 → 2 → 3 → 4
                wait_idle(page, "#btn-launch-agent", timeout=60000)
                time.sleep(1.5)

                # Read exact live rendered metrics so walkthrough captions always match the screen 1:1
                evals_txt = page.locator("#ag-kpi-evals").inner_text().strip()
                traps_txt = page.locator("#ag-kpi-traps").inner_text().strip()
                win_txt = page.locator("#ag-kpi-best-drug").inner_text().replace("Winner:", "").strip()
                set_caption(
                    page,
                    "01 • ANTI-REWARD-HACKING PARETO",
                    f"{evals_txt} live 5-seed ODE evals • {traps_txt} toxic/supra-Cmax traps blocked (×) • Sub-Cmax winner: {win_txt}",
                )
                # Hover a blocked crimson trap node, then the emerald winner node on Pareto SVG
                pareto_nodes = page.locator("#ag-pareto-svg .pt-node")
                n_pts = pareto_nodes.count()
                if n_pts >= 4:
                    # Find one blocked trap (contains two <line> crosshairs) and the winner (contains <text>)
                    trap_loc = page.locator("#ag-pareto-svg .pt-node:has(line)").first
                    if trap_loc.count() > 0:
                        glide_hover_locator(page, trap_loc, cur, pause_after=2.0)
                    win_loc = page.locator("#ag-pareto-svg .pt-node:has(text)").first
                    if win_loc.count() > 0:
                        glide_hover_locator(page, win_loc, cur, pause_after=2.2)

                # Clear tooltip and pan briefly down to show full Executive Playbook & log
                smooth_move(page, 1480, 620, cur, steps=10)
                page.evaluate("window.scrollTo({top: 220, behavior: 'smooth'})")
                time.sleep(2.2)
                page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
                time.sleep(0.8)

                # =====================================================================
                # ACT 2: TAB 2 — CLINICAL TRIAL RESCUE & AUTOMATED CDx (~18s)
                # =====================================================================
                set_caption(
                    page,
                    "02 • CLINICAL TRIAL RESCUE & AUTO-CDx",
                    "TCGA PAAD (N=177): Daraxonrasib monotherapy vs Everolimus rescue + live Mann-Whitney / Fisher CDx discovery",
                )
                glide_and_click(page, "#tab-trial", cur, pause_after=0.35)
                page.select_option("#tr-cohort", "PAAD")
                page.select_option("#tr-anchor", "Daraxonrasib")
                page.select_option("#tr-partner", "Everolimus")
                glide_and_click(page, "#btn-run-trial", cur, pause_after=0.3)
                wait_idle(page, "#btn-run-trial", timeout=30000)
                time.sleep(1.2)

                # Toggle Before (Monotherapy) -> After Rescue waterfall live!
                base_r = page.locator("#tr-kpi-base").inner_text().strip()
                resc_r = page.locator("#tr-kpi-resc").inner_text().strip()
                conv_r = page.locator("#tr-kpi-conv").inner_text().strip()
                cdx_p = page.locator("#tr-cdx-p").inner_text().strip()
                set_caption(
                    page,
                    "02 • BEFORE → AFTER RESCUE WATERFALL",
                    f"Before: {base_r} → After Everolimus: {resc_r} ({conv_r} non-resp converted) • Auto-CDx {cdx_p}",
                )
                glide_and_click(page, "#btn-wf-before", cur, pause_after=2.1)
                glide_and_click(page, "#btn-wf-after", cur, pause_after=1.4)

                # Hover two individual real TCGA patients on the waterfall
                wf_bars = page.locator("#tr-waterfall-svg .wf-bar")
                if wf_bars.count() > 90:
                    glide_hover_locator(page, wf_bars.nth(40), cur, pause_after=1.6)
                    glide_hover_locator(page, wf_bars.nth(105), cur, pause_after=1.6)

                # Scroll to show Automated CDx rule ($44.7M* savings, 298 patients saved) + 11-biomarker table
                smooth_move(page, 960, 420, cur, steps=8)
                page.evaluate("window.scrollTo({top: 460, behavior: 'smooth'})")
                time.sleep(2.8)
                page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
                time.sleep(0.7)

                # =====================================================================
                # ACT 3: TAB 3 — VIRTUAL CRISPR RESISTANCE & NOVEL IP TARGETS (~16s)
                # =====================================================================
                set_caption(
                    page,
                    "03 • VIRTUAL CRISPR & NOVEL IP TARGETS",
                    "Batched Virtual CRISPR scan in PAAD non-responders: 472-node bypass graph + First-in-Class IP",
                )
                glide_and_click(page, "#tab-crispr", cur, pause_after=0.35)
                glide_and_click(page, "#btn-run-crispr", cur, pause_after=0.3)
                wait_idle(page, "#btn-run-crispr", timeout=40000)
                time.sleep(1.3)

                # Hover top Druggable Escape node (PTK2) and Undrugged IP node (GRB2/BIRC2) in 472-node bypass SVG
                g_nodes = page.locator("#cr-graph-svg .cg-node")
                if g_nodes.count() >= 10:
                    ptk2 = page.locator("#cr-graph-svg .cg-node", has_text="PTK2").first
                    if ptk2.count() > 0:
                        glide_hover_locator(page, ptk2, cur, pause_after=1.6)
                    grb2 = page.locator("#cr-graph-svg .cg-node", has_text="GRB2").first
                    if grb2.count() > 0:
                        glide_hover_locator(page, grb2, cur, pause_after=1.7)

                # Scroll down cleanly to compare Column A (Primary Druggable), Column B (Undrugged IP) & Excluded TSGs
                smooth_move(page, 960, 420, cur, steps=8)
                page.evaluate("window.scrollTo({top: 430, behavior: 'smooth'})")
                time.sleep(2.4)
                page.evaluate("window.scrollTo({top: 680, behavior: 'smooth'})")
                time.sleep(2.0)
                page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
                time.sleep(0.7)

                # =====================================================================
                # ACT 4: TAB 4 — DIFFERENTIABLE DOSE + COLD-START SMILES + SIM-TO-REAL (~20s)
                # =====================================================================
                set_caption(
                    page,
                    "04 • DIFFERENTIABLE AUTOGRAD DOSE STUDIO",
                    "PyTorch Adam backprops through 5-seed CausalSim ODE strictly inside human free Cmax bounds",
                )
                glide_and_click(page, "#tab-dose", cur, pause_after=0.35)
                glide_and_click(page, "#btn-run-dose", cur, pause_after=0.3)
                wait_idle(page, "#btn-run-dose", timeout=40000)
                time.sleep(1.5)

                # Hover two cells on the 6x6 cohort dose surface
                hm_cells = page.locator("#ds-heatmap-svg .hm-cell")
                if hm_cells.count() >= 30:
                    glide_hover_locator(page, hm_cells.nth(17), cur, pause_after=1.5)
                    glide_hover_locator(page, hm_cells.nth(23), cur, pause_after=1.5)

                # Run live Cold-Start SMILES DTI projection + chemist biochemical target anchor (EGFR:10 nM)
                set_caption(
                    page,
                    "04 • COLD-START SMILES & SIM-TO-REAL PROOF",
                    "Filtered KinomeDTI (zero cadherins/TSGs) + optional EGFR:10 nM biochemical anchor & 44,216-exp Safe Hit proof",
                )
                page.fill("#sm-known-targets", "EGFR:10")
                glide_and_click(page, "#btn-run-smiles", cur, pause_after=0.3)
                wait_idle(page, "#btn-run-smiles", timeout=30000)
                time.sleep(1.8)

                # Scroll down to hold crisply on Verified Sim-to-Real Transfer Proof (Safe & Efficacious Hits vs Naive 0%)
                smooth_move(page, 1100, 480, cur, steps=10)
                page.evaluate("window.scrollTo({top: 480, behavior: 'smooth'})")
                time.sleep(3.5)
                # Briefly toggle Raw Unfiltered Hits then back to Safe & Efficacious Hits
                glide_and_click(page, "#s2r-mode-raw", cur, steps=10, pause_after=1.5)
                glide_and_click(page, "#s2r-mode-safe", cur, steps=10, pause_after=2.5)

                video_path = page.video.path()
                context.close()
                browser.close()

            out_mp4 = OUT / "CausalGym_Studio_v2_Live_Walkthrough.mp4"
            print(f"Transcoding raw live capture {video_path} -> {out_mp4}...")
            subprocess.run(
                [
                    FFMPEG, "-y",
                    "-i", str(video_path),
                    "-c:v", "libx264",
                    "-preset", "medium",
                    "-crf", "17",
                    "-pix_fmt", "yuv420p",
                    "-r", "30",
                    "-movflags", "+faststart",
                    str(out_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"SUCCESS -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()


if __name__ == "__main__":
    main()
