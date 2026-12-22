"""Parallel resumable downloader for all Phase D (CausalSim v8) public datasets.

Downloads verified public datasets into data_external/phaseD/:
1. DepMap 24Q4 OmicsSomaticMutations.csv (exact ProteinChange allele annotations)
2. ProCan-DepMapSanger 8,498-protein DIA-MS proteomics across 949 cancer cell lines
3. Bashi et al. 2024 (Cancer Discovery) GDSC Pan-Cancer 7x7 Matrix Screens (GDSC007-010, Sandpiper-01, NLME & Well stats)
4. Klaeger et al. 2017 (Science) Kinobeads clinical kinase inhibitor apparent Kd (aan4368_Table_S2.xlsx + klaeger_matrix.csv)
5. NCI-ALMANAC ComboDrugGrowth_Nov2017.zip
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

PHASED_DIR = Path("./data_external/phaseD")
PHASED_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST: Dict[str, str] = {
    # 1. DepMap 24Q4 exact ProteinChange MAF / Somatic Mutations
    "DepMap24Q4_OmicsSomaticMutations.csv": "https://ndownloader.figshare.com/files/51065732",
    # 2. ProCan-DepMapSanger DIA-MS Global Proteomics (8,498 proteins x 949 lines)
    "ProCan-DepMapSanger_protein_matrix_8498_averaged.txt": "https://ndownloader.figshare.com/files/34411172",
    "ProCan-DepMapSanger_mapping_file_averaged.txt": "https://ndownloader.figshare.com/files/34411133",
    # 3. Bashi et al. 2024 Cancer Discovery Pan-Cancer GDSC 7x7 Matrix Screens
    "bashi2024_gdsc007_matrix_results.csv": "https://ndownloader.figshare.com/files/39806602",
    "bashi2024_gdsc008_matrix_results.csv": "https://ndownloader.figshare.com/files/39806650",
    "bashi2024_gdsc009_matrix_results.csv": "https://ndownloader.figshare.com/files/39806656",
    "bashi2024_gdsc010_matrix_results.csv": "https://ndownloader.figshare.com/files/44311796",
    "bashi2024_sandpiper01_matrix_results.csv": "https://ndownloader.figshare.com/files/39806584",
    "bashi2024_matrix_nlme_stats.zip": "https://ndownloader.figshare.com/files/45451366",
    "bashi2024_matrix_well_stats.zip": "https://ndownloader.figshare.com/files/45451363",
    # 4. Klaeger et al. 2017 Science Kinobeads apparent Kd
    "klaeger2017_aan4368_Table_S2.xlsx": "https://raw.githubusercontent.com/polinavino/kinase-selectivity-definitions/main/aan4368_Table_S2.xlsx",
    "klaeger2017_matrix.csv": "https://raw.githubusercontent.com/polinavino/kinase-selectivity-definitions/main/klaeger_matrix.csv",
    # 5. NCI-ALMANAC
    "nci_almanac_ComboDrugGrowth_Nov2017.zip": "https://wiki.nci.nih.gov/download/attachments/338237347/ComboDrugGrowth_Nov2017.zip",
}


def download_one(filename: str, url: str) -> Tuple[str, int, str]:
    target = PHASED_DIR / filename
    tmp = PHASED_DIR / f".{filename}.part"
    if target.exists() and target.stat().st_size > 1000:
        return filename, target.stat().st_size, "cached"
    t0 = time.time()
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CausalSim-v8/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.rename(target)
            sz = target.stat().st_size
            dt = time.time() - t0
            print(f"[DONE] {filename}: {sz/1e6:.1f} MB in {dt:.1f}s", flush=True)
            return filename, sz, "downloaded"
        except Exception as e:
            if attempt == 3:
                print(f"[FAIL] {filename}: {e}", flush=True)
                return filename, 0, f"error: {e}"
            time.sleep(2.0 * (attempt + 1))
    return filename, 0, "error"


def main() -> None:
    print(f"Downloading {len(MANIFEST)} Phase D files into {PHASED_DIR}...", flush=True)
    summary = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_one, fn, url): (fn, url) for fn, url in MANIFEST.items()}
        for fut in as_completed(futs):
            fn, sz, st = fut.result()
            summary[fn] = {"url": MANIFEST[fn], "bytes": sz, "status": st}
    with open(PHASED_DIR / "download_manifest.json", "w") as f:
        json.dump(summary, f, indent=2)
    ok = sum(1 for v in summary.values() if v["bytes"] > 0)
    print(f"\nCompleted {ok}/{len(MANIFEST)} downloads.", flush=True)


if __name__ == "__main__":
    main()
