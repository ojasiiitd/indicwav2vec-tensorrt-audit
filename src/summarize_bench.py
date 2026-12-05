"""Print phase-3 speed results (results/bench_*.json) as tables and write results/bench_grid.csv, bench_e2e.csv."""
import glob
import json
import os

import pandas as pd

from common import RESULTS

ORDER = ["pt32", "pt16", "ort32", "trt32", "trt16", "trt16_legacy"]


def load(part, b):
    p = os.path.join(RESULTS, f"bench_{part}_{b}.json")
    return json.load(open(p)) if os.path.exists(p) else None


grid = []
for b in ORDER:
    d = load("grid", b)
    for r in (d or {}).get("rows", []):
        grid.append({"backend": b, "B": r["batch"], "audio_s": r["audio_s"], "mean_ms": r["lat_mean_ms"],
                     "p99_ms": r["lat_p99_ms"], "clips_s": r["clips_per_s"], "RTFx": r["rtfx"],
                     "mem_GB": r["gpu_mem_gb"]})
g = pd.DataFrame(grid)
g.to_csv(os.path.join(RESULTS, "bench_grid.csv"), index=False)
print("== model-only latency/throughput (fixed shapes)\n", g.to_string(index=False))

e2e = []
for b in ORDER:
    d = load("e2e", b)
    if not d:
        continue
    for k in ("bs1_pass1", "bs1_pass2", "bs16_pass1", "bs16_pass2"):
        v = d[k]
        e2e.append({"backend": b, "run": k, "wall_s": v["wall_s"], "RTFx": v["rtfx"], "clips_s": v["clips_per_s"],
                    "p50_ms": v["batch_lat_p50_ms"], "p95_ms": v["batch_lat_p95_ms"], "max_ms": v["batch_lat_max_ms"]})
    audio = d["audio_s"]
e = pd.DataFrame(e2e)
e.to_csv(os.path.join(RESULTS, "bench_e2e.csv"), index=False)
print(f"\n== end-to-end CV11 test set ({audio} s of audio)\n", e.to_string(index=False))

print("\n== shape-change cost")
for f in sorted(glob.glob(os.path.join(RESULTS, "bench_switch_*.json"))):
    d = json.load(open(f))
    print(d["backend"], {k: v for k, v in d.items() if k not in ("part", "backend", "env")})
