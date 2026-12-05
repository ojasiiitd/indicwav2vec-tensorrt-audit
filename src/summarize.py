"""Print all accuracy results as a table (and write results/summary.csv)."""
import glob
import json
import os

import pandas as pd

from common import RESULTS

rows = []
for p in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
    r = json.load(open(p))
    if "wer_orig" not in r:
        continue
    c = r["config"]
    prec = c["precision"]
    if c["backend"] in ("ort", "trt"):  # precision is baked into the model file, not the CLI flag
        prec = "fp16" if "fp16" in (c.get("model") or "") else "fp32"
    pad = f"bucket{c['bucket']}" if c.get("bucket") else c["pad"]
    rows.append({"name": r["name"], "backend": c["backend"], "prec": prec, "pad": pad,
                 "norm": c["norm"], "mask": c["mask"], "n": r["n"], "WER_orig": r["wer_orig"],
                 "WER_strict": r["wer_strict"], "CER_strict": r["cer_strict"], "sec": r["eval_seconds"]})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RESULTS, "summary.csv"), index=False)
print(df.to_string(index=False))
