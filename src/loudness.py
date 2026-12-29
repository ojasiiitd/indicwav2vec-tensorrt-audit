"""WER difference between a run and run B in four equal groups of clips by waveform standard deviation.

Usage: loudness.py <project_root> <dataset> <run>
  run C_pt32_nopad_raw: no normalization; run K_trt16_dyn_bucket_norm: correctly fed TensorRT FP16
"""
import json, os, pickle, re, sys
import numpy as np
import jiwer
from scipy.stats import spearmanr
root, ds, run = sys.argv[1:4]
pre = {"cv11": "cv11", "kathbath": "kb"}[ds]  # prefix of the result files
ORIG = re.compile(r"[^\u0900-\u097f\s]")
rows = pickle.load(open(os.path.join(root, "data", f"{ds}_16k.pkl"), "rb"))
std = np.array([float(np.std(r["audio"])) for r in rows])
load = lambda n: [json.loads(l) for l in open(os.path.join(root, "results", f"{pre}_{n}.preds.jsonl"))]
B, C = load("B_pt32_nopad_norm"), load(run)
assert [r["ref"] for r in rows] == [r["ref"] for r in B] == [r["ref"] for r in C]
def cnt(r):
    ref = ORIG.sub("", r["ref"])
    if not ref.strip(): return (0, 0)
    m = jiwer.process_words(ref, r["hyp"] if r["hyp"].strip() else "<empty>")
    return (m.substitutions + m.deletions + m.insertions, m.hits + m.substitutions + m.deletions)
b, c = np.array([cnt(r) for r in B]), np.array([cnt(r) for r in C])
print(ds, "n", len(rows), "std pct 5/25/50/75/95:", np.round(np.percentile(std, [5, 25, 50, 75, 95]), 4), "min", std.min(), "max", std.max(), "mean|DC|", np.mean([abs(float(np.mean(r["audio"]))) for r in rows]))
q = np.quantile(std, [0, .25, .5, .75, 1]); g = np.clip(np.searchsorted(q, std, side="right") - 1, 0, 3)
for i in range(4):
    m = g == i
    wb, wc = 100 * b[m, 0].sum() / b[m, 1].sum(), 100 * c[m, 0].sum() / c[m, 1].sum()
    rng = np.random.default_rng(0); n = m.sum(); W = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    d = 100 * (W @ (c[m, 0] - b[m, 0])) / (W @ b[m, 1]); lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"Q{i+1} std {q[i]:.4f}-{q[i+1]:.4f} n={n} WER_B {wb:.2f} WER_{run[0]} {wc:.2f} delta {wc-wb:+.2f} [{lo:+.2f},{hi:+.2f}]")
ok = b[:, 1] > 0
d = (c[ok, 0] - b[ok, 0]) / b[ok, 1]
print("spearman(std, delta clip WER)", spearmanr(std[ok], d))
