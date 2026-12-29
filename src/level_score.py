"""Score level_sweep.py output. Usage: level_score.py <file.jsonl>"""
import json, re, sys
import numpy as np, jiwer
ORIG = re.compile(r"[^\u0900-\u097f\s]")
rows = [json.loads(l) for l in open(sys.argv[1])]
names = list(rows[0]["hyps"]); std = np.array([r["std"] for r in rows])
err = np.zeros((len(rows), len(names))); ref_n = np.zeros(len(rows))
for i, r in enumerate(rows):
    ref = ORIG.sub("", r["ref"])
    if not ref.strip(): continue
    for j, n in enumerate(names):
        h = r["hyps"][n]; m = jiwer.process_words(ref, h if h.strip() else "<empty>")
        err[i, j] = m.substitutions + m.deletions + m.insertions
        ref_n[i] = m.hits + m.substitutions + m.deletions
rng = np.random.default_rng(0); n = len(rows)
W = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(np.float32)
base = names.index("1.0"); bs = 100 * (W @ err.astype(np.float32)) / (W @ ref_n.astype(np.float32))[:, None]
q = np.clip(np.searchsorted(np.quantile(std, [0, .25, .5, .75, 1]), std, side="right") - 1, 0, 3)
print(sys.argv[1], n)
for j, nm in enumerate(names):
    w = 100 * err[:, j].sum() / ref_n.sum(); lo, hi = np.percentile(bs[:, j] - bs[:, base], [2.5, 97.5])
    g = [100 * err[q == k, j].sum() / ref_n[q == k].sum() for k in range(4)]
    print(f"{nm:>5s} WER {w:.2f}  d_vs_1 {w-100*err[:,base].sum()/ref_n.sum():+.2f} [{lo:+.2f},{hi:+.2f}]  by original level Q1..Q4: " + " ".join(f"{v:.2f}" for v in g))
