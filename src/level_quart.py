"""Loss at level 0.1 relative to level 1, by original clip level, with bootstrap intervals. Usage: level_quart.py <file.jsonl> ..."""
import json, re, sys
import numpy as np, jiwer
ORIG = re.compile(r"[^\u0900-\u097f\s]")
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]; std = np.array([r["std"] for r in rows]); d = {}
    q = np.clip(np.searchsorted(np.quantile(std, [0, .25, .5, .75, 1]), std, side="right") - 1, 0, 3)
    for nm in ("0.1", "1.0"):
        e = []
        for r in rows:
            ref = ORIG.sub("", r["ref"]); h = r["hyps"][nm]
            m = jiwer.process_words(ref, h if h.strip() else "<empty>")
            e.append((m.substitutions + m.deletions + m.insertions, m.hits + m.substitutions + m.deletions))
        d[nm] = np.array(e)
    rng = np.random.default_rng(0)
    for k in range(4):
        a, b = d["0.1"][q == k], d["1.0"][q == k]; n = len(a); W = rng.multinomial(n, np.full(n, 1/n), size=10000)
        x = 100 * (W @ (a[:, 0] - b[:, 0])) / (W @ b[:, 1])
        print(f, f"Q{k+1} loss at 0.1: {100*(a[:,0].sum()-b[:,0].sum())/b[:,1].sum():.3f}", np.round(np.percentile(x, [2.5, 97.5]), 2))
