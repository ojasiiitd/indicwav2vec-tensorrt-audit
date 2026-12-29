"""Score mms_run.py output with paired bootstrap intervals. Usage: mms_score.py <analysis_dir> <dataset>"""
import glob, json, re, sys, unicodedata
import numpy as np, jiwer
d, ds = sys.argv[1:3]
ORIG = re.compile(r"[^\u0900-\u097f\s]"); NFD = lambda t: unicodedata.normalize("NFD", t)
rows = sorted((json.loads(l) for f in glob.glob(f"{d}/mms_{ds}_shard*.jsonl") for l in open(f)), key=lambda r: r["i"])
n = len(rows); assert [r["i"] for r in rows] == list(range(n)) and n == {"cv11": 2894, "kathbath": 3151}[ds], n
names = list(rows[0]["hyps"]); std = np.array([r["std"] for r in rows]); cache = {}
def cnt(ref, h):
    if (ref, h) not in cache:
        m = jiwer.process_words(ref, h if h.strip() else "<empty>"); cache[ref, h] = (m.substitutions + m.deletions + m.insertions, m.hits + m.substitutions + m.deletions)
    return cache[ref, h]
E, N = np.zeros((n, len(names)), np.float32), np.zeros(n, np.float32)
EN, NN = np.zeros((n, 2)), np.zeros(n)
for i, r in enumerate(rows):
    ref = ORIG.sub("", r["ref"])
    if not ref.strip(): continue
    for j, m in enumerate(names): E[i, j], N[i] = cnt(ref, r["hyps"][m])
    for j, m in enumerate(("fp32_norm", "fp32_raw")): EN[i, j], NN[i] = cnt(NFD(ref), NFD(r["hyps"][m]))
W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10000).astype(np.float32)
q = np.clip(np.searchsorted(np.quantile(std, [0, .25, .5, .75, 1]), std, side="right") - 1, 0, 3)
ix = names.index; ci = lambda a, b, m=slice(None): np.percentile(100 * (W[:, m] @ (E[m, a] - E[m, b])) / (W[:, m] @ N[m]), [2.5, 97.5])
def line(a, b, m=slice(None)):
    lo, hi = ci(ix(a), ix(b), m); wa, wb = (100 * E[m, ix(k)].sum() / N[m].sum() for k in (a, b))
    return f"{wa:.2f} vs {wb:.2f}  delta {wa-wb:+.2f} [{lo:+.2f},{hi:+.2f}]"
print("==", ds, n, "ref words", int(N.sum()), "| NFD-normalized WER norm/raw:", *np.round(100 * EN.sum(0) / NN.sum(), 2))
for a, b in (("fp32_raw", "fp32_norm"), ("fp16_norm", "fp32_norm"), ("fp16_raw", "fp32_raw"), ("1.0", "fp32_norm")):
    same = 100 * np.mean([r["hyps"][a] == r["hyps"][b] for r in rows])
    print(f"{a} - {b}: {line(a, b)} same {same:.1f}% empty {sum(not r['hyps'][a].strip() for r in rows)}")
for k in range(4): print(f"Q{k+1} raw: {line('fp32_raw', 'fp32_norm', q == k)} | fp16: {line('fp16_norm', 'fp32_norm', q == k)}")
for l in names[4:]: print(f"level {l:>5s}: {line(l, '1.0')}")
