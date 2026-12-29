"""Score whisper_run.py output with paired bootstrap intervals. Usage: whisper_score.py <analysis_dir> <dataset> [partial]

Whisper writes punctuation, so hypotheses get the same cleaning as the references.
"strict" also removes the danda and digits' punctuation-like marks (U+0964, U+0965, U+0970) from both sides.
"""
import glob, json, re, sys
import numpy as np, jiwer
d, ds = sys.argv[1:3]; partial = len(sys.argv) > 3
ORIG, DANDA = re.compile(r"[^\u0900-\u097f\s]"), re.compile(r"[\u0964\u0965\u0970]")
rows = sorted((json.loads(l) for f in glob.glob(f"{d}/whisper_{ds}_shard*.jsonl") for l in open(f, encoding="utf-8")), key=lambda r: r["i"])
n = len(rows)
if not partial: assert [r["i"] for r in rows] == list(range(n)) and n == {"cv11": 2894, "kathbath": 3151}[ds], n
names = list(rows[0]["hyps"]); std = np.array([r["std"] for r in rows]); cache = {}
def cnt(ref, h):
    if (ref, h) not in cache:
        m = jiwer.process_words(ref, h if h.strip() else "<empty>"); cache[ref, h] = (m.substitutions + m.deletions + m.insertions, m.hits + m.substitutions + m.deletions)
    return cache[ref, h]
def table(clean):
    E, N = np.zeros((n, len(names)), np.float32), np.zeros(n, np.float32)
    for i, r in enumerate(rows):
        ref = clean(r["ref"])
        if not ref.strip(): continue
        for j, m in enumerate(names): E[i, j], N[i] = cnt(ref, clean(r["hyps"][m]))
    return E, N
E, N = table(lambda t: ORIG.sub("", t)); ES, NS = table(lambda t: DANDA.sub(" ", ORIG.sub("", t)))
W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10000).astype(np.float32)
q = np.clip(np.searchsorted(np.quantile(std, [0, .25, .5, .75, 1]), std, side="right") - 1, 0, 3)
ix = names.index
def line(a, b, m=slice(None), E=E, N=N):
    lo, hi = np.percentile(100 * (W[:, m] @ (E[m, ix(a)] - E[m, ix(b)])) / (W[:, m] @ N[m]), [2.5, 97.5])
    wa, wb = (100 * E[m, ix(k)].sum() / N[m].sum() for k in (a, b))
    return f"{wa:.2f} vs {wb:.2f}  delta {wa-wb:+.2f} [{lo:+.2f},{hi:+.2f}]"
print("==", ds, n, "ref words", int(N.sum()))
for a, b in (("fp32_raw", "fp32_norm"), ("fp16_raw", "fp32_raw"), ("fp16_norm", "fp32_norm"), ("1.0", "fp16_norm")):
    same = 100 * np.mean([r["hyps"][a] == r["hyps"][b] for r in rows])
    print(f"{a} - {b}: {line(a, b)} same {same:.1f}% | strict {line(a, b, E=ES, N=NS)}")
for k in range(4): print(f"Q{k+1} raw-norm: {line('fp32_raw', 'fp32_norm', q == k)} | fp16: {line('fp16_raw', 'fp32_raw', q == k)}")
for l in names[4:]: print(f"level {l:>5s}: {line(l, '1.0')} | strict {line(l, '1.0', E=ES, N=NS)}")
print("hit length limit:", {m: sum(m in r["cut"] for r in rows) for m in names})
keep = np.array([not r["cut"] for r in rows]); print("without those clips,", int(keep.sum()), "left")
for a, b in (("fp32_raw", "fp32_norm"), ("fp16_raw", "fp32_raw"), ("0.01", "1.0"), ("0.1", "1.0"), ("5.0", "1.0")): print(f"   {a} - {b}: {line(a, b, keep)}")
