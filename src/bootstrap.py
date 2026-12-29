"""Paired bootstrap over utterances from saved transcripts. Usage: boot.py <results_dir>"""
import json, os, re, sys, unicodedata
import numpy as np
import jiwer
from transformers import Wav2Vec2CTCTokenizer

RES = sys.argv[1]
N_BOOT, SEED = 10000, 0
tok = Wav2Vec2CTCTokenizer.from_pretrained("ai4bharat/indicwav2vec-hindi")
allowed = {k for k in tok.get_vocab() if len(k) == 1 and k != "|"} | {" "}
ORIG = re.compile(r"[^\u0900-\u097f\s]")

def strict(t):
    t = unicodedata.normalize("NFD", t)
    return " ".join("".join(c if c in allowed else " " for c in t).split())

def counts(name, mode):
    rows = [json.loads(l) for l in open(os.path.join(RES, name + ".preds.jsonl"))]
    out, ids = [], []
    for i, r in enumerate(rows):
        ref = ORIG.sub("", r["ref"]) if mode == "orig" else strict(r["ref"])
        hyp = r["hyp"] if mode == "orig" else strict(r["hyp"])
        if not ref.strip():
            continue
        m = jiwer.process_words(ref, hyp if hyp.strip() else "<empty>")
        out.append((m.substitutions, m.deletions, m.insertions, m.hits + m.substitutions + m.deletions))
        ids.append(i)
    return np.array(out), ids, [r["hyp"] for r in rows]

RUNS = {"cv11": dict(A="A_pipeline_fp16_pad", Alm="A_lm_pipeline_fp16_pad", B="B_pt32_nopad_norm", C="C_pt32_nopad_raw",
        D="D_pt32_pad_normfull", D3="D3_pt32_pad_norm", D2="D2_pt32_pad_norm_mask", B2="B2_pt32_bucket_norm_mask",
        F="F_pt16_nopad_norm", E="E_pt32_pad_raw", E2="E2_pt16_pad_raw", G="G_ort32_legacy_pad_raw",
        H="H_trt16_legacy_pad_raw", H2="H2_trt16_legacy_pad_normfull", I="I_ort32_dyn_nopad_norm",
        J="J_trt32_dyn_bucket_norm", K="K_trt16_dyn_bucket_norm", K2="K2_trt16_dyn_pad_norm_mask"),
        "kb": dict(B="B_pt32_nopad_norm", C="C_pt32_nopad_raw", K="K_trt16_dyn_bucket_norm")}
EXTRA = {"cv11": [("H", "E"), ("H2", "D"), ("H", "H2"), ("E", "D"), ("K2", "D2"), ("H2", "A")], "kb": []}
rng = np.random.default_rng(SEED)
for ds, runs in RUNS.items():
    for mode in ("orig", "strict"):
        c = {k: counts(f"{ds}_{v}", mode) for k, v in runs.items()}
        n = len(c["B"][0]); assert all(x[1] == c["B"][1] for x in c.values())
        W = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(np.float32)
        ref = c["B"][0][:, 3].astype(np.float32); den = W @ ref
        bs = {k: 100 * (W @ x[0][:, :3].sum(1).astype(np.float32)) / den for k, x in c.items()}
        pt = {k: 100 * x[0][:, :3].sum() / ref.sum() for k, x in c.items()}
        print(f"\n== {ds} {mode}: scored={n} ref_words={int(ref.sum())}")
        for k, x in c.items():
            lo, hi = np.percentile(bs[k], [2.5, 97.5]); d = bs[k] - bs["B"]; dl, dh = np.percentile(d, [2.5, 97.5])
            s = 100 * x[0][:, :3].sum(0) / ref.sum()
            same = 100 * np.mean([a == b for a, b in zip(x[2], c["B"][2])])
            print(f"{k:4s} WER {pt[k]:.2f} [{lo:.2f},{hi:.2f}]  d_vs_B {pt[k]-pt['B']:+.2f} [{dl:+.2f},{dh:+.2f}]  S/D/I {s[0]:.2f}/{s[1]:.2f}/{s[2]:.2f}  same_as_B {same:.1f}%  empty {sum(not h.strip() for h in x[2])}")
        for a, b in EXTRA[ds]:
            dl, dh = np.percentile(bs[a] - bs[b], [2.5, 97.5])
            same = 100 * np.mean([p == q for p, q in zip(c[a][2], c[b][2])])
            print(f"  {a}-{b}: {pt[a]-pt[b]:+.2f} [{dl:+.2f},{dh:+.2f}] same {same:.1f}%")
