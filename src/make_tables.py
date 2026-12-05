"""Generate LaTeX tables for the paper directly from results/*.json -> paper/tables/*.tex.

accuracy.tex  - one-factor-at-a-time ablation (CV11) + Kathbath confirmation
speed_grid.tex, speed_e2e.tex - from repeated benchmark runs (bench_*_rN.json), mean ± std over repeats
"""
import glob
import json
import os
import re

import numpy as np

from common import RESULTS, ROOT

OUT = os.path.join(ROOT, "paper", "tables")
os.makedirs(OUT, exist_ok=True)


def res(name):
    return json.load(open(os.path.join(RESULTS, f"{name}.json")))


# ----------------------------------------------------------------------------- accuracy
ACC_ROWS = [  # (run name, id, runtime label, description)
    ("cv11_A_pipeline_fp16_pad", "A", "HF pipeline", "original baseline setup"),
    ("cv11_B_pt32_nopad_norm", "B", "PyTorch", "reference"),
    ("cv11_C_pt32_nopad_raw", "C", "PyTorch", "no normalization"),
    ("cv11_D_pt32_pad_normfull", "D", "PyTorch", "pad, then normalize"),
    ("cv11_D3_pt32_pad_norm", "D3", "PyTorch", "normalize, pad, no mask"),
    ("cv11_D2_pt32_pad_norm_mask", "D2", "PyTorch", "normalize, pad, mask"),
    ("cv11_B2_pt32_bucket_norm_mask", "B2", "PyTorch", "1-s buckets, mask"),
    ("cv11_F_pt16_nopad_norm", "F", "PyTorch", "FP16"),
    ("cv11_E_pt32_pad_raw", "E", "PyTorch", "legacy TRT input"),
    ("cv11_E2_pt16_pad_raw", "E2", "PyTorch", "legacy TRT input, FP16"),
    ("cv11_G_ort32_legacy_pad_raw", "G", "ORT", "legacy ONNX, legacy input"),
    ("cv11_H_trt16_legacy_pad_raw", "H", "TensorRT", "legacy engine, legacy input"),
    ("cv11_H2_trt16_legacy_pad_normfull", "H2", "TensorRT", "legacy engine, normalized"),
    ("cv11_I_ort32_dyn_nopad_norm", "I", "ORT", "dynamic ONNX"),
    ("cv11_J_trt32_dyn_bucket_norm", "J", "TensorRT", "dynamic engine"),
    ("cv11_K_trt16_dyn_bucket_norm", "K", "TensorRT", "dynamic engine"),
    ("cv11_K2_trt16_dyn_pad_norm_mask", "K2", "TensorRT", "dynamic engine, pad to 170k"),
]
KB_ROWS = [("kb_B_pt32_nopad_norm", "B", "PyTorch", "reference"),
           ("kb_C_pt32_nopad_raw", "C", "PyTorch", "no normalization"),
           ("kb_K_trt16_dyn_bucket_norm", "K", "TensorRT", "dynamic engine")]


def acc_fields(r):
    c = r["config"]
    prec = c["precision"]
    if c["backend"] in ("ort", "trt"):
        prec = "fp16" if "fp16" in (c.get("model") or "") else "fp32"
    if c.get("bucket"):
        inp = "1-s bucket"
    elif c["pad"]:
        inp = "pad 170k"
    else:
        inp = "exact"
    norm = {"none": "--", "real": "yes", "full": "yes$^\\dagger$"}[c["norm"]]
    mask = "yes" if c["mask"] else "--"
    if c["backend"] == "pipeline":  # the HF feature extractor normalizes whatever it is given (here: pre-padded audio)
        norm, mask = ("yes$^\\dagger$" if c["pad"] else "yes"), "--"
    return prec.upper(), inp, norm, mask


ref_cv = res("cv11_B_pt32_nopad_norm")["wer_orig"]
ref_kb = res("kb_B_pt32_nopad_norm")["wer_orig"]
lines = [r"\begin{table*}[t]", r"\centering",
         r"\caption{One-factor-at-a-time accuracy audit (greedy CTC, batch size 1 except A). "
         r"WER$_\mathrm{orig}$ uses the original reference cleaning; WER$_\mathrm{strict}$/CER keep only characters "
         r"the CTC vocabulary can emit. $\Delta$ is relative to reference B of the same dataset. "
         r"$^\dagger$normalized after padding.}",
         r"\label{tab:accuracy}", r"\small",
         r"\begin{tabular}{llllllrrrr}", r"\toprule",
         r"ID & Runtime & Prec. & Input length & Norm. & Mask & WER$_\mathrm{orig}$ & $\Delta$ & WER$_\mathrm{strict}$ & CER \\",
         r"\midrule", r"\multicolumn{10}{l}{\emph{Common Voice 11 Hindi test (2{,}894 clips)}} \\"]


def acc_line(name, rid, runtime, ref):
    r = res(name)
    prec, inp, norm, mask = acc_fields(r)
    d = r["wer_orig"] - ref
    return (f"{rid} & {runtime} & {prec} & {inp} & {norm} & {mask} & {r['wer_orig']:.2f} & "
            f"{d:+.2f} & {r['wer_strict']:.2f} & {r['cer_strict']:.2f} \\\\")


for name, rid, runtime, _ in ACC_ROWS:
    lines.append(acc_line(name, rid, runtime, ref_cv))
    if rid in ("A", "B2", "E2", "H2"):
        lines.append(r"\addlinespace")
lines += [r"\midrule", r"\multicolumn{10}{l}{\emph{Kathbath Hindi valid (3{,}151 clips)}} \\"]
for name, rid, runtime, _ in KB_ROWS:
    lines.append(acc_line(name, rid, runtime, ref_kb))
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(os.path.join(OUT, "accuracy.tex"), "w").write("\n".join(lines) + "\n")
print("wrote accuracy.tex")

# ----------------------------------------------------------------------------- speed (repeats only)
LABEL = {"pt32": "PyTorch FP32", "pt16": "PyTorch FP16", "ort32": "ORT FP32", "trt32": "TensorRT FP32",
         "trt16": "TensorRT FP16", "trt16_legacy": "TensorRT FP16 (static)"}


# Repeats used for the tables (default: all). Repeat 3 ran on the second A100, which held lower SM clocks under
# load (median 1020 vs 1335 MHz), so the paper uses TABLE_REPEATS=1,2 (both on GPU 0).
TABLE_REPEATS = [r for r in os.environ.get("TABLE_REPEATS", "").split(",") if r]


def repeats(part, b):
    paths = sorted(glob.glob(os.path.join(RESULTS, f"bench_{part}_{b}_r*.json")))
    if TABLE_REPEATS:
        paths = [p for p in paths if p.rsplit("_r", 1)[1][:-5] in TABLE_REPEATS]
    return [json.load(open(p)) for p in paths]


def ms(vals, fmt="{:.1f}"):
    v = np.array(vals, dtype=float)
    return (fmt + r"$\pm$" + fmt).format(v.mean(), v.std()) if len(v) > 1 else fmt.format(v.mean())


grid_rows, n_rep = [], 0
for b in LABEL:
    reps = repeats("grid", b)
    if not reps:
        continue
    n_rep = max(n_rep, len(reps))
    cell = {}
    for rep in reps:
        for r in rep["rows"]:
            cell.setdefault((r["batch"], r["samples"]), []).append(r)
    def get(B, T, key, fmt="{:.1f}"):
        rs = cell.get((B, T))
        return ms([r[key] for r in rs], fmt) if rs else "--"
    if b == "trt16_legacy":
        row = [LABEL[b], "--", get(1, 170000, "lat_mean_ms", "{:.2f}") + "$^\\ddagger$", "--", "--",
               "{:.1f}".format(max(r["gpu_mem_gb"] for rr in cell.values() for r in rr))]
    else:
        row = [LABEL[b], get(1, 80000, "lat_mean_ms", "{:.2f}"), get(1, 160000, "lat_mean_ms", "{:.2f}"),
               get(8, 80000, "rtfx", "{:.0f}"), get(32, 160000, "rtfx", "{:.0f}"),
               "{:.1f}".format(max(r["gpu_mem_gb"] for rr in cell.values() for r in rr))]
    grid_rows.append(" & ".join(row) + r" \\")
if grid_rows:
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Model-only speed on one A100 (mean$\pm$std over {n_rep} repeats, each of 100 timed iterations). "
             r"Latency for one 5\,s / 10\,s clip; RTFx = seconds of audio processed per second at batch 8 (5\,s) and "
             r"batch 32 (10\,s). $^\ddagger$10.6\,s (static 1$\times$170k input).}",
             r"\label{tab:speed_grid}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Latency (ms), B=1} & \multicolumn{2}{c}{RTFx} & Mem. \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Runtime & 5\,s & 10\,s & B=8 & B=32 & (GB) \\", r"\midrule", *grid_rows,
             r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open(os.path.join(OUT, "speed_grid.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote speed_grid.tex")

e2e_rows = []
for b in list(LABEL)[:5]:
    reps = repeats("e2e", b)
    if not reps:
        continue
    g = lambda k, f: [rep[k][f] for rep in reps]
    e2e_rows.append(" & ".join([LABEL[b], ms(g("bs1_pass2", "batch_lat_p50_ms")), ms(g("bs1_pass2", "rtfx"), "{:.0f}"),
                                ms(g("bs16_pass2", "rtfx"), "{:.0f}"), ms(g("bs1_pass1", "wall_s"), "{:.0f}")]) + r" \\")
if e2e_rows:
    audio_h = reps[0]["audio_s"] / 3600
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{End-to-end transcription of the CV11 test set ({audio_h:.1f}\,h of audio): normalization, "
             r"host-device copies, inference and greedy decoding. Steady state (second pass) unless noted; batch-16 runs "
             r"use length-sorted batches. Cold pass: first pass over the data, including one-off per-shape setup.}",
             r"\label{tab:speed_e2e}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Runtime & p50 (ms) & RTFx B=1 & RTFx B=16 & Cold pass (s) \\", r"\midrule", *e2e_rows,
             r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "speed_e2e.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote speed_e2e.tex")
