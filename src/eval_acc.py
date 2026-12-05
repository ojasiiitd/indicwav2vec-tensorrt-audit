"""Accuracy evaluation, one factor at a time.

Every non-pipeline run uses batch size 1 and greedy CTC decoding, so the only things that change
between runs are the factors on the command line (backend, precision, padding, normalization, mask).
"""
import argparse
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import Wav2Vec2CTCTokenizer

from common import MODEL_ID, load_data, prep, save_result, score

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--dataset", default="cv11")
ap.add_argument("--backend", required=True, choices=["pipeline", "pt", "ort", "trt"])
ap.add_argument("--model", help="ONNX / engine path for ort / trt")
ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
ap.add_argument("--pad", type=int, default=0, help="zero-pad every clip to this many samples (0 = no padding)")
ap.add_argument("--norm", default="real", choices=["none", "real", "full"])
ap.add_argument("--mask", type=int, default=0, help="pass attention_mask to the model")
ap.add_argument("--bucket", type=int, default=0,
                help="zero-pad each clip up to the next multiple of this many samples (use with --mask 1); "
                     "limits the number of distinct shapes a dynamic TensorRT engine sees")
ap.add_argument("--bs", type=int, default=64, help="batch size (pipeline backend only)")
ap.add_argument("--limit", type=int)
args = ap.parse_args()

rows = load_data(args.dataset, args.limit)
tok = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_ID)
cfg = {k: v for k, v in vars(args).items() if k != "name"}
t0 = time.time()

if args.backend == "pipeline":
    # Faithful reproduction of the original base-model evaluation (HF pipeline, optional pre-padding).
    from transformers import pipeline

    pipe = pipeline("automatic-speech-recognition", model=MODEL_ID, device=0,
                    torch_dtype=torch.float16 if args.precision == "fp16" else torch.float32)
    cfg["pipeline_decoder"] = type(getattr(pipe, "decoder", None)).__name__
    cfg["pipeline_type"] = getattr(pipe, "type", None)
    print("pipeline decoder:", cfg["pipeline_decoder"], "type:", cfg["pipeline_type"])
    inputs = []
    for r in rows:
        a = r["audio"]
        if args.pad and len(a) < args.pad:
            a = np.pad(a, (0, args.pad - len(a)))
        inputs.append({"raw": a, "sampling_rate": 16000})
    hyps = [o["text"] for o in tqdm(pipe(inputs, batch_size=args.bs), total=len(inputs))]
else:
    if args.backend == "pt":
        from runners import PTRunner
        run = PTRunner(args.precision, use_mask=bool(args.mask))
    elif args.backend == "ort":
        from runners import ORTRunner
        run = ORTRunner(args.model, use_mask=bool(args.mask))
    else:
        from runners import TRTRunner
        run = TRTRunner(args.model, use_mask=bool(args.mask))
    hyps = []
    for r in tqdm(rows):
        pad = args.pad
        if args.bucket:
            pad = -(-len(r["audio"]) // args.bucket) * args.bucket
        x, m = prep(r["audio"], pad=pad, norm=args.norm)
        logits = run(x[None], m[None])
        hyps.append(tok.decode(logits[0].argmax(-1)))

res = {"config": cfg, "n": len(rows), **score(rows, hyps, tok), "eval_seconds": round(time.time() - t0, 1)}
save_result(args.name, res, rows, hyps)
