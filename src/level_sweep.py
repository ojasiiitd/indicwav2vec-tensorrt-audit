"""Causal test of input level: rescale every clip to a fixed standard deviation, skip normalization, transcribe.

All levels of one clip have equal length, so they form one unpadded batch. FP16 PyTorch (run F shows FP16 = FP32).
Checks: 'raw' must reproduce run C and level 1 must reproduce run B/F.
Usage: level_sweep.py <project_root> <dataset> <out_dir>
"""
import json, os, sys, time
import numpy as np, torch
root, ds, out = sys.argv[1:4]
sys.path.insert(0, os.path.join(root, "src"))
from common import MODEL_ID, load_data
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

LEVELS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
NAMES = ["raw"] + [str(l) for l in LEVELS]
rows = load_data(ds)
tok = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_ID)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to("cuda", torch.float16).eval()
t0 = time.time()
with open(os.path.join(out, f"levels_{ds}.jsonl"), "w") as f, torch.inference_mode():
    for i, r in enumerate(rows):
        x = np.asarray(r["audio"], dtype=np.float32)
        s = float(np.sqrt(x.var() + 1e-7))
        batch = np.stack([x] + [x * (l / s) for l in LEVELS])
        ids = model(torch.from_numpy(batch).to("cuda", torch.float16)).logits.argmax(-1).cpu().numpy()
        f.write(json.dumps({"i": i, "ref": r["ref"], "std": s, "hyps": dict(zip(NAMES, [tok.decode(z) for z in ids]))}, ensure_ascii=False) + "\n")
        if i % 500 == 0: print(ds, i, len(rows), round(time.time() - t0, 1), flush=True)
print("DONE", ds, round(time.time() - t0, 1), flush=True)
