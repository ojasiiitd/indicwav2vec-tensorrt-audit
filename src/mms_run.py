"""Second model (Meta MMS-1B, Hindi adapter): normalization on/off, FP32/FP16, and the input-level sweep.

All variants of one clip have equal length, so they form one unpadded batch (no attention mask needed).
Usage: mms_run.py <project_root> <dataset> <out_dir> [limit | shard/nshards]
"""
import json, os, sys, time
import numpy as np, torch
root, ds, out = sys.argv[1:4]
arg = sys.argv[4] if len(sys.argv) > 4 else ""
shard, nsh = map(int, arg.split("/")) if "/" in arg else (0, 1)
limit = int(arg) if arg and "/" not in arg else None
sys.path.insert(0, os.path.join(root, "src"))
from common import load_data, normalize
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

MID = "facebook/mms-1b-all"
LEVELS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
rows = load_data(ds, limit)
tok = Wav2Vec2CTCTokenizer.from_pretrained(MID, target_lang="hin")
def load(dt):
    m = Wav2Vec2ForCTC.from_pretrained(MID, target_lang="hin", ignore_mismatched_sizes=True, torch_dtype=dt)
    assert m.lm_head.out_features == len(tok.get_vocab()) or m.lm_head.out_features == tok.vocab_size, (m.lm_head, tok.vocab_size)
    return m.to("cuda").eval()
m32, m16 = load(torch.float32), load(torch.float16)
print("feat_extract_norm", m32.config.feat_extract_norm, "vocab", tok.vocab_size, m32.lm_head, flush=True)
def run(m, b):
    ids = m(torch.from_numpy(b).to("cuda", m.dtype)).logits.argmax(-1).cpu().numpy()
    return [tok.decode(z) for z in ids]
t0 = time.time(); name = f"mms_{ds}" + (f"_limit{limit}" if limit else f"_shard{shard}")
with open(os.path.join(out, name + ".jsonl"), "w") as f, torch.inference_mode():
    for i, r in enumerate(rows):
        if i % nsh != shard: continue
        x = np.asarray(r["audio"], dtype=np.float32); xn = normalize(x); s = float(np.sqrt(x.var() + 1e-7))
        a = run(m32, np.stack([xn, x]))
        b = run(m16, np.stack([xn, x] + [x * (l / s) for l in LEVELS]).astype(np.float32))
        h = dict(zip(["fp32_norm", "fp32_raw", "fp16_norm", "fp16_raw"] + [str(l) for l in LEVELS], a + b))
        f.write(json.dumps({"i": i, "ref": r["ref"], "std": s, "hyps": h}, ensure_ascii=False) + "\n")
        if i // nsh % 100 == 0: print(ds, i, len(rows), round(time.time() - t0, 1), flush=True)
print("DONE", ds, round(time.time() - t0, 1), flush=True)
