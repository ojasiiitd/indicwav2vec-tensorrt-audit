"""Shared helpers: paths, data loading, preprocessing, text cleaning, CTC decoding, metrics."""
import json
import os
import pickle
import platform
import re
import unicodedata

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
for _d in (DATA, RESULTS, MODELS):
    os.makedirs(_d, exist_ok=True)

MODEL_ID = "ai4bharat/indicwav2vec-hindi"
SR = 16000
PAD_LEN = 170000  # static length used in the original (Feb 2025) submission

# name -> (hf repo, data_files glob, split name)
DATASETS = {
    "cv11": ("regisss/common_voice_11_0_hi", "data/test-*.parquet", "test"),
    "kathbath": ("ai4bharat/Kathbath", "hindi/valid-*.parquet", "valid"),
}
TEXT_COLUMNS = ("sentence", "text", "transcript", "transcription")


# ----------------------------------------------------------------------------- data
def data_path(name):
    return os.path.join(DATA, f"{name}_16k.pkl")


def load_data(name, limit=None):
    """List of dicts {id, audio (float32 @16k), ref}. Created by prepare_data.py."""
    with open(data_path(name), "rb") as f:
        rows = pickle.load(f)
    return rows[:limit] if limit else rows


# ----------------------------------------------------------------------------- preprocessing
def normalize(x):
    """Zero-mean / unit-variance, identical to Wav2Vec2FeatureExtractor (do_normalize=True)."""
    return (x - x.mean()) / np.sqrt(x.var() + 1e-7)


def prep(audio, pad=0, norm="real"):
    """Build model input.

    norm: "none" -> raw waveform (what the original ONNX/TensorRT path received)
          "real" -> normalize the real samples, then zero-pad (HF feature extractor behaviour)
          "full" -> zero-pad first, then normalize everything (HF pipeline on pre-padded audio,
                    i.e. the original base-model evaluation)
    Returns (x float32 [T], attention_mask int64 [T]).
    """
    x = np.asarray(audio, dtype=np.float32)
    n = len(x)
    if norm == "real":
        x = normalize(x)
    if pad and n < pad:
        x = np.pad(x, (0, pad - n))
    if norm == "full":
        x = normalize(x)
    mask = np.zeros(len(x), dtype=np.int64)
    mask[:n] = 1
    return x.astype(np.float32), mask


# ----------------------------------------------------------------------------- text
_ORIG_RE = re.compile(r"[^ऀ-ॿ\s]")


def clean_orig(t):
    """Exactly the cleaning used in the original submission (keeps danda, digits, etc.)."""
    return _ORIG_RE.sub("", t)


def make_clean_strict(vocab_chars):
    """NFD-normalize and keep only characters the CTC vocabulary can emit (plus spaces)."""
    allowed = set(vocab_chars) | {" "}

    def clean(t):
        t = unicodedata.normalize("NFD", t)
        t = "".join(c if c in allowed else " " for c in t)
        return " ".join(t.split())

    return clean


def vocab_chars(tokenizer):
    return [k for k in tokenizer.get_vocab() if len(k) == 1 and k != "|"]


# ----------------------------------------------------------------------------- metrics
def wer_cer(refs, hyps):
    import jiwer

    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    r, h = [p[0] for p in pairs], [p[1] if p[1].strip() else "<empty>" for p in pairs]
    return 100 * jiwer.wer(r, h), 100 * jiwer.cer(r, h)


def score(rows, hyps, tokenizer):
    strict = make_clean_strict(vocab_chars(tokenizer))
    refs = [r["ref"] for r in rows]
    w_orig, _ = wer_cer([clean_orig(t) for t in refs], hyps)
    w_strict, c_strict = wer_cer([strict(t) for t in refs], [strict(h) for h in hyps])
    return {"wer_orig": round(w_orig, 2), "wer_strict": round(w_strict, 2), "cer_strict": round(c_strict, 2)}


# ----------------------------------------------------------------------------- bookkeeping
def env_info():
    info = {"python": platform.python_version(), "host": platform.node()}
    for mod in ("torch", "transformers", "tensorrt", "onnxruntime", "onnx"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import torch

        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    except Exception:
        pass
    return info


def save_result(name, result, rows=None, hyps=None):
    result = {"name": name, **result, "env": env_info()}
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if hyps is not None:
        with open(os.path.join(RESULTS, f"{name}.preds.jsonl"), "w") as f:
            for r, h in zip(rows, hyps):
                rid = r["id"]["path"] if isinstance(r["id"], dict) else str(r["id"])
                f.write(json.dumps({"id": rid, "ref": r["ref"], "hyp": h}, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "env"}, ensure_ascii=False))
