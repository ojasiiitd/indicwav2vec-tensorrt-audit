"""Third model (Whisper small, fine-tuned for Hindi): FP32/FP16 and the input-level sweep.

Whisper pads every clip to 30 s, so clips are batched freely and no attention mask is involved.
"raw" is the model's standard input (its feature extractor does not normalize the waveform).
Usage: whisper_run.py <project_root> <dataset> <out_dir> [limit | shard/nshards]
"""
import json, os, sys, time
import numpy as np, torch
root, ds, out = sys.argv[1:4]
arg = sys.argv[4] if len(sys.argv) > 4 else ""
shard, nsh = map(int, arg.split("/")) if "/" in arg else (0, 1)
limit = int(arg) if arg and "/" not in arg else None
sys.path.insert(0, os.path.join(root, "src"))
from common import load_data, normalize
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

MID, SR, BATCH, MAX_SAMPLES, MAX_NEW = "vasista22/whisper-hindi-small", 16000, 40, 30 * 16000, 440
GPU_CAP_GB = 9.5  # hard limit per process: the GPU is shared
torch.cuda.set_per_process_memory_fraction(GPU_CAP_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory)
LEVELS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
rows = load_data(ds, limit)
audio = [np.asarray(r["audio"], dtype=np.float32) for r in rows]
too_long = sum(len(x) > MAX_SAMPLES for x in audio)
print(ds, "clips", len(rows), "longest s", max(map(len, audio)) / SR, "over 30 s", too_long, flush=True)
assert too_long == 0, "clips over 30 s would be cut"
fe = WhisperFeatureExtractor.from_pretrained(MID)
tok = WhisperTokenizer.from_pretrained(MID, language="hi", task="transcribe")
prompt = [tok.convert_tokens_to_ids(t) for t in ("<|startoftranscript|>", "<|hi|>", "<|transcribe|>", "<|notimestamps|>")]
print("prompt", prompt, "do_normalize", getattr(fe, "do_normalize", None), flush=True)
load = lambda dt: WhisperForConditionalGeneration.from_pretrained(MID, torch_dtype=dt).to("cuda").eval()
m32, m16 = load(torch.float32), load(torch.float16)
window = torch.hann_window(fe.n_fft, device="cuda")
mel = torch.from_numpy(np.asarray(fe.mel_filters)).float().to("cuda")

def features(xs):
    """Same log-mel computation as WhisperFeatureExtractor, on the GPU."""
    b = torch.zeros(len(xs), MAX_SAMPLES, device="cuda")
    for k, x in enumerate(xs): b[k, :len(x)] = torch.from_numpy(x).to("cuda")
    p = torch.stft(b, fe.n_fft, fe.hop_length, window=window, return_complex=True)[..., :-1].abs() ** 2
    s = torch.clamp(mel.T @ p, min=1e-10).log10()
    s = torch.maximum(s, s.amax(dim=(1, 2), keepdim=True) - 8.0)
    return (s + 4.0) / 4.0

def decode(m, feats):
    """Greedy decoding, no sampling, no temperature fallback. Returns texts and whether each hit the length limit."""
    enc = m.model.encoder(feats.to(m.dtype)).last_hidden_state
    n = len(feats); ids = torch.tensor([prompt] * n, device="cuda"); eos = tok.eos_token_id
    suppress = m.generation_config.begin_suppress_tokens
    done = torch.zeros(n, dtype=torch.bool, device="cuda"); past, cur, outs = None, ids, []
    for step in range(MAX_NEW):
        o = m.model.decoder(input_ids=cur, encoder_hidden_states=enc, past_key_values=past, use_cache=True)
        logits = m.proj_out(o.last_hidden_state[:, -1]).float(); past = o.past_key_values
        if step == 0: logits[:, suppress] = -torch.inf
        nxt = torch.where(done, eos, logits.argmax(-1)); outs.append(nxt); done = done | (nxt == eos)
        if done.all(): break
        cur = nxt[:, None]
    texts = tok.batch_decode(torch.stack(outs, 1).cpu().tolist(), skip_special_tokens=True)
    return [t.strip() for t in texts], (~done).cpu().tolist()

def level(x, l): return x * (l / float(np.sqrt(x.var() + 1e-7)))
variants = [("fp32_raw", m32, lambda x: x), ("fp32_norm", m32, normalize), ("fp16_raw", m16, lambda x: x), ("fp16_norm", m16, normalize)]
variants += [(str(l), m16, lambda x, l=l: level(x, l)) for l in LEVELS]

with torch.inference_mode():
    if limit:  # check the GPU features and the decoding loop against the library
        xs = audio[:8]; ref = torch.from_numpy(np.stack([fe(x, sampling_rate=SR, return_tensors="np").input_features[0] for x in xs]))
        print("max feature difference", (features(xs).cpu() - ref).abs().max().item())
        m32.generation_config.forced_decoder_ids = None
        g = m32.generate(ref.to("cuda"), decoder_input_ids=torch.tensor([prompt] * len(xs), device="cuda"), do_sample=False, num_beams=1, max_new_tokens=MAX_NEW, use_cache=True)
        g = [t.strip() for t in tok.batch_decode(g, skip_special_tokens=True)]; mine = decode(m32, features(xs))[0]
        print("same as generate():", sum(a == b for a, b in zip(g, mine)), "/", len(xs)); print(g[:2], mine[:2], [r["ref"] for r in rows[:2]])
    order = sorted(range(shard, len(rows), nsh), key=lambda i: len(audio[i])); t0 = time.time()
    hyps, cut = [{} for _ in rows], [[] for _ in rows]
    f_out = open(os.path.join(out, f"whisper_{ds}" + (f"_limit{limit}" if limit else f"_shard{shard}") + ".jsonl"), "w", encoding="utf-8")
    for a in range(0, len(order), BATCH):
        idx = order[a:a + BATCH]
        for name, m, f in variants:
            torch.cuda.empty_cache()
            texts, hit = decode(m, features([np.asarray(f(audio[i]), dtype=np.float32) for i in idx]))
            for i, t, h in zip(idx, texts, hit):
                hyps[i][name] = t
                if h: cut[i].append(name)
        for i in idx:
            f_out.write(json.dumps({"i": i, "ref": rows[i]["ref"], "std": float(np.sqrt(audio[i].var() + 1e-7)), "hyps": hyps[i], "cut": cut[i]}, ensure_ascii=False) + "\n")
        f_out.flush(); print(ds, a + len(idx), len(order), round(time.time() - t0, 1), "peak GB", round(torch.cuda.max_memory_reserved() / 2**30, 1), flush=True)
f_out.close(); print("DONE", ds, round(time.time() - t0, 1), flush=True)
