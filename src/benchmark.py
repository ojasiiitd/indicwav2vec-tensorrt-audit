"""Speed benchmarks (GPU 0 must be otherwise idle).

Three parts, all written to results/bench_<part>_<backend>.json:
  grid   - fixed-shape model-only latency/throughput: batch x length grid, GPU-resident inputs,
           torch.cuda.synchronize() around every iteration. Same timing method for every backend.
  e2e    - end-to-end transcription of the real CV11 test set (normalize -> H2D -> model -> D2H -> greedy decode),
           batch 1 and length-sorted batch 16. Pass 1 includes one-off per-shape costs, pass 2 is steady state.
  switch - cost of an input-shape change: TensorRT single context vs one context per shape, ORT EXHAUSTIVE vs
           HEURISTIC cuDNN algo search, PyTorch.
"""
import argparse
import json
import os
import statistics
import time

import numpy as np
import torch

from common import MODELS, RESULTS, SR, env_info, load_data, prep

ap = argparse.ArgumentParser()
ap.add_argument("--part", required=True, choices=["grid", "e2e", "switch"])
ap.add_argument("--backends", default="pt32,pt16,ort32,trt32,trt16,trt16_legacy")
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--limit", type=int, help="e2e: number of clips")
ap.add_argument("--tag", default="", help="suffix for result files, e.g. r1 / r2 / r3 for repeats")
args = ap.parse_args()

ONNX_DYN = f"{MODELS}/w2v_dyn_mask.onnx"
ENGINES = {"trt32": f"{MODELS}/dyn_fp32.engine", "trt16": f"{MODELS}/dyn_fp16.engine",
           "trt16_legacy": f"{MODELS}/legacy_static_fp16.engine"}
BUCKET = 16000


def gpu_used_gb():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9


def stats(times_s, batch, samples):
    ms = np.array(times_s) * 1000
    mean = float(ms.mean())
    return {"batch": batch, "samples": samples, "audio_s": samples / SR,
            "lat_mean_ms": round(mean, 3), "lat_std_ms": round(float(ms.std()), 3),
            "lat_p50_ms": round(float(np.percentile(ms, 50)), 3),
            "lat_p95_ms": round(float(np.percentile(ms, 95)), 3),
            "lat_p99_ms": round(float(np.percentile(ms, 99)), 3),
            "clips_per_s": round(batch / (mean / 1000), 2),
            "rtfx": round(batch * samples / SR / (mean / 1000), 1)}  # audio seconds processed per second


# ----------------------------------------------------------------------------- GPU-resident forward fns
def make_forward(name):
    """Return (fwd(x_gpu float32 [B,T], m_gpu int [B,T]) -> logits on GPU, supports(B,T), close)."""
    if name.startswith("pt"):
        from transformers import Wav2Vec2ForCTC
        from common import MODEL_ID

        dt = torch.float16 if name == "pt16" else torch.float32
        model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to("cuda", dt).eval()

        @torch.inference_mode()
        def fwd(x, m):
            return model(x.to(dt), attention_mask=m.long()).logits

        return fwd, (lambda B, T: True)

    if name == "ort32":
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(ONNX_DYN, so, providers=[
            ("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"})])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"

        def fwd(x, m):
            io = sess.io_binding()
            m32 = m.to(torch.int32).contiguous()
            x = x.contiguous()
            io.bind_input("audio", "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
            io.bind_input("attention_mask", "cuda", 0, np.int32, tuple(m32.shape), m32.data_ptr())
            io.bind_output("logits", "cuda", 0)
            sess.run_with_iobinding(io)
            return io.get_outputs()[0]  # OrtValue on GPU

        return fwd, (lambda B, T: True)

    # TensorRT: one context per shape, shared device memory (see runners.TRTRunner)
    from runners import TRTRunner

    r = TRTRunner(ENGINES[name], use_mask=(name != "trt16_legacy"))
    static = name == "trt16_legacy"

    def fwd(x, m):
        ctx = r._ctx(tuple(x.shape))
        feeds = [x.to(r._dt(r.inputs[0])).contiguous()]
        if r.use_mask:
            feeds.append(m.to(r._dt(r.inputs[1])).contiguous())
        for n, t in zip(r.inputs, feeds):
            ctx.set_tensor_address(n, t.data_ptr())
        out = torch.empty(tuple(ctx.get_tensor_shape(r.outputs[0])), dtype=r._dt(r.outputs[0]), device="cuda")
        ctx.set_tensor_address(r.outputs[0], out.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        fwd._keep = feeds
        return out

    supports = (lambda B, T: B == 1 and T == 170000) if static else (lambda B, T: B <= 32 and T <= 320000)
    return fwd, supports


def time_fwd(fwd, x, m, warmup, iters):
    for _ in range(warmup):
        fwd(x, m)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fwd(x, m)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return ts


def save(part, backend, payload):
    payload = {"part": part, "backend": backend, "tag": args.tag, **payload, "env": env_info()}
    suffix = f"_{args.tag}" if args.tag else ""
    with open(os.path.join(RESULTS, f"bench_{part}_{backend}{suffix}.json"), "w") as f:
        json.dump(payload, f, indent=2)


# ----------------------------------------------------------------------------- parts
def run_grid(name):
    base = gpu_used_gb()
    fwd, supports = make_forward(name)
    rows = []
    grid = [(1, 170000)] if name == "trt16_legacy" else \
        [(b, t) for t in (80000, 160000) for b in (1, 8, 32)]
    for B, T in grid:
        if not supports(B, T):
            continue
        x = torch.randn(B, T, device="cuda")
        m = torch.ones(B, T, dtype=torch.int32, device="cuda")
        s = stats(time_fwd(fwd, x, m, args.warmup, args.iters), B, T)
        s["gpu_mem_gb"] = round(gpu_used_gb() - base, 2)
        rows.append(s)
        print(name, json.dumps(s))
    save("grid", name, {"rows": rows})


def run_e2e(name):
    from transformers import Wav2Vec2CTCTokenizer
    from common import MODEL_ID

    if name == "trt16_legacy":
        return
    tok = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_ID)
    rows = load_data("cv11", args.limit)
    total_audio = sum(len(r["audio"]) for r in rows) / SR
    fwd, _ = make_forward(name)
    bucket = BUCKET if name.startswith("trt") else 0  # TensorRT needs few distinct shapes; others run exact lengths
    out = {"n": len(rows), "audio_s": round(total_audio, 1), "bucket": bucket}

    def to_np(o):
        return o.numpy() if hasattr(o, "numpy") and not torch.is_tensor(o) else o.float().cpu().numpy()

    for bs in (1, 16):
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["audio"])) if bs > 1 else list(range(len(rows)))
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
        for p in (1, 2):
            lat = []
            torch.cuda.synchronize()
            t_all = time.perf_counter()
            for idx in batches:
                t0 = time.perf_counter()
                L = max(len(rows[i]["audio"]) for i in idx)
                if bucket:
                    L = -(-L // bucket) * bucket
                xs, ms = zip(*(prep(rows[i]["audio"], pad=L, norm="real") for i in idx))
                x = torch.from_numpy(np.stack(xs)).cuda()
                m = torch.from_numpy(np.stack(ms)).cuda()
                logits = to_np(fwd(x, m))
                [tok.decode(l.argmax(-1)) for l in logits]
                lat.append(time.perf_counter() - t0)
            wall = time.perf_counter() - t_all
            key = f"bs{bs}_pass{p}"
            ms_ = np.array(lat) * 1000
            out[key] = {"wall_s": round(wall, 2), "rtfx": round(total_audio / wall, 1),
                        "clips_per_s": round(len(rows) / wall, 1),
                        "batch_lat_p50_ms": round(float(np.percentile(ms_, 50)), 2),
                        "batch_lat_p95_ms": round(float(np.percentile(ms_, 95)), 2),
                        "batch_lat_max_ms": round(float(ms_.max()), 1)}
            print(name, key, json.dumps(out[key]))
    save("e2e", name, out)


def run_switch(name):
    """Mean cost of the first call after an input-shape change (and of a steady call)."""
    shapes = [80000 + 1000 * i for i in range(6)]
    res = {}
    if name.startswith("trt") and name != "trt16_legacy":
        import tensorrt as trt
        from runners import TRTRunner

        r = TRTRunner(ENGINES[name], use_mask=True)
        ctx = r.engine.create_execution_context()  # plain single context, default allocation

        def single(T):
            x = torch.randn(1, T, device="cuda")
            m = torch.ones(1, T, dtype=torch.int32, device="cuda")
            ctx.set_input_shape("audio", (1, T))
            ctx.set_input_shape("attention_mask", (1, T))
            ctx.set_tensor_address("audio", x.data_ptr())
            ctx.set_tensor_address("attention_mask", m.data_ptr())
            o = torch.empty(tuple(ctx.get_tensor_shape("logits")), dtype=torch.float32, device="cuda")
            ctx.set_tensor_address("logits", o.data_ptr())
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            return time.perf_counter() - t0

        single(shapes[0])
        res["single_context_new_shape_ms"] = [round(single(T) * 1000, 1) for T in shapes[1:]]
        res["single_context_same_shape_ms"] = [round(single(shapes[-1]) * 1000, 2) for _ in range(5)]
        fwd, _ = make_forward(name)
        for T in shapes:  # first visit of each shape per context
            fwd(torch.randn(1, T, device="cuda"), torch.ones(1, T, dtype=torch.int32, device="cuda"))
        torch.cuda.synchronize()
        alt = []
        for T in shapes * 2:  # revisit shapes in alternation
            x = torch.randn(1, T, device="cuda")
            m = torch.ones(1, T, dtype=torch.int32, device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fwd(x, m)
            torch.cuda.synchronize()
            alt.append(round((time.perf_counter() - t0) * 1000, 2))
        res["per_shape_contexts_alternating_ms"] = alt
    elif name == "ort32":
        import onnxruntime as ort

        for algo in ("EXHAUSTIVE", "HEURISTIC"):
            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = ort.InferenceSession(ONNX_DYN, so, providers=[
                ("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": algo})])
            ts = []
            for T in shapes + [shapes[-1]] * 3:
                feeds = {"audio": np.random.randn(1, T).astype(np.float32),
                         "attention_mask": np.ones((1, T), np.int32)}
                t0 = time.perf_counter()
                sess.run(None, feeds)
                ts.append(round((time.perf_counter() - t0) * 1000, 1))
            res[f"{algo}_new_shapes_then_same_ms"] = ts
            del sess
    elif name.startswith("pt"):
        fwd, _ = make_forward(name)
        fwd(torch.randn(1, 50000, device="cuda"), torch.ones(1, 50000, dtype=torch.int32, device="cuda"))
        ts = []
        for T in shapes + [shapes[-1]] * 3:
            x = torch.randn(1, T, device="cuda")
            m = torch.ones(1, T, dtype=torch.int32, device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fwd(x, m)
            torch.cuda.synchronize()
            ts.append(round((time.perf_counter() - t0) * 1000, 1))
        res["new_shapes_then_same_ms"] = ts
    else:
        return
    print(name, json.dumps(res))
    save("switch", name, res)


for b in args.backends.split(","):
    {"grid": run_grid, "e2e": run_e2e, "switch": run_switch}[args.part](b)
    torch.cuda.empty_cache()
