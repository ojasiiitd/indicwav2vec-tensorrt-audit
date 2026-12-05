"""Build a TensorRT engine from ONNX with the Python builder API (equivalent to trtexec flags).

Shapes are given per input as BxT, e.g. --min 1x16000 --opt 8x100000 --max 32x170000.
Static ONNX models (like the original 1x170000 export) need no shape flags.
"""
import argparse
import json
import os
import time

import tensorrt as trt

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16"])
ap.add_argument("--opt-level", type=int, default=5)
ap.add_argument("--workspace-gb", type=int, default=16)
ap.add_argument("--min")
ap.add_argument("--opt")
ap.add_argument("--max")
args = ap.parse_args()

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
net = builder.create_network(0)
parser = trt.OnnxParser(net, logger)
if not parser.parse_from_file(args.onnx):
    for i in range(parser.num_errors):
        print(parser.get_error(i))
    raise SystemExit("ONNX parse failed")

cfg = builder.create_builder_config()
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb << 30)
cfg.builder_optimization_level = args.opt_level
if args.precision == "fp16":
    cfg.set_flag(trt.BuilderFlag.FP16)
cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

if args.min:
    shp = lambda s: tuple(int(v) for v in s.split("x"))
    prof = builder.create_optimization_profile()
    for i in range(net.num_inputs):
        prof.set_shape(net.get_input(i).name, shp(args.min), shp(args.opt), shp(args.max))
    cfg.add_optimization_profile(prof)

t0 = time.time()
plan = builder.build_serialized_network(net, cfg)
if plan is None:
    raise SystemExit("engine build failed")
build_s = time.time() - t0
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "wb") as f:
    f.write(plan)

# Record the layer graph TensorRT chose (fusions, precisions) for the paper.
engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
meta = {"onnx": args.onnx, "precision": args.precision, "opt_level": args.opt_level,
        "shapes": [args.min, args.opt, args.max], "build_seconds": round(build_s, 1),
        "engine_gb": round(os.path.getsize(args.out) / 1e9, 3), "trt": trt.__version__}
with open(args.out + ".json", "w") as f:
    json.dump({"meta": meta, "layers": json.loads(info)}, f)
print(json.dumps(meta))
