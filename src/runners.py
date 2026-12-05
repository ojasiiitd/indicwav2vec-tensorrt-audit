"""Uniform inference wrappers: each runner maps (audio [B,T] float32, mask [B,T] int64 | None) -> logits np [B,F,V]."""
import numpy as np
import torch

from common import MODEL_ID


class PTRunner:
    def __init__(self, precision="fp32", use_mask=False):
        from transformers import Wav2Vec2ForCTC

        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to("cuda", self.dtype).eval()
        self.use_mask = use_mask

    @torch.inference_mode()
    def __call__(self, audio, mask=None):
        x = torch.from_numpy(audio).to("cuda", self.dtype)
        am = torch.from_numpy(mask).cuda() if (self.use_mask and mask is not None) else None
        return self.model(x, attention_mask=am).logits.float().cpu().numpy()


class ORTRunner:
    def __init__(self, path, use_mask=False, conv_algo_search="EXHAUSTIVE"):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        cuda_opts = {"device_id": 0, "cudnn_conv_algo_search": conv_algo_search}
        self.sess = ort.InferenceSession(
            path, so, providers=[("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"])
        assert self.sess.get_providers()[0] == "CUDAExecutionProvider", self.sess.get_providers()
        ins = self.sess.get_inputs()
        self.inputs = [i.name for i in ins]
        self.use_mask = use_mask and len(self.inputs) > 1
        self.fp16 = ins[0].type == "tensor(float16)"
        self.mask_dtype = np.int32 if len(ins) > 1 and ins[1].type == "tensor(int32)" else np.int64

    def __call__(self, audio, mask=None):
        feeds = {self.inputs[0]: audio.astype(np.float16 if self.fp16 else np.float32)}
        if self.use_mask:
            feeds[self.inputs[1]] = mask.astype(self.mask_dtype)
        return self.sess.run(None, feeds)[0].astype(np.float32)


_TRT2TORCH = None


class TRTRunner:
    """TensorRT 10 runner.

    With dynamic shapes, every set_input_shape() that changes the shape costs ~3.3 s on this model
    (TRT 10.7, A100): Myelin reconfigures, and it does not cache per shape. So we keep one execution
    context per input shape. All contexts share one user-managed device-memory block (safe because
    they never run concurrently), otherwise each would reserve memory for the max profile (~8.4 GB).
    Callers should bucket input lengths (eval_acc.py --bucket) to keep the number of shapes small.
    """

    def __init__(self, path, use_mask=False):
        import tensorrt as trt

        global _TRT2TORCH
        _TRT2TORCH = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64,
                      trt.int32: torch.int32, trt.bool: torch.bool}
        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.use_mask = use_mask and len(self.inputs) > 1
        self.stream = torch.cuda.Stream()
        size = self.engine.device_memory_size_v2
        self.mem = torch.empty(size, dtype=torch.uint8, device="cuda")
        self.ctxs = {}  # input shape -> execution context with that shape already set

    def _dt(self, name):
        return _TRT2TORCH[self.engine.get_tensor_dtype(name)]

    def _ctx(self, shape):
        ctx = self.ctxs.get(shape)
        if ctx is None:
            ctx = self.engine.create_execution_context(self.trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            ctx.set_device_memory(self.mem.data_ptr(), self.mem.numel())
            for name in self.inputs[: 2 if self.use_mask else 1]:
                ctx.set_input_shape(name, shape)
            self.ctxs[shape] = ctx
        return ctx

    def __call__(self, audio, mask=None):
        feeds = [audio] + ([mask] if self.use_mask else [])
        self.ctx = self._ctx(tuple(audio.shape))
        keep = []
        for name, arr in zip(self.inputs, feeds):
            t = torch.from_numpy(arr).cuda().to(self._dt(name)).contiguous()
            self.ctx.set_tensor_address(name, t.data_ptr())
            keep.append(t)
        outs = []
        for name in self.outputs:
            t = torch.empty(tuple(self.ctx.get_tensor_shape(name)), dtype=self._dt(name), device="cuda")
            self.ctx.set_tensor_address(name, t.data_ptr())
            outs.append(t)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return outs[0].float().cpu().numpy()
