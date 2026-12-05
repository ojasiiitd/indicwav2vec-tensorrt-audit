"""Export Wav2Vec2ForCTC to ONNX (FP32).

--dynamic 1  -> [B,T] inputs
--mask 1     -> adds an int32 `attention_mask` input. The sample->frame mask conversion is reimplemented
               with float length arithmetic (MaskedW2V) because HF's int64 scatter/cumsum/flip version
               makes TensorRT 10.7's Myelin compiler fail ("CHECK(new_vv.cast(myelinTypeUint64))").
               The wrapper is checked against the stock HF forward before export.
"""
import argparse
import os
import time

import onnx
import torch
from transformers import Wav2Vec2ForCTC

from common import MODEL_ID, PAD_LEN

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--dynamic", type=int, default=1)
ap.add_argument("--mask", type=int, default=1)
ap.add_argument("--opset", type=int, default=17)
args = ap.parse_args()


class NoMaskW2V(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, audio):
        return self.m(audio).logits


class MaskedW2V(torch.nn.Module):
    """Same computation as Wav2Vec2ForCTC.forward(audio, attention_mask) in eval mode."""

    def __init__(self, m):
        super().__init__()
        self.w2v, self.head = m.wav2vec2, m.lm_head
        self.convs = list(zip(m.config.conv_kernel, m.config.conv_stride))

    def forward(self, audio, attention_mask):
        feats = self.w2v.feature_extractor(audio).transpose(1, 2)
        hidden, _ = self.w2v.feature_projection(feats)
        lengths = attention_mask.to(torch.float32).sum(-1)
        for k, s in self.convs:  # Wav2Vec2Model._get_feat_extract_output_lengths, in float
            lengths = torch.floor((lengths - k) / s) + 1
        frames = torch.arange(hidden.shape[1], device=hidden.device, dtype=torch.float32)
        frame_mask = frames[None, :] < lengths[:, None]
        out = self.w2v.encoder(hidden, attention_mask=frame_mask).last_hidden_state
        return self.head(out)


model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).eval()
print("feat_extract_norm:", model.config.feat_extract_norm, "| attn:", model.config._attn_implementation)
T = 80000 if args.dynamic else PAD_LEN
audio = torch.randn(2 if args.dynamic else 1, T)
mask = torch.ones_like(audio, dtype=torch.int32)
if args.dynamic:
    mask[1, T // 2:] = 0  # trace with a genuinely padded row
    audio[1, T // 2:] = 0

if args.mask:
    w, inputs, names = MaskedW2V(model).eval(), (audio, mask), ["audio", "attention_mask"]
    with torch.no_grad():  # equivalence check vs the stock HF forward on the valid frames
        ref = model(audio, attention_mask=mask.long()).logits
        got = w(audio, mask)
        n_valid = int(model._get_feat_extract_output_lengths(torch.tensor(T // 2)))
        d0 = (ref[0] - got[0]).abs().max().item()
        d1 = (ref[1, :n_valid] - got[1, :n_valid]).abs().max().item()
    print(f"max |HF - wrapper| logits: full row {d0:.2e}, padded row (valid frames) {d1:.2e}")
    assert d0 < 1e-3 and d1 < 1e-3, "wrapper does not match HF forward"
else:
    w, inputs, names = NoMaskW2V(model).eval(), (audio,), ["audio"]

dyn = None
if args.dynamic:
    dyn = {n: {0: "batch", 1: "samples"} for n in names}
    dyn["logits"] = {0: "batch", 1: "frames"}

t0 = time.time()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.onnx.export(w, inputs, args.out, input_names=names, output_names=["logits"],
                  dynamic_axes=dyn, opset_version=args.opset, do_constant_folding=True)
onnx.checker.check_model(args.out)
print(f"exported {args.out} ({os.path.getsize(args.out)/1e9:.2f} GB) in {time.time()-t0:.0f}s")
