"""Whisper differences from its standard (unnormalized) input. Usage: whisper_std.py <analysis_dir> <dataset>"""
import contextlib, io, os, sys
sys.argv = ["whisper_score.py", *sys.argv[1:3]]
scorer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper_score.py")  # reuses its tables and bootstrap
with contextlib.redirect_stdout(io.StringIO()): exec(open(scorer, encoding="utf-8").read())
print("==", ds)
print("add normalization:", line("fp32_norm", "fp32_raw")); print("FP16:", line("fp16_raw", "fp32_raw"))
for k in range(4): print(f"Q{k+1} add norm: {line('fp32_norm', 'fp32_raw', q == k)}")
for l in names[4:]: print(f"level {l}: {line(l, 'fp16_raw')}  Q1 {line(l, 'fp16_raw', q == 0)}")
