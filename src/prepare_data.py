"""Download a test set (only the needed parquet files), resample to 16 kHz, cache as a pickle."""
import argparse
import pickle

import numpy as np
from datasets import Audio, load_dataset

from common import DATASETS, SR, TEXT_COLUMNS, data_path

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=list(DATASETS))
args = ap.parse_args()

repo, files, split = DATASETS[args.dataset]
ds = load_dataset(repo, data_files={split: files}, split=split, verification_mode="no_checks")
print(ds)
text_col = next(c for c in TEXT_COLUMNS if c in ds.column_names)
audio_col = next(c for c in ds.column_names if isinstance(ds.features[c], Audio))
ds = ds.cast_column(audio_col, Audio(sampling_rate=SR))  # same resampling path as the original notebook

rows = []
for i, ex in enumerate(ds):
    rid = ex["path"] if isinstance(ex.get("path"), str) else ex[audio_col].get("path") or str(i)
    rows.append({
        "id": rid,
        "audio": np.asarray(ex[audio_col]["array"], dtype=np.float32),
        "ref": ex[text_col],
    })

lens = np.array([len(r["audio"]) for r in rows])
print(f"{args.dataset}: n={len(rows)} text_col={text_col} len(s) min/median/max = "
      f"{lens.min()/SR:.2f}/{np.median(lens)/SR:.2f}/{lens.max()/SR:.2f}  max_samples={lens.max()}")
with open(data_path(args.dataset), "wb") as f:
    pickle.dump(rows, f)
