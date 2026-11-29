# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
from team_audio import clip_list

data = np.load("mission4_labelled_dataset.npz")

metadata = dict(clip_list(8))

clip_ids = data["clip_ids"]
labels = data["labels"]

expected_labels = np.array([
    metadata[int(clip_id)]
    for clip_id in clip_ids
])

mismatches = np.sum(labels != expected_labels)

print("===== FINAL LABEL VERIFICATION =====")
print("Total frames:", len(labels))
print("Correct labels:", len(labels) - mismatches)
print("Incorrect labels:", mismatches)

if mismatches == 0:
    print("PASS: All labels match original metadata!")
else:
    print("FAIL: Incorrect labels detected!")
    