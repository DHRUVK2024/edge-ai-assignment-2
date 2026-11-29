# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np

baseline = np.load("mission4_baseline_indices.npy")
received = np.load("mission4_loss_indices.npy")

missing = np.setdiff1d(baseline, received)

expected = np.array([
    2880, 3200, 3520, 63680, 64000
])

print("===== FRAME ALIGNMENT VERIFICATION =====")
print("Baseline frames:", len(baseline))
print("Received frames:", len(received))
print("Missing frames:", missing)
print("Expected missing frames:", expected)

if np.array_equal(received, np.setdiff1d(baseline, expected)):
    print("PASS: Correct frame alignment!")
    print("No frame index shifting detected.")
else:
    print("FAIL: Frame alignment mismatch!")
