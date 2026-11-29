# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np

# Load previously recorded timing data
compute_us = np.load("mission3_compute_us.npy")
lag_s = np.load("mission3_lag.npy")

compute_ms = compute_us / 1000
lag_ms = lag_s * 1000

hop_ms = 20

print("===== COMPUTATION TIME =====")
print(f"Average: {np.mean(compute_ms):.4f} ms")
print(f"Minimum: {np.min(compute_ms):.4f} ms")
print(f"Maximum: {np.max(compute_ms):.4f} ms")
print(f"95th percentile: {np.percentile(compute_ms, 95):.4f} ms")

print("\n===== LATENCY RESULTS =====")
print(f"Average latency: {np.mean(lag_ms):.4f} ms")
print(f"Minimum latency: {np.min(lag_ms):.4f} ms")
print(f"Maximum latency: {np.max(lag_ms):.4f} ms")
print(f"95th percentile: {np.percentile(lag_ms, 95):.4f} ms")

print("\n===== REAL-TIME ANALYSIS =====")
print("Hop interval:", hop_ms, "ms")
print("Frames exceeding computation budget:",
      np.sum(compute_ms > hop_ms))

utilisation = np.mean(compute_ms) / hop_ms * 100

print(f"Computation utilisation: {utilisation:.2f}%")

if np.max(compute_ms) <= hop_ms:
    print("PASS: Computation meets real-time budget!")
else:
    print("FAIL: Computation exceeds real-time budget!")
