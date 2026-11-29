# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np

# Load laptop and ESP32 features
reference = np.load("mission3_reference.npy")
board = np.load("mission3_board.npy")
indices = np.load("mission3_frame_indices.npy")

print("===== FEATURE COMPARISON =====")

print("Laptop shape:", reference.shape)
print("ESP32 shape:", board.shape)

# Verify shape and frame alignment
expected_indices = np.arange(len(reference)) * 320

if reference.shape != board.shape:
    raise ValueError("Feature shapes do not match!")

if not np.array_equal(indices, expected_indices):
    raise ValueError("Frame indices do not match!")

# Calculate errors
difference = reference - board
absolute_error = np.abs(difference)

mae = np.mean(absolute_error)
max_error = np.max(absolute_error)
rmse = np.sqrt(np.mean(difference ** 2))

print("\n===== ACCURACY RESULTS =====")
print(f"Mean Absolute Error: {mae:.8f} dB")
print(f"Maximum Error: {max_error:.8f} dB")
print(f"RMSE: {rmse:.8f} dB")
print("Values exceeding 0.05 dB:",
      np.sum(absolute_error > 0.05))

if max_error <= 0.05:
    print("\nPASS: All features are within 0.05 dB!")
else:
    print("\nFAIL: Error exceeds 0.05 dB!")
