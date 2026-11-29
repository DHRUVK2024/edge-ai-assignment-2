# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

data = np.load("mission5_classifier_results.npz")

classes = data["classes"]
actual = data["actual"]

laptop_pred = data["laptop_predictions"]
board_pred = data["board_predictions"]

print("===== LAPTOP CLASSIFICATION REPORT =====")

print(classification_report(
    actual,
    laptop_pred,
    labels=classes,
    zero_division=0
))

print("===== ESP32 CLASSIFICATION REPORT =====")

print(classification_report(
    actual,
    board_pred,
    labels=classes,
    zero_division=0
))

# Calculate confusion matrices
cm_laptop = confusion_matrix(
    actual, laptop_pred, labels=classes
)

cm_board = confusion_matrix(
    actual, board_pred, labels=classes
)

print("===== LAPTOP CONFUSION MATRIX =====")
print(cm_laptop)

print("\n===== ESP32 CONFUSION MATRIX =====")
print(cm_board)

print("\nIdentical confusion matrices:",
      np.array_equal(cm_laptop, cm_board))

# Plot both confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ConfusionMatrixDisplay(
    cm_laptop,
    display_labels=classes
).plot(
    ax=axes[0],
    cmap="Blues",
    colorbar=False,
    xticks_rotation=45
)

axes[0].set_title("Laptop Features - Accuracy: 58.33%")

ConfusionMatrixDisplay(
    cm_board,
    display_labels=classes
).plot(
    ax=axes[1],
    cmap="Greens",
    colorbar=False,
    xticks_rotation=45
)

axes[1].set_title("ESP32 Features - Accuracy: 58.33%")

plt.tight_layout()

plt.savefig(
    "mission5_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nSUCCESS: Confusion matrices saved!")

plt.show()
