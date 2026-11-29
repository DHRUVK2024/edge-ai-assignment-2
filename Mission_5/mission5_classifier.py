# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np

# Load laptop and ESP32 features
laptop = np.load("mission5_laptop_features.npz")
board = np.load("mission5_board_features.npz")

X_laptop = laptop["features"]
X_board = board["features"]
y = laptop["labels"]

# Verify dataset alignment
assert np.array_equal(laptop["labels"], board["labels"])
assert np.array_equal(laptop["clip_ids"], board["clip_ids"])

classes = np.unique(y)

# Reproducible stratified split
rng = np.random.default_rng(42)

train_indices = []
test_indices = []

for label in classes:

    indices = np.where(y == label)[0]
    rng.shuffle(indices)

    train_indices.extend(indices[:18])
    test_indices.extend(indices[18:])

train_indices = np.array(train_indices)
test_indices = np.array(test_indices)

# Train using laptop features only
X_train = X_laptop[train_indices]
y_train = y[train_indices]

# Calculate one centroid per class
centroids = np.array([
    X_train[y_train == label].mean(axis=0)
    for label in classes
])

def predict(X):

    distances = np.linalg.norm(
        X[:, None, :] - centroids[None, :, :],
        axis=2
    )

    return classes[np.argmin(distances, axis=1)]

# Test using identical held-out clips
y_test = y[test_indices]

laptop_predictions = predict(X_laptop[test_indices])
board_predictions = predict(X_board[test_indices])

laptop_accuracy = np.mean(laptop_predictions == y_test)
board_accuracy = np.mean(board_predictions == y_test)

agreement = np.mean(
    laptop_predictions == board_predictions
)

print("===== NEAREST CENTROID CLASSIFIER =====")

print("Training clips:", len(train_indices))
print("Testing clips:", len(test_indices))
print("Number of classes:", len(classes))
print("Centroid shape:", centroids.shape)

print("\n===== CLASSIFICATION RESULTS =====")

print(f"Laptop accuracy: {laptop_accuracy * 100:.2f}%")
print(f"ESP32 feature accuracy: {board_accuracy * 100:.2f}%")
print(f"Prediction agreement: {agreement * 100:.2f}%")

print("\n===== FEATURE COMPARISON =====")

error = np.abs(
    laptop["frames"] - board["frames"]
)

print(f"Mean absolute error: {error.mean():.8f} dB")
print(f"Maximum absolute error: {error.max():.8f} dB")
print("Values exceeding 0.05 dB:",
      np.sum(error > 0.05))

np.savez(
    "mission5_classifier_results.npz",
    centroids=centroids,
    classes=classes,
    train_indices=train_indices,
    test_indices=test_indices,
    actual=y_test,
    laptop_predictions=laptop_predictions,
    board_predictions=board_predictions
)

print("\nSUCCESS: Classification completed!")
