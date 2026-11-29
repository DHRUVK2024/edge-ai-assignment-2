# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
import matplotlib.pyplot as plt
import csv

from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

SEED = 42

configurations = {
    "int16_baseline": "mission5_error_results.npz",

    "int8_scale1":
        "mission5_int8_scale1_analysis.npz",

    "int8_scale01":
        "mission5_int8_scale01_analysis.npz",

    "8khz_no_antialias":
        "mission5_8khz_no_antialias_analysis.npz"
}

# Load baseline metadata
baseline = np.load("mission5_error_results.npz")

labels = baseline["labels"]
clip_ids = baseline["clip_ids"]

classes = np.unique(labels)

# Create stratified train-test split
rng = np.random.default_rng(SEED)

train_indices = []
test_indices = []

for label in classes:

    indices = np.where(labels == label)[0]

    rng.shuffle(indices)

    train_indices.extend(indices[:16])
    test_indices.extend(indices[16:])

train_indices = np.array(train_indices)
test_indices = np.array(test_indices)

assert len(train_indices) == 96
assert len(test_indices) == 48

assert len(np.intersect1d(
    train_indices, test_indices
)) == 0

print("===== DATASET SPLIT =====")
print("Training clips:", len(train_indices))
print("Testing clips:", len(test_indices))

for label in classes:

    print(
        label,
        "| Train:",
        np.sum(labels[train_indices] == label),
        "| Test:",
        np.sum(labels[test_indices] == label)
    )


# Convert frame features into clip features
def clip_features(frames):

    mean = np.mean(frames, axis=1)
    std = np.std(frames, axis=1)

    return np.concatenate([mean, std], axis=1)


# Nearest centroid prediction
def predict(X, centroids):

    distances = np.linalg.norm(
        X[:, None, :] - centroids[None, :, :],
        axis=2
    )

    return classes[np.argmin(distances, axis=1)]


comparison = []

# Combined confusion matrix figure
fig, axes = plt.subplots(
    4, 2,
    figsize=(15, 22)
)

for row, (name, filename) in enumerate(
    configurations.items()
):

    print("\n" + "=" * 50)
    print("CONFIGURATION:", name)
    print("=" * 50)

    data = np.load(filename)

    assert np.array_equal(
        labels, data["labels"]
    )

    assert np.array_equal(
        clip_ids, data["clip_ids"]
    )

    # Load original filtered reference
    if name == "int16_baseline":

        laptop_frames = data["original_frames"]

    else:

        laptop_frames = data["reference_frames"]

    board_frames = data["board_frames"]

    # Generate 80 features per clip
    X_laptop = clip_features(laptop_frames)
    X_board = clip_features(board_frames)

    assert X_laptop.shape == (144, 80)
    assert X_board.shape == (144, 80)

    assert np.all(np.isfinite(X_laptop))
    assert np.all(np.isfinite(X_board))

    # Training data
    X_train = X_laptop[train_indices]

    y_train = labels[train_indices]
    y_test = labels[test_indices]

    # Standardisation using training data only
    train_mean = np.mean(X_train, axis=0)
    train_std = np.std(X_train, axis=0)

    # Prevent division by zero
    train_std = np.where(
        train_std < 1e-8,
        1.0,
        train_std
    )

    X_train = (
        X_train - train_mean
    ) / train_std

    X_test_laptop = (
        X_laptop[test_indices] - train_mean
    ) / train_std

    X_test_board = (
        X_board[test_indices] - train_mean
    ) / train_std

    # Calculate one centroid per class
    centroids = np.array([

        np.mean(
            X_train[y_train == label],
            axis=0
        )

        for label in classes

    ])

    # Predict using the same classifier
    laptop_predictions = predict(
        X_test_laptop, centroids
    )

    board_predictions = predict(
        X_test_board, centroids
    )

    # Calculate classification accuracy
    laptop_accuracy = 100 * np.mean(
        laptop_predictions == y_test
    )

    board_accuracy = 100 * np.mean(
        board_predictions == y_test
    )

    agreement = 100 * np.mean(
        laptop_predictions == board_predictions
    )

    accuracy_drop = (
        laptop_accuracy - board_accuracy
    )

    print("Laptop accuracy:", laptop_accuracy, "%")

    print("ESP32 accuracy:", board_accuracy, "%")

    print("Prediction agreement:", agreement, "%")

    print("Accuracy drop:", accuracy_drop,
          "percentage points")

    print(
        "Laptop correct predictions:",
        np.sum(laptop_predictions == y_test),
        "/ 48"
    )

    print(
        "ESP32 correct predictions:",
        np.sum(board_predictions == y_test),
        "/ 48"
    )

    print("\nClass-wise accuracy:")

    for label in classes:

        mask = y_test == label

        laptop_class_acc = 100 * np.mean(
            laptop_predictions[mask] == y_test[mask]
        )

        board_class_acc = 100 * np.mean(
            board_predictions[mask] == y_test[mask]
        )

        print(
            label,
            "| Laptop:", laptop_class_acc, "%",
            "| ESP32:", board_class_acc, "%"
        )

    # Generate confusion matrices
    cm_laptop = confusion_matrix(
        y_test,
        laptop_predictions,
        labels=classes
    )

    cm_board = confusion_matrix(
        y_test,
        board_predictions,
        labels=classes
    )

    print("\nLaptop confusion matrix:")
    print(cm_laptop)

    print("\nESP32 confusion matrix:")
    print(cm_board)

    for col, (cm, source, accuracy) in enumerate([

        (cm_laptop, "Laptop", laptop_accuracy),

        (cm_board, "ESP32", board_accuracy)

    ]):

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=classes
        )

        display.plot(
            ax=axes[row, col],
            cmap="Blues",
            colorbar=False,
            xticks_rotation=45,
            im_kw={"vmin": 0, "vmax": 8}
        )

        axes[row, col].set_title(
            f"{name} - {source}\n"
            f"Accuracy: {accuracy:.2f}%"
        )

    comparison.append([
        name,
        laptop_accuracy,
        board_accuracy,
        agreement,
        accuracy_drop
    ])

    # Save classifier results
    np.savez_compressed(
        f"mission5_{name}_classifier.npz",

        classes=classes,

        centroids=centroids,

        train_mean=train_mean,

        train_std=train_std,

        train_indices=train_indices,

        test_indices=test_indices,

        train_clip_ids=clip_ids[train_indices],

        test_clip_ids=clip_ids[test_indices],

        actual=y_test,

        laptop_predictions=laptop_predictions,

        board_predictions=board_predictions,

        laptop_accuracy=laptop_accuracy,

        board_accuracy=board_accuracy,

        agreement=agreement
    )

    print("\nSUCCESS:", name)


# Save combined confusion matrices
fig.tight_layout()

fig.savefig(
    "mission5_final_confusion_matrices.png",
    dpi=300
)

plt.close(fig)


# Save one final classification CSV
with open(
    "mission5_final_classification.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Configuration",
        "Laptop Accuracy (%)",
        "ESP32 Accuracy (%)",
        "Prediction Agreement (%)",
        "Accuracy Drop (percentage points)"
    ])

    writer.writerows(comparison)


# Accuracy comparison graph
names = [row[0] for row in comparison]

x = np.arange(len(names))
width = 0.35

plt.figure(figsize=(12, 6))

plt.bar(
    x - width / 2,
    [row[1] for row in comparison],
    width,
    label="Laptop"
)

plt.bar(
    x + width / 2,
    [row[2] for row in comparison],
    width,
    label="ESP32"
)

plt.xticks(x, names, rotation=15)
plt.ylim(0, 100)

plt.ylabel("Classification Accuracy (%)")
plt.title("Final Classification Comparison")

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "mission5_final_accuracy_comparison.png",
    dpi=300
)

plt.close()


print("\n===== FINAL CLASSIFICATION RESULTS =====")

for row in comparison:

    print("\nConfiguration:", row[0])

    print("Laptop accuracy:", round(row[1], 2), "%")

    print("ESP32 accuracy:", round(row[2], 2), "%")

    print("Agreement:", round(row[3], 2), "%")

    print("Accuracy drop:", round(row[4], 2),
          "percentage points")

print("\nALL CLASSIFICATION EXPERIMENTS COMPLETED!")