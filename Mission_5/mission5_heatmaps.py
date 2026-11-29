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

# Load saved error results
data = np.load("mission5_error_results.npz")

labels = data["labels"]
classes = np.unique(labels)

errors = {
    "Quantisation": data["quantisation_error"],
    "Computation": data["computation_error"],
    "Total": data["total_error"]
}

print("===== MISSION 5: PER-BAND ERROR ANALYSIS =====")

for name, error in errors.items():

    # Average and maximum error for each Mel band
    band_mean = np.mean(error, axis=(0, 1))
    band_max = np.max(error, axis=(0, 1))

    worst_band = np.argmax(band_mean)

    print(f"\n===== {name.upper()} ERROR =====")

    print("Highest mean error band:", worst_band)
    print("Highest mean band error:", band_mean[worst_band])
    print("Maximum error band:", np.argmax(band_max))
    print("Maximum band error:", np.max(band_max))

    # Save per-band numerical results
    filename = f"mission5_{name.lower()}_bands.csv"

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Mel Band",
            "Mean Error (dB)",
            "Maximum Error (dB)"
        ])

        for band in range(40):

            writer.writerow([
                band,
                band_mean[band],
                band_max[band]
            ])

    # Plot mean and maximum error by Mel band
    plt.figure(figsize=(12, 5))

    plt.plot(
        range(40),
        band_mean,
        label="Mean absolute error"
    )

    plt.plot(
        range(40),
        band_max,
        label="Maximum absolute error"
    )

    plt.xlabel("Mel Band")
    plt.ylabel("Error (dB)")
    plt.title(f"{name} Error Across Mel Bands")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"mission5_{name.lower()}_bands.png",
        dpi=300
    )

    plt.close()

    # Class-wise mean and maximum error heatmaps
    for metric in ["mean", "maximum"]:

        if metric == "mean":

            heatmap = np.array([
                np.mean(error[labels == c], axis=(0, 1))
                for c in classes
            ])

        else:

            heatmap = np.array([
                np.max(error[labels == c], axis=(0, 1))
                for c in classes
            ])

        plt.figure(figsize=(14, 5))

        plt.imshow(
            heatmap,
            aspect="auto",
            cmap="inferno",
            interpolation="nearest",
            vmin=0
        )

        plt.colorbar(label="Absolute Error (dB)")

        plt.yticks(range(len(classes)), classes)
        plt.xticks(range(0, 40, 2))

        plt.xlabel("Mel Band")
        plt.ylabel("Audio Class")
        plt.title(f"{name} Error - {metric.title()}")

        plt.tight_layout()

        plt.savefig(
            f"mission5_{name.lower()}_{metric}_heatmap.png",
            dpi=300
        )

        plt.close()

        np.savetxt(
            f"mission5_{name.lower()}_{metric}_heatmap.csv",
            heatmap,
            delimiter=",",
            header=",".join(f"Band_{i}" for i in range(40)),
            comments=""
        )

print("\n===== FINAL RESULTS =====")
print("Per-band analysis completed.")
print("3 band comparison graphs generated.")
print("6 error heatmaps generated.")
print("SUCCESS: All plots saved!")
