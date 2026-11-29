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

from team_audio import get_clip

TEAM = 8

# Parameterised feature extraction
def features(x, fs, win, hop, nfft, mels):

    x = np.asarray(x, dtype=np.float64)
    window = np.hanning(win)

    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    edges = mel2hz(np.linspace(
        hz2mel(20),
        hz2mel(fs / 2),
        mels + 2
    ))

    freqs = np.arange(nfft // 2 + 1) * fs / nfft

    mel_filters = np.zeros((mels, len(freqs)))

    for m in range(mels):

        lo, ce, hi = edges[m:m+3]

        mel_filters[m] = np.maximum(
            0,
            np.minimum(
                (freqs - lo) / (ce - lo),
                (hi - freqs) / (hi - ce)
            )
        )

    output = []

    for start in range(0, len(x) - win + 1, hop):

        frame = x[start:start + win] * window

        spectrum = np.fft.rfft(frame, n=nfft)

        power = np.abs(spectrum) ** 2 / nfft

        mel_energy = mel_filters @ power

        log_mel = 10 * np.log10(
            np.maximum(mel_energy, 1e-10)
        )

        output.append(log_mel)

    return np.array(output)


configurations = [
    "int8_scale1",
    "int8_scale01",
    "8khz_no_antialias"
]

comparison = []

# Load baseline results
baseline = np.load("mission5_error_results.npz")

comparison.append([
    "int16_baseline",
    np.mean(baseline["quantisation_error"]),
    np.max(baseline["quantisation_error"]),
    np.mean(baseline["computation_error"]),
    np.max(baseline["computation_error"]),
    np.mean(baseline["total_error"]),
    np.max(baseline["total_error"])
])


def report_error(name, error):

    print(f"\n{name}")

    print("Mean error:", np.mean(error), "dB")
    print("Maximum error:", np.max(error), "dB")
    print("RMSE:", np.sqrt(np.mean(error ** 2)), "dB")

    print("Values exceeding 0.05 dB:",
          np.sum(error > 0.05))


for name in configurations:

    print("\n" + "=" * 55)
    print("CONFIGURATION:", name)
    print("=" * 55)

    data = np.load(f"mission5_{name}_board.npz")

    fs = int(data["fs"])
    win = int(data["win"])
    hop = int(data["hop"])
    nfft = int(data["nfft"])
    mels = int(data["mels"])

    fmt = str(data["fmt"].item())
    scale = float(data["scale"])
    antialias = bool(data["antialias"])

    labels = data["labels"]
    clip_ids = data["clip_ids"]

    audio_data = data["audio"]
    board_frames = data["frames"]

    assert np.array_equal(clip_ids, baseline["clip_ids"])
    assert np.array_equal(labels, baseline["labels"])

    qmax = 127 if fmt == "i8" else 32767
    qmin = -128 if fmt == "i8" else -32768

    reference_frames = []
    original_frames = []
    quantised_frames = []

    for i, clip_id in enumerate(clip_ids):

        # Filtered float32 reference
        reference = get_clip(
            TEAM,
            int(clip_id),
            fs=fs,
            antialias=True
        ).astype(np.float32)

        # Actual audio before quantisation
        original = get_clip(
            TEAM,
            int(clip_id),
            fs=fs,
            antialias=antialias
        ).astype(np.float32)

        # Verify quantised audio
        expected = np.clip(
            np.round(original / scale * qmax),
            qmin,
            qmax
        )

        assert np.array_equal(
            expected, audio_data[i]
        ), f"Audio mismatch: clip {clip_id}"

        # Reconstruct transmitted audio
        quantised = (
            audio_data[i].astype(np.float64)
            * scale / qmax
        )

        reference_frames.append(
            features(reference, fs, win, hop, nfft, mels)
        )

        original_frames.append(
            features(original, fs, win, hop, nfft, mels)
        )

        quantised_frames.append(
            features(quantised, fs, win, hop, nfft, mels)
        )

        if (i + 1) % 24 == 0:
            print(f"Processed {i + 1}/144 clips")

    reference_frames = np.array(reference_frames)
    original_frames = np.array(original_frames)
    quantised_frames = np.array(quantised_frames)

    assert reference_frames.shape == (144, 49, 40)
    assert reference_frames.shape == original_frames.shape
    assert original_frames.shape == quantised_frames.shape
    assert quantised_frames.shape == board_frames.shape

    for frames in [
        reference_frames,
        original_frames,
        quantised_frames,
        board_frames
    ]:
        assert np.all(np.isfinite(frames))

    # Calculate errors
    aliasing_error = np.abs(
        reference_frames - original_frames
    )

    quantisation_error = np.abs(
        original_frames - quantised_frames
    )

    computation_error = np.abs(
        quantised_frames - board_frames
    )

    total_error = np.abs(
        reference_frames - board_frames
    )

    errors = {
        "Quantisation": quantisation_error,
        "Computation": computation_error,
        "Total": total_error
    }

    if not antialias:
        errors["Aliasing"] = aliasing_error

    classes = np.unique(labels)

    for error_name, error in errors.items():

        report_error(error_name.upper(), error)

        print("\nClass-wise error:")

        for label in classes:

            mask = labels == label

            print(
                label,
                "| Mean:", np.mean(error[mask]),
                "| Maximum:", np.max(error[mask])
            )

        # Per-band error
        band_mean = np.mean(error, axis=(0, 1))
        band_max = np.max(error, axis=(0, 1))

        print("\nHighest mean error band:",
              np.argmax(band_mean))

        print("Maximum error band:",
              np.argmax(band_max))

        np.savetxt(
            f"mission5_{name}_{error_name.lower()}_bands.csv",
            np.column_stack([
                np.arange(mels),
                band_mean,
                band_max
            ]),
            delimiter=",",
            header="Mel Band,Mean Error,Maximum Error",
            comments=""
        )

        # Generate class-wise heatmaps
        for metric in ["mean", "maximum"]:

            operation = np.mean if metric == "mean" else np.max

            heatmap = np.array([
                operation(
                    error[labels == c],
                    axis=(0, 1)
                )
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
            plt.xticks(range(0, mels, 2))

            plt.xlabel("Mel Band")
            plt.ylabel("Audio Class")

            plt.title(
                f"{name} - {error_name} {metric} error"
            )

            plt.tight_layout()

            plt.savefig(
                f"mission5_{name}_{error_name.lower()}_{metric}_heatmap.png",
                dpi=300
            )

            plt.close()

    # Save results for final classification
    np.savez_compressed(
        f"mission5_{name}_analysis.npz",
        reference_frames=reference_frames,
        original_frames=original_frames,
        quantised_frames=quantised_frames,
        board_frames=board_frames,
        aliasing_error=aliasing_error,
        quantisation_error=quantisation_error,
        computation_error=computation_error,
        total_error=total_error,
        labels=labels,
        clip_ids=clip_ids
    )

    comparison.append([
        name,
        np.mean(quantisation_error),
        np.max(quantisation_error),
        np.mean(computation_error),
        np.max(computation_error),
        np.mean(total_error),
        np.max(total_error)
    ])

    print("\nSUCCESS:", name, "analysis completed!")


# Save final comparison table
with open(
    "mission5_configuration_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Configuration",
        "Quantisation MAE",
        "Quantisation Maximum",
        "Computation MAE",
        "Computation Maximum",
        "Total MAE",
        "Total Maximum"
    ])

    writer.writerows(comparison)


print("\n===== FINAL CONFIGURATION COMPARISON =====")

for row in comparison:

    print("\nConfiguration:", row[0])
    print("Quantisation MAE:", row[1])
    print("Quantisation maximum:", row[2])
    print("Computation MAE:", row[3])
    print("Computation maximum:", row[4])
    print("Total MAE:", row[5])
    print("Total maximum:", row[6])


# Plot overall mean error comparison
names = [row[0] for row in comparison]

x = np.arange(len(names))
width = 0.25

plt.figure(figsize=(12, 6))

plt.bar(
    x - width,
    [row[1] for row in comparison],
    width,
    label="Quantisation"
)

plt.bar(
    x,
    [row[3] for row in comparison],
    width,
    label="Computation"
)

plt.bar(
    x + width,
    [row[5] for row in comparison],
    width,
    label="Total"
)

plt.xticks(x, names, rotation=15)
plt.yscale("log")

plt.ylabel("Mean Absolute Error (dB)")
plt.title("Feature Error Comparison Across Configurations")

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "mission5_final_error_comparison.png",
    dpi=300
)

plt.close()

print("\nALL ALTERNATIVE ANALYSES COMPLETED!")