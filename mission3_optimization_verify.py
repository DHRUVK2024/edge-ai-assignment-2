import numpy as np

for port in ["COM12", "COM11"]:

    dft = np.load(f"mission3_DFT_{port}.npz")
    fft = np.load(f"mission3_FFT_{port}.npz")

    common, dft_idx, fft_idx = np.intersect1d(
        dft["first_sample"],
        fft["first_sample"],
        return_indices=True
    )

    print(f"\n===== {port} COMPARISON =====")

    if len(common) == 0:
        print("FAIL: No matching frames")
        continue

    original = dft["features"][dft_idx]
    optimized = fft["features"][fft_idx]

    error = np.abs(original - optimized)

    print("Matching frames:", len(common))
    print("Feature values compared:", error.size)
    print("Mean error (dB):", np.mean(error))
    print("Maximum error (dB):", np.max(error))
    print("Values exceeding 0.05 dB:",
          np.count_nonzero(error > 0.05))

    if np.all(error <= 0.05):
        print("PASS: Optimization accuracy verified!")
    else:
        print("FAIL: Error exceeds tolerance")