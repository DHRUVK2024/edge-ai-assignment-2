
import numpy as np

frequency = 6000
duration = 1.0

for fs in [48000, 8000]:
    t = np.arange(int(fs * duration)) / fs
    audio = np.sin(2 * np.pi * frequency * t)

    spectrum = np.abs(np.fft.rfft(audio))
    frequencies = np.fft.rfftfreq(len(audio), 1 / fs)

    peak_frequency = frequencies[np.argmax(spectrum)]

    print(f"Sampling rate: {fs} Hz")
    print(f"Original frequency: {frequency} Hz")
    print(f"Detected frequency: {peak_frequency:.0f} Hz")
    print()
