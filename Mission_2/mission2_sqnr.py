# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
from team_audio import get_clip


def quantise(x, bits, scale=1.0):
    max_val = 2**(bits - 1) - 1
    min_val = -2**(bits - 1)

    scaled = (x / scale) * max_val
    rounded = np.round(scaled)

    q = np.clip(rounded, min_val, max_val)

    if bits == 16:
        return q.astype(np.int16)
    elif bits == 8:
        return q.astype(np.int8)
    else:
        raise ValueError("Unsupported bit depth")


def reconstruct(q, bits, scale=1.0):
    max_val = 2**(bits - 1) - 1
    q = q.astype(np.float64)

    reconstructed = (q * scale) / max_val

    return reconstructed
def pack(q, bits):
    dtype = "<i2" if bits == 16 else "i1"
    return q.astype(dtype).tobytes()


def unpack(data, bits):
    dtype = "<i2" if bits == 16 else "i1"
    return np.frombuffer(data, dtype=dtype)
    # Use np.frombuffer to return integer samples

def calculate_sqnr(original, reconstructed):
    signal_power = np.mean(original ** 2)
    noise_power = np.mean((original - reconstructed) ** 2)

    # Calculate SQNR using the formula below
    sqnr = 10 * np.log10(signal_power / noise_power)

    return sqnr
team = 8
fs = 16000

word = get_clip(team, 0, fs=fs, antialias=True)
silence = get_clip(team, 120, fs=fs, antialias=True)

print("Word samples:", len(word))
print("Silence samples:", len(silence))

print("Word peak amplitude:", np.max(np.abs(word)))
print("Silence peak amplitude:", np.max(np.abs(silence)))


# Quantisation testing

word_i16 = quantise(word, 16, 1.0)
word_i8 = quantise(word, 8, 1.0)

print("\n===== QUANTISATION RESULTS =====")

print("Int16 data type:", word_i16.dtype)
print("Int16 size:", word_i16.nbytes)

print("Int8 data type:", word_i8.dtype)
print("Int8 size:", word_i8.nbytes)


# Reconstruction testing

word_reconstructed_i16 = reconstruct(word_i16, 16, 1.0)
word_reconstructed_i8 = reconstruct(word_i8, 8, 1.0)

print("\n===== RECONSTRUCTION RESULTS =====")

print("Original samples:", word[:5])
print("Int16 reconstructed:", word_reconstructed_i16[:5])
print("Int8 reconstructed:", word_reconstructed_i8[:5])
print("\n===== SQNR RESULTS =====")

print("Int16 SQNR:", calculate_sqnr(
    word, word_reconstructed_i16), "dB")

print("Int8 SQNR:", calculate_sqnr(
    word, word_reconstructed_i8), "dB")
silence_i16 = quantise(silence, 16, 1.0)
silence_i8 = quantise(silence, 8, 1.0)

silence_reconstructed_i16 = reconstruct(silence_i16, 16, 1.0)
silence_reconstructed_i8 = reconstruct(silence_i8, 8, 1.0)

print("\n===== SILENCE SQNR RESULTS =====")

print("Silence Int16 SQNR:", calculate_sqnr(
    silence, silence_reconstructed_i16), "dB")

print("Silence Int8 SQNR:", calculate_sqnr(
    silence, silence_reconstructed_i8), "dB")

word_i8_small = quantise(word, 8, 0.1)
word_reconstructed_small = reconstruct(word_i8_small, 8, 0.1)

print("\n===== SMALLER SCALE SQNR RESULTS =====")
print("Word Int8 SQNR (S=0.1):",
      calculate_sqnr(word, word_reconstructed_small), "dB")
silence_i8_small = quantise(silence, 8, 0.1)
silence_reconstructed_small = reconstruct(silence_i8_small, 8, 0.1)

print("Silence Int8 SQNR (S=0.1):",
      calculate_sqnr(silence, silence_reconstructed_small), "dB")
print("\n===== CLIPPING RESULTS =====")

print("Word samples outside scale:",
      np.count_nonzero(np.abs(word) > 0.1))

print("Silence samples outside scale:",
      np.count_nonzero(np.abs(silence) > 0.1))
packed_i16 = pack(word_i16, 16)
packed_i8 = pack(word_i8, 8)

print("\n===== PACKING RESULTS =====")
print("Int16 packed bytes:", len(packed_i16))
print("Int8 packed bytes:", len(packed_i8))
unpacked_i16 = unpack(packed_i16, 16)
unpacked_i8 = unpack(packed_i8, 8)

print("\n===== UNPACKING RESULTS =====")

print("Int16 identical:",
      np.array_equal(word_i16, unpacked_i16))

print("Int8 identical:",
      np.array_equal(word_i8, unpacked_i8))