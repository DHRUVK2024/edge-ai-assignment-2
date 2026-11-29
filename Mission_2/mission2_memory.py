# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


fs = 16000
duration = 1

formats = {
    "int8": 1,
    "int16": 2,
    "float32": 4
}

memory = {
    "SRAM (example 512 KB)": 512 * 1024,
    "PSRAM (8 MB)": 8 * 1024 * 1024
}

print("===== MEMORY COMPARISON =====")

for memory_name, capacity in memory.items():
    print(f"\n{memory_name}")

    for fmt, bytes_per_sample in formats.items():
        clip_size = fs * duration * bytes_per_sample
        clips = capacity // clip_size

        print(f"{fmt}: {clips} clips")
