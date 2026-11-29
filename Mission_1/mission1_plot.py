# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import matplotlib.pyplot as plt

# ==========================================
# GRAPH 1: UART Baud Rate vs Throughput
# ==========================================

baud = [115200, 921600, 2000000]
theoretical = [11520, 92160, 200000]
measured = [11524.26, 91912.79, 196109.03]

plt.figure(figsize=(8, 5))

plt.plot(baud, theoretical, marker="o", label="Theoretical")
plt.plot(baud, measured, marker="s", linestyle="--", label="Measured")

plt.xlabel("Baud Rate")
plt.ylabel("Throughput (B/s)")
plt.title("UART Baud Rate vs Throughput")
plt.legend()
plt.grid(True)
plt.ticklabel_format(style="plain", axis="x")
plt.tight_layout()
plt.savefig("mission1_uart_throughput.png", dpi=300)
plt.close()

# ==========================================
# GRAPH 2: Packet Size vs Throughput
# ==========================================

packet_sizes = ["8", "64", "320", "1024"]

throughput = [
    51166.47,
    81883.70,
    90512.82,
    91912.79
]

plt.figure(figsize=(8, 5))

plt.bar(packet_sizes, throughput)

plt.xlabel("Samples per Packet")
plt.ylabel("Throughput (B/s)")
plt.title("Packet Size vs Throughput")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("mission1_packet_size.png", dpi=300)
plt.close()

# ==========================================
# GRAPH 3: Native USB Throughput
# ==========================================

speeds = ["1x", "2x", "4x", "6x", "8x", "Unlimited"]

usb_throughput = [
    31984.54,
    63943.27,
    127784.91,
    191519.03,
    255180.85,
    417925.45
]

colors = [
    "green",
    "green",
    "green",
    "green",
    "red",
    "red"
]

plt.figure(figsize=(8, 5))

plt.bar(speeds, usb_throughput, color=colors)

plt.xlabel("Streaming Speed")
plt.ylabel("Host Sending Rate (B/s)")
plt.title("Native USB Throughput (Green: Pass, Red: Fail)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("mission1_usb_throughput.png", dpi=300)
plt.close()

print("All three graphs saved successfully!")
# ==========================================
# GRAPH 4: Native USB Baud Rate Comparison
# ==========================================

usb_baud = ["115200", "921600", "2000000"]

usb_reliable = [
    127759.52,
    127805.04,
    127789.01
]

usb_unlimited = [
    505019.42,
    506566.53,
    528538.61
]

plt.figure(figsize=(8, 5))

plt.plot(
    usb_baud, usb_reliable,
    marker="o", color="green",
    label="4x Streaming (PASS)"
)

plt.plot(
    usb_baud, usb_unlimited,
    marker="s", color="red",
    linestyle="--",
    label="Unlimited Sending (FAIL)"
)

plt.xlabel("Nominal USB Baud Rate")
plt.ylabel("Host Sending Rate (B/s)")
plt.title("Native USB Baud Rate vs Sending Rate")
plt.ylim(bottom=0)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("mission1_usb_baud_comparison.png", dpi=300)
plt.close()

print("USB baud comparison graph saved!")