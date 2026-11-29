import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

# Exact CSV files from completed verification runs
MAIN_CSV = OUT / "mission1_new_results_20261130_003809.csv"
USB_CSV = OUT / "mission1_usb_unlimited_20261130_005441.csv"

RUN_LABEL = "New Verification Runs - 30 November 2026"

# ==========================================
# LOAD EXPERIMENTAL DATA
# ==========================================

with open(MAIN_CSV, newline="") as f:
    rows = list(csv.DictReader(f))

with open(USB_CSV, newline="") as f:
    unlimited_rows = list(csv.DictReader(f))

assert len(rows) == 39, "Expected 39 main test results"
assert len(unlimited_rows) == 3, "Expected 3 unlimited USB results"

print("Main experiment results:", len(rows))
print("Additional USB results:", len(unlimited_rows))

def select(experiment):
    return [
        r for r in rows
        if r["Experiment"] == experiment
    ]

def accepted_rate(row):
    bytes_per_sample = {
        "i8": 1,
        "i16": 2,
        "f32": 4
    }

    return (
        int(row["Received Samples"])
        * bytes_per_sample[row["Format"]]
        / (float(row["Board Time ms"]) / 1000)
    )

def save_graph(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=300)
    plt.close()
    print("Saved:", filename)

# ==========================================
# GRAPH 1: UART Baud Rate vs Throughput
# ==========================================

data = sorted(
    select("UART baud comparison"),
    key=lambda r: int(r["Baud"])
)

baud = [int(r["Baud"]) for r in data]
theoretical = [b / 10 for b in baud]
measured = [float(r["Host Sending B/s"]) for r in data]

plt.figure(figsize=(9, 5))

plt.plot(
    baud, theoretical,
    marker="o",
    label="Theoretical UART 8N1 limit"
)

plt.plot(
    baud, measured,
    marker="s",
    linestyle="--",
    label="Measured zero-loss sending rate"
)

plt.xlabel("UART Baud Rate")
plt.ylabel("Rate (B/s)")
plt.title("UART Baud Rate vs Throughput\n" + RUN_LABEL)
plt.xticks(baud, [str(b) for b in baud])
plt.legend()
plt.grid(alpha=0.3)

save_graph("mission1_uart_throughput.png")

# ==========================================
# GRAPH 2: Packet Size vs Throughput
# ==========================================

data = sorted(
    select("UART packet size"),
    key=lambda r: int(r["Packet Size"])
)

packet_sizes = [r["Packet Size"] for r in data]
throughput = [float(r["Host Sending B/s"]) for r in data]

plt.figure(figsize=(9, 5))

bars = plt.bar(
    packet_sizes,
    throughput,
    color="steelblue"
)

plt.bar_label(bars, fmt="%.0f", padding=3)

plt.xlabel("Samples per Packet")
plt.ylabel("Zero-Loss Sending Rate (B/s)")
plt.title("UART Packet Size vs Throughput\n" + RUN_LABEL)
plt.ylim(0, max(throughput) * 1.15)
plt.grid(axis="y", alpha=0.3)

save_graph("mission1_packet_size.png")

# ==========================================
# GRAPH 3: Native USB Speed Sweep
# ==========================================

data = select("USB speed sweep")

speed_order = ["1", "2", "4", "6", "8", "Unlimited"]

data = sorted(
    data,
    key=lambda r: speed_order.index(r["Requested Speed"])
)

speeds = [
    r["Requested Speed"] + "x"
    if r["Requested Speed"] != "Unlimited"
    else "Unlimited"
    for r in data
]

host_rates = [
    float(r["Host Sending B/s"])
    for r in data
]

board_rates = [
    accepted_rate(r)
    for r in data
]

colors = [
    "seagreen" if r["Status"] == "PASS"
    else "indianred"
    for r in data
]

x = np.arange(len(speeds))
width = 0.36

plt.figure(figsize=(11, 6))

plt.bar(
    x - width / 2,
    host_rates,
    width,
    color=colors,
    label="Host sending rate (green: pass, red: fail)"
)

plt.bar(
    x + width / 2,
    board_rates,
    width,
    color="steelblue",
    label="Board-accepted payload rate"
)

plt.xticks(x, speeds)
plt.xlabel("Requested Streaming Speed")
plt.ylabel("Rate (B/s)")
plt.title("Native USB Speed Sweep\n" + RUN_LABEL)
plt.legend()
plt.grid(axis="y", alpha=0.3)

save_graph("mission1_usb_throughput.png")

# ==========================================
# GRAPH 4: Native USB Baud Comparison
# ==========================================

reliable = sorted(
    select("USB nominal baud"),
    key=lambda r: int(r["Baud"])
)

unlimited = sorted(
    unlimited_rows,
    key=lambda r: int(r["Nominal Baud"])
)

usb_baud = [r["Baud"] for r in reliable]

reliable_rates = [
    float(r["Host Sending B/s"])
    for r in reliable
]

unlimited_host = [
    float(r["Host Sending B/s"])
    for r in unlimited
]

unlimited_board = [
    float(r["Accepted Payload B/s"])
    for r in unlimited
]

plt.figure(figsize=(10, 6))

plt.plot(
    usb_baud,
    reliable_rates,
    marker="o",
    color="seagreen",
    label="4x sending, 320 samples (PASS)"
)

plt.plot(
    usb_baud,
    unlimited_host,
    marker="s",
    color="indianred",
    linestyle="--",
    label="Unlimited sending, 1024 samples (FAIL)"
)

plt.plot(
    usb_baud,
    unlimited_board,
    marker="^",
    color="steelblue",
    label="Unlimited board-accepted rate (FAIL)"
)

plt.xlabel("Nominal USB Baud Rate")
plt.ylabel("Rate (B/s)")
plt.title("Native USB Baud Comparison\n" + RUN_LABEL)
plt.ylim(bottom=0)
plt.legend()
plt.grid(alpha=0.3)

save_graph("mission1_usb_baud_comparison.png")

# ==========================================
# GRAPH 5: USB Sample Reception and Loss
# ==========================================

data = select("USB speed sweep")

data = sorted(
    data,
    key=lambda r: speed_order.index(r["Requested Speed"])
)

received = [
    int(r["Received Samples"])
    for r in data
]

missing = [
    int(r["Missing Samples"])
    for r in data
]

plt.figure(figsize=(10, 6))

plt.bar(
    speeds,
    received,
    color="seagreen",
    label="Received samples"
)

plt.bar(
    speeds,
    missing,
    bottom=received,
    color="indianred",
    label="Missing samples"
)

for i, r in enumerate(data):
    loss = (
        int(r["Missing Samples"])
        / int(r["Expected Samples"])
        * 100
    )

    plt.text(
        i,
        81500,
        f"{loss:.2f}% loss",
        ha="center",
        fontsize=9
    )

plt.ylim(0, 95000)
plt.xlabel("Requested Streaming Speed")
plt.ylabel("Number of Samples")
plt.title("Native USB Sample Reception and Loss\n" + RUN_LABEL)
plt.legend()
plt.grid(axis="y", alpha=0.3)

save_graph("mission1_usb_sample_loss.png")

print("\n===== ALL FIVE GRAPHS GENERATED =====")
print("Source:", MAIN_CSV.name)
print("Source:", USB_CSV.name)
print("No experimental measurements are hardcoded.")