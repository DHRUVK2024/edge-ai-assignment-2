# Team 08 (Twelve Labs): The Doorbell's Ears

**AI255TBD Edge AI · Module 2 · Assignment 2** — Sensor data acquisition on the ESP32-S3-DevKitC-1 N16R8.

**Team:** Dhruv Kumar, Aarush Luthra, Abhinav Vats and Manas Singh Rajput.

The laptop simulates the doorbell microphone by streaming 144 audio clips to the ESP32-S3. The board stores the audio in PSRAM and flash, computes 40 log-Mel features in real time, and sends them back to the laptop for analysis and classification.

## The submission

| What | Where |
|---|---|
| Mission records, commitment memo, LLM log and team reflection | `Documentation/` |
| Board firmware | `doorbell_board_starter/doorbell_board_starter.ino`, `features.h`, `partitions.csv` (all in the same folder) |
| Labelled dataset | `Mission_4/` (labelled NPZ dataset, 7,056 × 40 features) |
| Data card | [`Mission_4/mission4_data_card.md`](Mission_4/mission4_data_card.md) |
| Commitment memo | [`COMMITMENT_MEMO.md`](COMMITMENT_MEMO.md) |
| Arduino settings | [`Documentation/ARDUINO_TOOLS_SETTINGS.md`](Documentation/ARDUINO_TOOLS_SETTINGS.md) |
| Integrated test | [`Final_Integrated_Test/final_integrated_test.py`](Final_Integrated_Test/final_integrated_test.py) |

## Our design in one line

16 kHz · anti-alias filter ON · Int16 · S = 1.0 · native USB at real-time speed · PSRAM → LittleFS · 30 ms window / 20 ms hop · FFT 512 · 40 log-Mels · 1.626 ms average computation per frame · zero packet and feature loss in the final run.

## Key results

| Metric | Result |
|---|---|
| Native USB, features OFF | 6× highest tested zero-loss speed |
| Native USB, features ON | 5× requested speed passed; approximately 4.24× board processing speed |
| UART stress test, 10 ms hop | 4× highest tested zero-loss speed; natural loss at 5× |
| Surviving frame alignment | 678/678 frames matched exactly in the lossy UART speed tests |
| Final recording | 144 seconds, 4,608,000 bytes |
| Flash persistence and UART dump | Passed after power cycle; CRC `e1b87b0f` |
| Feature dataset | 7,199 continuous frames; 7,056 correctly labelled non-straddling frames |
| Classification accuracy | 77.08% on both laptop and ESP32-derived features; classifier runs on laptop |

## Arduino IDE settings (Tools)

**ESP32S3 Dev Module** · USB CDC On Boot: **Enabled** · CPU: **240 MHz** · Flash: **16 MB** · PSRAM: **OPI PSRAM** · Partition Scheme: **Custom** · Flash Mode: **QIO 80 MHz** · Upload Speed: **921600**.

See the Arduino settings document for the complete configuration.

## Running it

Install dependencies and place the course-provided `speech_pool.npz` next to `team_audio.py` if not already present.

```bash
pip install numpy scipy pyserial matplotlib scikit-learn
python -m serial.tools.list_ports -v
python Final_Integrated_Test/final_integrated_test.py
```

The integrated test streams all 144 clips over native USB (COM12 in our setup), extracts features and saves the recording to flash. After SAVE succeeds, unplug both USB cables, reconnect, check the UART port and run:

```bash
python Mission_2/mission2_verify.py
```

The UART dump uses COM11 at 921600 baud in our setup. Update port numbers if necessary. The full dump must match 4,608,000 bytes and CRC `e1b87b0f`. An earlier incomplete native USB dump remains unexplained; UART retrieval was verified successfully.

## Code by mission

| Folder | What it does |
|---|---|
| [`Mission_1/`](Mission_1/) | UART and USB bandwidth, packet-size tests, real-time verification and throughput plots |
| [`Mission_2/`](Mission_2/) | Sampling, aliasing, quantisation, SQNR, memory and flash verification |
| [`Mission_3/`](Mission_3/) | Log-Mel/MFCC extraction, FFT optimisation and computation benchmarks |
| [`Mission_4/`](Mission_4/) | Packet loss, UART stress tests, frame alignment and labelled dataset generation |
| [`Mission_5/`](Mission_5/) | Laptop-vs-board feature comparison, alternative audio configurations and nearest-centroid classification |
| [`Final_Integrated_Test/`](Final_Integrated_Test/) | Complete streaming, feature extraction, SAVE and flash rehearsal logs |

New verification scripts, raw logs, CSV/JSONL results and graphs are included alongside the mission code. The dataset uses synthetic voices and simulated room noise streamed from the laptop, rather than a physical microphone. LLM assistance, generated-code usage and retrospective predictions are disclosed in the report.
