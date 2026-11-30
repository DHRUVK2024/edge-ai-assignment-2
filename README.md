# Team 08 (Twelve Labs): The Doorbell's Ears

**AI255TBD Edge AI | Module 2 | Assignment 2** - Sensor data acquisition on the ESP32-S3-DevKitC-1 N16R8.

**Team:** Dhruv Kumar, Aarush Luthra, Abhinav Vats and Manas Singh Rajput.

The laptop simulates the doorbell microphone by streaming 144 audio clips to the ESP32-S3. The board stores the audio in PSRAM and flash, computes 40 log-Mel features in real time, and sends them back to the laptop for analysis and classification.

## The submission

| What | Where |
|---|---|
| Mission records, commitment memo, LLM log and team reflection | [`TEAM8_REPORT.pdf`](Documentation/Team_08_Final_Report.pdf) |
| Board firmware | [`doorbell_board_starter/`](doorbell_board_starter/) (`.ino`, `features.h`, `partitions.csv`) |
| Labelled dataset | [`mission4_labelled_dataset.npz`](Mission_4/mission4_labelled_dataset.npz) (7,056 x 40 features) |
| Data card | [`Data_card.md`](Data_card.md) |
| Commitment memo | [`COMMITMENT_MEMO.md`](COMMITMENT_MEMO.md) |
| Arduino settings | [`Documentation/ARDUINO_TOOLS_SETTINGS.md`](Documentation/ARDUINO_TOOLS_SETTINGS.md) |
| Integrated test | [`Final_Integrated_Test/final_integrated_test.py`](Final_Integrated_Test/final_integrated_test.py) |

## Our design in one line

16 kHz | Anti-alias filter ON | Int16 | S = 1.0 | Native USB at real-time speed | PSRAM to LittleFS | 30 ms window / 20 ms hop | FFT 512 | 40 log-Mels | 1.626 ms average computation per frame | Zero packet and feature loss in the final run.

## Key results

| Metric | Result |
|---|---|
| Native USB, features OFF (Mission 1) | 6x highest tested zero-loss speed; 7x was not tested |
| Native USB, features OFF (Mission 3) | 7x highest tested zero-loss speed; 223,167.24 B/s host sending rate |
| Native USB, features ON (Mission 3) | 5x requested speed passed; approximately 4.24x board processing speed |
| UART stress test, 10 ms hop | 4x highest tested zero-loss speed; natural loss at 5x |
| Surviving frame alignment | 678/678 frames matched exactly in the lossy UART speed tests |
| Final recording | 144 seconds, 4,608,000 bytes |
| Flash persistence and UART dump | Passed after power cycle; CRC `e1b87b0f` |
| Feature dataset | 7,199 continuous frames; 7,056 correctly labelled non-straddling frames |
| Classification accuracy | 77.08% on both laptop and ESP32-derived features; classifier runs on laptop |

### USB speed results and operating margin

The Mission 1 USB speed sweep and Mission 3 USB speed comparison were separate experimental runs.

- **Mission 1:** The highest tested zero-loss speed with features disabled was 6x. The 7x setting was not tested, and 8x failed.
- **Mission 3:** With features disabled, 7x passed and 8x failed. With features enabled, 5x passed and 6x failed.
- **Final operating configuration:** Native USB at 1x real-time speed with feature extraction and storage enabled.

The features-OFF results measure communication capacity and must not be interpreted as the operating margin of the complete feature-extraction system. With features enabled and the selected 20 ms hop, the highest successful requested speed was 5x, corresponding to approximately 4.24x real-time board processing.

Supporting experimental records:

- [Mission 1 USB and UART verification results](Mission_1/mission1_new_results_20261130_003809.csv)
- [Mission 3 speed comparison results](Mission_3/mission3_speed_comparison.csv)
- [Mission 4 UART speed and alignment results](Mission_4/mission4_uart_speed_alignment_results.csv)

## Arduino IDE settings (Tools)

**ESP32S3 Dev Module** | USB CDC On Boot: **Enabled** | CPU: **240 MHz** | Flash: **16 MB** | PSRAM: **OPI PSRAM** | Partition Scheme: **Custom** | Flash Mode: **QIO 80 MHz** | Upload Speed: **921600**.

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

### Final integrated test evidence

- [Streaming and flash SAVE log](Final_Integrated_Test/flash_rehearsal_stream_save_log.txt)
- [Power-cycle and full flash dump verification log](Final_Integrated_Test/flash_rehearsal_uart_dump_log.txt)

The final integrated run received all 7,199 expected feature frames with zero feature loss, CRC errors or sequence gaps. Average computation time was 1.626 ms, and maximum computation time was 1.837 ms. No frame exceeded the 20 ms computation budget.

The complete 4,608,000-byte recording was saved to flash in approximately 25.727 seconds and successfully retrieved after a power cycle with matching CRC.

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
