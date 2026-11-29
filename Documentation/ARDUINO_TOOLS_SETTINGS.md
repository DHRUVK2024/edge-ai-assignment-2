# Arduino Tools Settings – Team 08 (Twelve Labs)

## Assignment 2 – The Doorbell's Ears

## Development Environment

- Arduino IDE Version: 2.3.10
- Microcontroller: ESP32-S3
- Firmware: doorbell_board_starter
- Communication Port used during testing: COM12

## Arduino IDE Tools Configuration

| Setting | Selected Value |
|---|---|
| USB CDC On Boot | Enabled |
| CPU Frequency | 240MHz (WiFi) |
| Core Debug Level | None |
| USB DFU On Boot | Disabled |
| Erase All Flash Before Sketch Upload | Disabled |
| Events Run On | Core 1 |
| Flash Mode | QIO 80MHz |
| Flash Size | 16MB (128Mb) |
| JTAG Adapter | Disabled |
| Arduino Runs On | Core 1 |
| USB Firmware MSC On Boot | Disabled |
| Partition Scheme | Custom |
| PSRAM | OPI PSRAM |
| Upload Mode | UART0 / Hardware CDC |
| Upload Speed | 921600 |

## Configuration Justification

- **16MB Flash:** Provides sufficient flash storage for
  firmware and persistent audio recordings.

- **OPI PSRAM:** Provides external memory for buffering
  incoming audio samples during real-time streaming.

- **Custom Partition Scheme:** Allows flash memory to be
  allocated according to firmware and LittleFS requirements.

- **USB CDC On Boot Enabled:** Enables native USB serial
  communication with the host computer.

- **240MHz CPU Frequency:** Supports real-time FFT and
  log-Mel feature extraction.

- **Erase All Flash Disabled:** Prevents unnecessary full
  flash erasure during firmware uploads.

- **921600 Upload Speed:** Enables faster firmware uploads.

## Configuration Screenshot

![Arduino Tools Settings](arduino_tools_settings.png)