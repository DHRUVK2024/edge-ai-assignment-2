# Team Reflection – Team 08 (Twelve Labs)

## Assignment 2 – The Doorbell's Ears

## Team Members

- Aarush Luthra
- Dhruv Kumar
- Abhinav Vats
- Manas Singh Rajput

## Role Rotation

| Mission   | Builder | Measurer | Skeptic | Scribe |
|-----------|---------|----------|---------|--------|
| Mission 1 | Dhruv   | Aarush   | Abhinav | Manas  |
| Mission 2 | Aarush  | Abhinav  | Manas   | Dhruv  |
| Mission 3 | Abhinav | Manas    | Dhruv   | Aarush |
| Mission 4 | Manas   | Dhruv    | Aarush  | Abhinav|
| Mission 5 | Dhruv   | Abhinav  | Aarush  | Manas  |

## Key Learnings

- **Mission 1:** Understood UART and native USB communication,
  bandwidth limitations, packet overhead and real-time streaming.

- **Mission 2:** Understood sampling, anti-aliasing, quantisation,
  scaling, PSRAM allocation and persistent flash storage.

- **Mission 3:** Learned how replacing the DFT with an optimised
  FFT enables efficient real-time feature extraction.

- **Mission 4:** Understood packet-loss detection, CRC verification,
  feature loss accounting and accurate dataset labelling.

- **Mission 5:** Learned how quantisation, aliasing and computational
  differences affect domain shift and classification accuracy.

## Challenges and Unexpected Results

- Communication errors during high-speed USB streaming.
- Insufficient flash capacity with the initial partition scheme.
- High computational cost of the original DFT implementation.
- Feature loss caused by overlapping windows during packet loss.
- Natural UART packet-loss threshold was not observed despite
  additional stress testing.

## LLM Assistance

ChatGPT was used for conceptual explanations, code drafting,
debugging, experimental analysis and documentation.

The implementation and conclusions were verified using hardware
measurements, recorded outputs and experimental comparisons.

Detailed retrospective LLM logs are included in the individual
mission records.

## Overall Reflection

This assignment helped us understand the practical challenges
of implementing audio-processing systems on resource-constrained
edge devices.

We learned the importance of communication reliability, memory
management, numerical precision and computational efficiency.

The final integrated hardware test demonstrated successful
audio streaming, real-time feature extraction, labelled dataset
generation and persistent storage.