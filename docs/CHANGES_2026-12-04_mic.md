# 4 Dec 2026 - INMP441 microphone path
New: src/esp32_audio.py, tools/mic_check.py, docs/MIC_INMP441.md, tests/test_esp32_audio.py.
Changed: firmware/edge_actuator.ino (USE_MIC, MIC 0/1, 921600 baud; motor/safety code untouched),
firmware/config.h (baud), src/hw_bridge.py (frame parser, audio queue, mic()), demo/live_demo.py
(Listener source=), demo/live_demo_hw.py (--mic esp32), tools/record_dataset.py (--source esp32).
Verified here: 66 unit tests incl. byte-by-byte parsing, corruption, loss counting and a simulated
stream with random read sizes. NOT verified here: the firmware compile (no Arduino toolchain in
the sandbox) and anything on real hardware.
