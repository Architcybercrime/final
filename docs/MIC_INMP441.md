# INMP441 microphone path (ESP32 -> laptop)

```
INMP441 --I2S--> ESP32 (DC-block, int16) --USB serial 921600--> laptop
laptop: FrameParser -> same features.prepare -> same DS-CNN -> same IntentFSM -> RUN/STOP back to ESP32
```
Recognition still runs on the laptop. The ESP32 only digitises and forwards audio, so the
model, thresholds, voting, CONFIRM handshake, interlock and E-stop are unchanged. Audio can
never actuate anything by itself.

## Wiring (adapter unplugged)
| INMP441 | ESP32 |
|---|---|
| VDD | 3V3 (never 5V) |
| GND | GND rail |
| SCK | D26 |
| WS | D25 |
| SD | D34 |
| L/R | GND rail (left slot) |

## Protocol
Binary frame mixed with the text lines: `A5 5A | seq | n | n x int16 LE | xor`, n = 128 (8 ms), 125 frames/s.
`MIC 1` / `MIC 0` switch it. Off at boot; stops itself after 3 s without any host line.
Bad checksum -> frame dropped. `seq` gaps -> counted as lost audio (`mic_check.py` prints it).
Baud is 921600 (115200 cannot carry 256 kbit/s of audio). Arduino Serial Monitor must use 921600 too.

## Commands
| Goal | Command |
|---|---|
| First test (no model) | `python tools\mic_check.py --port COM3` |
| Demo with INMP441 | `python demo\live_demo_hw.py --port COM3 --mic esp32 --device 1 --threshold 0.55 --votes 2` |
| Record training data through the INMP441 | `python tools\record_dataset.py --speaker archit --source esp32 --port COM3` |

## Why record again
The model was trained on the laptop mic. The INMP441 has a different frequency response and
level, so train on clips recorded with it (and keep the same mic for the demo). Until then
accuracy through the INMP441 is UNMEASURED.

## Tuning
`MIC_SHIFT` (edge_actuator.ino and config.h `INMP441_SHIFT`, both 11): raise to 12-13 if
`mic_check.py` reports clipping; lower to 10 if speech peak stays under 0.05.
