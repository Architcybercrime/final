# Keyword spotting vs "say anything and it types it"

The system is **keyword spotting (KWS)**: a small CNN picks one of 10 classes from a 1 s window. It
cannot transcribe free speech, and no tuning of this model will make it do so.

If you want arbitrary offline transcription ("start the conveyor at speed four"):

| Option | Runs where | Realistic on ESP32? |
|---|---|---|
| Whisper tiny/base, Vosk, Silero, wav2vec2 (offline, open-source) | laptop / Raspberry Pi 4 | **No.** Smallest useful models are tens of MB and need hundreds of MB RAM; ESP32 has ~320 KB usable RAM |
| Vosk small English model (~40 MB) | laptop / Pi 4 | No, but fine on the laptop side of this project |
| Picovoice Rhino (speech-to-intent) / Porcupine | MCU-class, licensed | Possible on some boards; commercial licence, not part of this repo |
| Larger KWS vocabulary (e.g. numbers 1-5 for speed) | ESP32 or laptop | Yes - it is just more classes plus more data |

Practical path if the mentor asks: keep KWS as the **safety-gated** command path, and optionally add a
laptop-side offline ASR (e.g. Vosk) that only *proposes* text; its output would still have to be mapped to
the same eight commands and pass the same FSM (wake, confidence, confirm, interlock). Nothing is sent to
a cloud service anywhere in this project, and none was added.
