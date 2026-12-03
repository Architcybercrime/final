# Software pipeline — run order

All steps run on a laptop. No hardware required.

## 0. Environment (once)

```powershell
cd "D:\AI Speech-Guided Edge Voice Assistant for Machine Operation"
.\.venv\Scripts\Activate.ps1
pip install tensorflow librosa soundfile sounddevice pyserial matplotlib tqdm pytest
```

## 1. Verify the safety logic (works right now, no data needed)

```powershell
python tests\test_fsm.py          # the original 31 safety checks, readable output
python -m pytest tests -q          # full suite: FSM, hardware sync, config sync, splits, metrics, display
```
Expect everything to pass (feature-parity tests need librosa; they skip if it is missing).
`tests\test_config_sync.py` fails if the Python FSM, `firmware/config.h` and
`firmware/edge_actuator.ino` ever disagree on pins, duty table, vote count, thresholds or timings.

## 2. Record the dataset

```powershell
python tools\record_dataset.py --speaker archit
python tools\record_dataset.py --speaker archit --noise
```
Repeat for every speaker. Target 8–10 speakers.
Record ambient noise several times — the false-accept metric depends on it.
For live-path 16 kHz microphone recordings, use:

```powershell
python tools\record_live.py --speaker archit --label hey_machina --count 40
python tools\record_live.py --speaker archit --label start --count 40
python tools\record_live.py --speaker archit --label _unknown --count 40
python tools\record_live.py --speaker archit --label _noise --count 1 --seconds 180
```

Use the same speaker ID for all labels from one person and repeat with several
people. Capture commands at 0.3 m and 1 m, at varied speeds, with realistic
fan/TV/room noise. Record non-command phrases and other people under `_unknown`.
The trainer uses only `data/raw` originals and requires speaker-disjoint
training, validation, and test speakers; it will refuse to create a leaking
random clip split. Exactly what to record, and how many, is in
[`docs/DATA_COLLECTION.md`](docs/DATA_COLLECTION.md).

## 3. Legacy offline augmentation (optional)

```powershell
python tools\augment.py --per-clip 8
```

This writes `data/augmented` for legacy use. The speaker-disjoint trainer
intentionally reads source recordings from `data/raw` only, to prevent
augmented copies leaking across partitions.

## 4. Train

```powershell
python tools\train_model.py --dry-run     # prints split tables + leakage check, trains nothing
python tools\train_model.py               # speaker-independent (needs >= 3 speakers)
python tools\train_model.py --dev-split   # 1-2 speakers ONLY: dev check, NOT speaker-independent
```
What it does: splits by speaker first, then augments **the train split only**
(time shift + background noise, `--augment-copies 2`), cuts `_noise` recordings
into many 1 s windows assigned in contiguous blocks, and checks that no recording
or speaker sits in two splits. The previous model/report is archived first.

Outputs in `models/`: `kws_model.keras`, `labels.json`, `report.json`,
`split_manifest.json` (every file and its split, for audit), `confusion_matrix.png`,
`training_curve.png`. `report.json` holds per-command precision/recall, the confusion
matrix, false-accept / wrong-command / false-reject counts at thresholds 0.50-0.95,
and a before/after line against the previous run (flagged if not directly comparable).
`speaker_independent: false` in the report means the score is **not** an unseen-speaker result.

## 5. Live demo

```powershell
python demo\live_demo.py
python demo\live_demo.py --list-devices
python demo\live_demo.py --device 2 --threshold 0.70 --votes 3
```
Keys: `E` e-stop, `G` guard door, `R` reset (refused while E-stop is engaged), `Q` quit,
`W` push-to-talk wake (only with `--ptt`; logged as a manual wake; refused in lockout/cooldown).
Timing flags: `--votes N` (default 3 of 5, same as firmware), `--cmd-window-ms`, `--confirm-ms`.
`--dump DIR` saves one-second windows; `--gain` applies optional input gain.
Without a microphone, replay real WAVs through the same Listener/model/FSM
path:

```powershell
python tools\replay_live.py data\raw\hey_machina\nalin_001.wav data\raw\start\nalin_001.wav
```

### Reading the live display

| Line | Meaning |
|---|---|
| `Heard: START (0.93)` | model is confident about a word. **Display only.** |
| `Uncertain: START? 0.55 < 0.70 - no action` | below threshold, nothing can happen |
| `Heard: unknown sound - no action` / `Listening... (silence)` | background classes |
| `... - say "Hey Machina" first` | a command heard before the wake word is ignored |
| `Outcome: LISTENING for a command` | wake accepted, 3 s window open |
| `Outcome: WAITING FOR CONFIRMATION` | START/RESUME heard; say CONFIRM or CANCEL |
| `Outcome: ACCEPTED: ...` | the safety FSM accepted it (this is the only line that can move hardware) |
| `Outcome: REJECTED / CANCELLED / IGNORED / SAFETY` | nothing moved |

Audio capture and inference run in a background thread; the window only paints.

## 5b. Live demo with the real hardware

```powershell
python demo\live_demo_hw.py --port COM3 --votes 3 --threshold 0.70
python demo\live_demo_hw.py --port COM3 --no-voice       # keyboard-injected recognition only
```
Close the Arduino Serial Monitor first (it holds the port). Keys 1-9 inject recognition
(wake, start, confirm, halt, pause, resume, faster, slower, cancel) through the **same**
safety FSM and **same** relay/L298N path; only the microphone->model step is skipped. Say so
when you use them. Full command -> pin trace: [`docs/HARDWARE_PATH.md`](docs/HARDWARE_PATH.md).

## 6. Evaluation numbers for the report

```powershell
python tools\evaluate.py
```
Outputs: `det_curve.png`, `threshold_table.md`, `evaluation.json`.

## File map

| File | Purpose |
|---|---|
| `src/features.py` | MFCC front-end — shared by training and inference |
| `src/intent_fsm.py` | Safety state machine, seven defence layers |
| `src/splits.py` / `src/metrics.py` | leakage-free splitting, false-accept/reject metrics (pure, tested) |
| `src/display.py` | text for the Heard / Outcome panel (pure, tested; cannot actuate) |
| `src/hw_bridge.py` | laptop <-> ESP32 serial link, E-stop/guard/watchdog/link-loss handling |
| `firmware/edge_actuator.ino`, `firmware/config.h` | ESP32 DevKit V1 actuator firmware, pin/threshold reference |
| `tests/test_fsm.py` | 31 safety tests, no hardware |
| `tests/test_*.py` | pytest suite (FSM extras, hardware sync, config sync, splits, metrics, display) |
| `tests/ui_smoke.py` | headless UI check (needs tkinter + a display) |
| `demo/live_demo_hw.py` | live demo driving the real relay / L298N / motor |
| `docs/` | scope, diagnosis, hardware path, data collection, offline-ASR note |
| `tools/record_dataset.py` | Dataset collection |
| `tools/record_live.py` | Live-path 16 kHz microphone recordings |
| `tools/replay_live.py` | Replay recordings through the Listener pipeline |
| `tests/test_feature_path.py` | Training/live shared feature parity |
| `tools/augment.py` | Noise mixing and perturbation |
| `tools/train_model.py` | Speaker-disjoint training + confusion matrix |
| `tools/evaluate.py` | DET curve, FAR/hour, latency |
| `demo/live_demo.py` | Full system on a laptop |

## What this system is (and is not)

It is a **keyword spotter**: one wake word plus eight command words, with `_unknown` and
`_silence` classes so everything else can be rejected. It is not speech-to-text and cannot
transcribe arbitrary sentences. See [`docs/OFFLINE_ASR.md`](docs/OFFLINE_ASR.md) for what real
offline transcription would need and why it does not fit on the ESP32.
