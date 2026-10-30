# Software pipeline — run order

All steps run on a laptop. No hardware required.

## 0. Environment (once)

```powershell
cd "D:\AI Speech-Guided Edge Voice Assistant for Machine Operation"
.\.venv\Scripts\Activate.ps1
pip install tensorflow librosa soundfile sounddevice matplotlib tqdm
```

## 1. Verify the safety logic (works right now, no data needed)

```powershell
python tools\test_fsm.py
python -m unittest discover -s tests -v
```
Expect all safety and feature-parity checks to pass.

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
random clip split.

## 3. Legacy offline augmentation (optional)

```powershell
python tools\augment.py --per-clip 8
```

This writes `data/augmented` for legacy use. The speaker-disjoint trainer
intentionally reads source recordings from `data/raw` only, to prevent
augmented copies leaking across partitions.

## 4. Train

```powershell
python tools\train_model.py
```
Outputs: `models/kws_model.keras`, `confusion_matrix.png`, `training_curve.png`,
`report.json` with held-out accuracy.

## 5. Live demo

```powershell
python demo\live_demo.py
```
Keys: `E` e-stop, `G` guard door, `R` reset, `Q` quit.
`--dump DIR` saves one-second windows; `--gain` applies optional input gain.
Without a microphone, replay real WAVs through the same Listener/model/FSM
path:

```powershell
python tools\replay_live.py data\raw\hey_machina\nalin_001.wav data\raw\start\nalin_001.wav
```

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
| `tools/test_fsm.py` | 31 safety tests, no hardware |
| `tools/record_dataset.py` | Dataset collection |
| `tools/record_live.py` | Live-path 16 kHz microphone recordings |
| `tools/replay_live.py` | Replay recordings through the Listener pipeline |
| `tests/test_feature_parity.py` | Training/live shared feature parity |
| `tools/augment.py` | Noise mixing and perturbation |
| `tools/train_model.py` | Speaker-disjoint training + confusion matrix |
| `tools/evaluate.py` | DET curve, FAR/hour, latency |
| `demo/live_demo.py` | Full system on a laptop |
