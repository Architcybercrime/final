# Live speech recognition diagnosis

This is a snapshot of the baseline inspected before the fixes in this branch.
Line references below point to that baseline implementation. The existing
model and report were not regenerated during this diagnosis.

## 1. Training/serving feature and alignment mismatch

**Partly confirmed.** At baseline, both the training loader and live listener call the same
`mfcc()` front-end (`src/features.py:36-50`, `tools/train_model.py:26-27`,
`demo/live_demo.py:39-40,80-82`), so there is not a separate MFCC formula or a
training-only normalization layer in the current code. That front-end converts
to float32, center-trims/pads to 16,000 samples, peak-normalizes to 0.7, computes
20 MFCCs over 51 frames, then standardizes each feature map
(`src/features.py:21-50`).

The inputs are nevertheless aligned differently: training loads full WAVs and
center-trims them, while the demo classifies the most recent one-second
rolling window (`tools/train_model.py:109-110`, `demo/live_demo.py:59,77-82`).
Training preferentially reads `data/augmented`, whose writer first center
trims/pads and peak-normalizes each source and variant to -3 dBFS
(`tools/augment.py:80-99,133-137`). The live path has no explicit gain or sample
rate fallback, and opens the selected device directly at 16 kHz
(`demo/live_demo.py:67-71`). Thus the same preprocessing function does not
currently guarantee the same word position/window or recording conditions.

## 2. Speaker split and augmentation leakage

**Confirmed in the baseline; the trainer now refuses this fallback.**
`train_model.py` preferred `data/augmented` and split the files
found there (`tools/train_model.py:84,89-106`). It only uses a speaker split
when the number of parsed speaker IDs exceeds `test_speakers + 1`; otherwise it
explicitly falls back to a random 20% file split. It then randomly divides the
remaining feature rows into train and validation (`tools/train_model.py:97-119`).
The augmentation writer preserves the original speaker stem in filenames and
creates clean/augmented variants (`tools/augment.py:133-137`), so sibling
variants of a recording can be distributed across those random partitions.

The current raw tree contains 452 WAVs but every speech/unknown class is tagged
`nalin`; `_noise` contains one WAV. The augmented tree contains 4,428 WAVs.
The report says there are only `nalin` and `sil` speakers, with 4,428 total
clips and 885 test examples (`models/report.json`). `sil` is the generated
silence filename prefix, not evidence of another recorded command speaker.
Therefore the existing test was not speaker-disjoint, and the report's
88.1% accuracy and its train/validation curve cannot establish performance on
unseen speakers.

## 3. Live windowing, smoothing, and backlog

**Partly confirmed.** The baseline demo stride was 250 ms, not 100 ms
(`demo/live_demo.py:42-43`). It has no probability smoothing: each window runs
`model.predict()` and sends that window's top label and probability onward
(`demo/live_demo.py:80-85`). The FSM requires two qualifying label votes among
five (`src/intent_fsm.py:48-55,227-229`), so the repository does not implement a
single-window-only gate; however, it does require individual unsmoothed
probabilities to clear the 0.85 default (`src/intent_fsm.py:48-49,221-229`).
Audio is put onto an unbounded queue and classified serially, so a slow model
can process stale audio (`demo/live_demo.py:60,64-82`). The UI consumes at most
six pending classifications per update (`demo/live_demo.py:250-261`).

## 4. Important confusable classes

**Confirmed by `models/report.json`.** The reported off-diagonal counts include
pause→halt 11, halt→pause 7, start→hey_machina 6,
hey_machina→start 5, and cancel→hey_machina 4. Reported recall is 76.8% for
pause, 80.8% for halt, 78.2% for start, and 86.1% for hey_machina. These are
already below the requested 90% target; the test's random, augmentation-mixed
split makes those estimates optimistic rather than a defensible held-out
speaker result.

## 5. Empty audit log

**Confirmed in the baseline; ignored wake attempts now emit audit entries.**
The FSM only appended audit entries when `_emit()` was called
(`src/intent_fsm.py:113-118`). `_silence` and `_unknown`, and any label below
the confidence threshold, return without emitting an event (`src/intent_fsm.py:217-224`).
After voting, an ordinary command while IDLE also returns an empty list rather
than recording that it was ignored (`src/intent_fsm.py:234-242`). Consequently
the FSM can receive many live classifications and still leave the audit log
empty when none passes the wake-word path.

## Data needed before retraining or streaming claims

The checked-in recordings do not include multiple real command speakers,
representative laptop-microphone command clips, or several minutes of varied
room/background speech and noise. A defensible train/validation/test
speaker-disjoint evaluation needs at least three genuinely distinct recorded
speakers, and more are preferable; the false-accept target also needs
speech-containing and speech-free background recordings. No synthetic
replacement data or new test metrics are used here.


---

## Addendum (software pass, 3 Dec 2026): further findings and what was done

Found while tracing the code against the built rig. None of these were measured on hardware.

| # | Finding | Status |
|---|---|---|
| 6 | `intent_fsm.Config.vote_n` had drifted to **2** (spec, firmware `config.h` and the 31 tests say 3) - a weaker safety gate; 2 of the 31 tests failed | fixed (3); `tests/test_config_sync.py` now guards it |
| 7 | Overlapping 1 s windows re-hear the word just spoken (e.g. `start`) right after the confirm prompt; the FSM counted it as "not CONFIRM" and rejected -> cooldown | fixed (echo ignored; any *other* word still rejects) |
| 8 | An ignored command-before-wake kept its votes, so one utterance produced a burst of identical audit lines | fixed (votes cleared, 1 s throttle) |
| 9 | `_noise` recordings gave one centre-cropped window per file and, because they carry a speaker-style filename, a whole noise file could land in a single split | fixed (non-overlapping windows, contiguous blocks, leakage self-check) |
| 10 | No augmentation at all in the speaker-disjoint trainer (small data stays small) | added, train split only, after splitting |
| 11 | Report lacked precision, false-accept / wrong-command / false-reject counts, split counts, before/after | added (`report.json`, `split_manifest.json`) |
| 12 | `live_demo_hw.py` still used the old `Listener(model, ...)` signature | ported to shared `load_infer()` |
| 13 | ESP32 `WDOG` event and a silent serial link were ignored by the laptop (UI said "running" while the motor was off) | fixed (`hardware_fault`, link timeout) |
| 14 | `config.h` described the abandoned ESP32-S3 plan (wrong pins, 921600 baud, stereo mics) | rewritten for the classic ESP32 rig, enforced by test |
| 15 | Peak-normalising each window (`features.normalize`) makes a very quiet room look like loud noise, which is a plausible cause of silence/unknown confusion. **Not changed**: altering it invalidates the trained model and train/live parity | open - decide after new data |
