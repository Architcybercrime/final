# Software Implementation Report

## AI Speech-Guided Edge Voice Assistant for Machine Operation

**Project:** Offline voice control of an industrial-style motor system  
**Document type:** Complete software component report  
**Primary platform:** Laptop development/software prototype and ESP32-S3 deployment target  
**Project status:** Software prototype and safety-state implementation complete; full ESP32 and hardware validation pending

---

## 1. Executive Summary

This project develops an offline voice-controlled assistant for machine operation. The software listens for the wake word **“Hey Machina”**, recognizes a small set of predefined commands, applies multiple safety rules, and then instructs the motor-control layer.

The implemented system is intentionally not a general speech-recognition system. It uses keyword spotting with a fixed vocabulary, which keeps the model small, fast, predictable, and suitable for an edge device.

The software has the following major parts:

1. Dataset recording and augmentation.
2. Shared audio feature extraction.
3. Speaker-disjoint model training.
4. Live microphone processing.
5. A safety state machine.
6. Machine-state simulation and an audit log.
7. Model and safety evaluation tools.
8. ESP32-S3 configuration for future firmware deployment.

The voice interface is treated only as a convenience input. Physical E-stop and guard-door safety remain independent, fail-safe mechanisms.

---

## 2. Objectives

### 2.1 Primary objectives

- Recognize a fixed set of spoken keywords without internet access.
- Identify the wake word and distinguish it from commands, unknown speech, and silence.
- Prevent commands from acting unless the required wake and confirmation sequence has been completed.
- Stop or prevent motion when the emergency stop or guard interlock is active.
- Run with low latency on a laptop for demonstration and on ESP32-S3 for deployment.
- Produce measurable results for accuracy, false accepts, and inference latency.

### 2.2 System boundaries

| Included | Excluded |
|---|---|
| Offline keyword spotting | Cloud-based speech recognition |
| One wake word and eight commands | Free-form natural-language understanding |
| One motor system | Multi-machine control |
| Simulated relay, PWM, and safety outputs | Certified industrial safety implementation |
| Speaker-disjoint model evaluation | Final on-factory-floor validation |
| ESP32-S3 pin and timing configuration | A completed production firmware in this repository |

---

## 3. Frozen Vocabulary

The vocabulary is deliberately fixed. Changing a label or adding a command requires dataset updates and model retraining.

### 3.1 Wake word

| Label | Spoken phrase | Purpose |
|---|---|---|
| `hey_machina` | “Hey Machina” | Opens the short command-listening window |

“Hey Machina” was selected because it is longer and less likely to occur accidentally in normal speech than very short one- or two-syllable wake words.

### 3.2 Command vocabulary

| Label | Spoken keyword | Software action | Confirmation |
|---|---|---|---|
| `start` | START | Start motor at the current speed | Required |
| `halt` | HALT | Stop motor and clear saved state | Not required |
| `pause` | PAUSE | Stop motor and retain speed | Not required |
| `resume` | RESUME | Restart motor at retained speed | Required |
| `faster` | FASTER | Increase speed by one step | Not required |
| `slower` | SLOWER | Decrease speed by one step | Not required |
| `confirm` | CONFIRM | Approve a pending motion command | Control word |
| `cancel` | CANCEL | Cancel a pending motion command | Control word |

### 3.3 Negative classes

| Label | Meaning |
|---|---|
| `_unknown` | Speech that is not one of the valid commands |
| `_silence` | Ambient silence or low-speech activity |

The negative classes are essential. If they were absent, the classifier would always assign even meaningless or background audio to a command.

---

## 4. System Architecture

```text
Microphone
    |
    v
16 kHz audio capture
    |
    v
One-second rolling audio window
    |
    v
Shared MFCC feature extractor
    |
    v
TensorFlow Keras keyword classifier
    |
    v
Posterior smoothing and confidence threshold
    |
    v
Intent safety finite-state machine
    |
    v
Simulated or physical machine output
    |
    v
Relay / PWM / feedback / audit log
```

There are two execution environments:

- **Development environment:** Python, TensorFlow, laptop microphone, graphical live demo.
- **Target environment:** ESP32-S3, I2S microphones, INMP441, relays, L298N motor driver, OLED, and hardwired safety inputs.

The laptop implementation provides a testable version of the intended edge behavior before physical hardware is available.

---

## 5. Data Collection Software

## 5.1 Legacy interactive recorder

`tools/record_dataset.py` records 16 kHz, mono WAV clips using the laptop microphone.

Features include:

- Required speaker ID.
- Configurable repetitions.
- 30 repetitions for the wake word by default.
- 20 repetitions for each command by default.
- `_unknown` phrases with near-rhymes and unrelated speech.
- Peak detection for clips that are too quiet or clipped.
- Separate ambient-noise recording.
- Automatic speaker-and-index filenames such as `nalin_001.wav`.

The recorder uses a 1.2-second capture for speech. It suggests testing:

- Different speakers.
- Different accents and genders.
- Different distances.
- Slow and fast speech.
- Quiet speech.
- Fans, traffic, TV, keyboard, and room chatter.

## 5.2 Live-path recorder

`tools/record_live.py` records microphone audio using the same 100 ms stride and 16 kHz conventions used by the live system.

It supports:

- A chosen label.
- A chosen speaker ID.
- A configurable recording count.
- 16 kHz capture when available.
- Automatic resampling when a laptop device only supports another input rate.
- Commands, `_unknown`, and `_noise`.
- Warnings for audio with too low a peak level.

Representative recording should include 0.3 m and 1 m distances, varied pace, and realistic background noise.

## 5.3 Dataset structure

```text
data/
├── raw/
│   ├── hey_machina/
│   ├── start/
│   ├── halt/
│   ├── pause/
│   ├── resume/
│   ├── faster/
│   ├── slower/
│   ├── confirm/
│   ├── cancel/
│   ├── _unknown/
│   └── _noise/
└── augmented/
    ├── command label folders/
    └── _silence/
```

The `_noise` folder is used for environmental recordings and false-accept measurement.

---

## 6. Data Augmentation

`tools/augment.py` creates additional variants from original recordings. It is useful for limited datasets but is not a substitute for diverse real speakers.

### 6.1 Transformations

The augmentation process can apply:

- Random time shift, up to ±120 ms.
- Speed perturbation between 0.9× and 1.1×.
- Pitch shifting up to ±2 semitones.
- Noise mixing at selected signal-to-noise ratios.
- Random gain between −8 dB and +4 dB.
- Peak normalization to −3 dBFS.
- Center padding or trimming to exactly one second.

### 6.2 Noise mixing

The script loads ambient recordings from `data/raw/_noise/` and mixes them with the clean speech. Default SNR choices are 0, 5, 10, 15, and 20 dB.

The script also generates `_silence` variants from ambient noise.

### 6.3 Leakage prevention

The trainer does not read augmented copies for speaker-disjoint evaluation. It reads only `data/raw/` and divides recordings by speaker. Therefore, clean and augmented versions of the same source are never intentionally placed in different partitions.

---

## 7. Shared MFCC Feature Extraction

`src/features.py` is the central preprocessing module. Both training and live demonstration use this module to prevent training/inference mismatch.

### 7.1 Processing parameters

| Parameter | Value |
|---|---|
| Sample rate | 16 kHz |
| Clip length | 1 second |
| MFCC coefficients | 20 |
| Mel filter banks | 40 |
| FFT window | 480 samples / 30 ms |
| Hop length | 320 samples / 20 ms |
| MFCC frame count | 51 |
| Input shape | 20 × 51 × 1 |

### 7.2 Processing sequence

1. Convert samples to a mono float32 array.
2. Resample to 16 kHz if necessary.
3. Clip values to the range −1 to +1.
4. Pad short clips or trim long clips around the center.
5. Peak-normalize the waveform.
6. Compute MFCC features.
7. Standardize the feature map:

```text
normalized = (MFCC - mean) / (standard deviation + 1e-6)
```

8. Pad with zeros if fewer frames exist.
9. Trim to the fixed 20 × 51 shape.

### 7.3 Rolling buffer

The `RollingBuffer` class maintains exactly one second of audio. New microphone blocks replace the oldest samples. This rolling window lets the live system perform inference every 100 ms while retaining context for the previous one-second interval.

---

## 8. Keyword-Spotting Model

## 8.1 Architecture

`tools/train_model.py` defines a compact depthwise-separable CNN:

```text
Input: 20 × 51 × 1
    |
2D convolution
    |
Batch normalization
    |
ReLU
    |
Depthwise-separable convolution blocks
    |
Global average pooling
    |
Dropout (30%)
    |
Dense softmax output
```

The model uses:

- 32 initial convolution filters.
- 48, 64, 96 filter stages.
- Separable convolutions to reduce parameters.
- L2 regularization.
- Batch normalization.
- Global average pooling.
- Softmax classification.
- Dropout for regularization.

## 8.2 Training configuration

| Setting | Default |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Categorical cross-entropy |
| Label smoothing | 0.07 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Validation patience | 12 epochs |
| Learning-rate reduction | 0.5× after five bad epochs |

The implementation applies class weights so underrepresented or historically confused classes have more influence. `halt`, `pause`, `hey_machina`, and `start` receive an additional 1.25× weight.

## 8.3 Model outputs

Training writes:

| File | Purpose |
|---|---|
| `models/kws_model.keras` | Trained TensorFlow model |
| `models/labels.json` | Class-name list and output order |
| `models/report.json` | Accuracy and confusion matrix |
| `models/confusion_matrix.png` | Held-out-speaker confusion visualization |
| `models/training_curve.png` | Training and validation learning curves |

Previous model outputs are copied into timestamped folders under `models/archive/` before replacement.

---

## 9. Speaker-Disjoint Training and Validation

The trainer extracts the speaker ID from filenames such as `pawan_001.wav`.

It requires at least:

- One training speaker.
- One validation speaker.
- One test speaker.

With `--test-speakers N`, the trainer randomly selects N speakers for the held-out test set. It then chooses one remaining speaker for validation and assigns the remaining speakers to training.

This design ensures:

- One speaker does not appear in two partitions.
- Augmented variants cannot leak a held-out speaker into training.
- Random clip splitting is rejected.
- The held-out result reflects unseen speaker IDs.

### 9.1 Current stored result

The checked-in `models/report.json` records:

- 2,041 clips.
- Five speaker IDs.
- 40.51% held-out test accuracy.
- Training speakers: Pawan, Sahil, and Uday.
- Validation speaker: Nalin.
- Held-out test speaker: Kushagra.

Example per-class recall values include:

| Class | Recall |
|---|---|
| `_silence` | 100.0% |
| `_unknown` | 41.7% |
| `cancel` | 32.5% |
| `confirm` | 0.0% |
| `faster` | 36.8% |
| `halt` | 69.2% |
| `hey_machina` | 69.2% |
| `pause` | 75.0% |
| `resume` | 0.0% |
| `slower` | 17.5% |
| `start` | 63.2% |

These values demonstrate a useful dataset limitation, not a success at the project targets. The 95% command-accuracy target has not been met in the current report.

The cause should not be interpreted as an algorithm failure alone. It indicates that more diverse, complete, and representative data is needed. Classes with 0% recall require more recordings and stricter recording quality.

---

## 10. Live Microphone Pipeline

`demo/live_demo.py` implements the laptop live demonstration.

### 10.1 Listener thread

The listener performs:

1. Device discovery.
2. Microphone capture.
3. Support for device-specific sample rates.
4. Resampling to 16 kHz.
5. Software gain or normalization.
6. Rolling one-second window updates.
7. MFCC extraction.
8. Model inference.
9. Probability smoothing.
10. Top-three guess reporting.
11. FSM dispatch.

Default values are:

- 100 ms classification stride.
- Three-window probability averaging.
- 0.70 live confidence threshold.
- 16 kHz processing.

The live threshold may differ from the safety logic default. `IntentFSM` defaults to 0.85; the demo can pass a lower threshold such as 0.70 for easier interactive testing.

### 10.2 TensorFlow optimization

The live demo uses `tf.function` to trace and reuse the model call instead of repeatedly invoking Python-level `model.predict()`. It also warms up the model before starting.

The audio queue is drained before classification so delayed audio from the microphone backlog is not processed.

### 10.3 Audio normalization options

The command line supports:

| Option | Function |
|---|---|
| `--gain 2.0` | Apply software gain |
| `--norm peak` | Peak-normalize each window |
| `--norm rms` | RMS-normalize each window |
| `--norm none` | No extra normalization |
| `--threshold` | Set the smoothed confidence threshold |
| `--stride-ms` | Set classifier hop time |
| `--smooth N` | Set probability-smoothing window length |
| `--dump DIR` | Save reaction windows as WAV files |

The selected normalization method must match the dataset scaling strategy to avoid changing the feature distribution.

### 10.4 Replay mode

`tools/replay_live.py` sends real WAV recordings through the same listener logic and FSM.

This allows testing with:

- No live microphone.
- Reproducible recordings.
- Auditable JSON output.
- Sequence testing of wake, command, confirmation, and cancellation.

---

## 11. Safety Intent Finite-State Machine

`src/intent_fsm.py` separates voice recognition from safety decisions. This is intentional: even if the machine-learning model makes a mistake, it should not be able to directly energize a relay.

## 11.1 States

| State | Meaning |
|---|---|
| `IDLE` | No command window active |
| `LISTENING` | Wake word heard; command window open for 3 seconds |
| `AWAIT_CONFIRM` | A motion command is waiting for confirmation |
| `COOLDOWN` | Too many rejects; repeated input temporarily disabled |
| `LOCKOUT` | E-stop tripped or an unsafe condition active |

## 11.2 Seven defense layers

### Layer 1: Wake-word gate

Normal commands have no effect in `IDLE`. The sequence must begin with `hey_machina`.

### Layer 2: Confidence threshold

Predictions below the configured confidence threshold are ignored.

The FSM default is 0.85. The live demo default is 0.70 but can be changed explicitly.

### Layer 3: N-of-M voting

The default rule requires:

- At least 2 matching predictions among the last 5 windows.

The ESP32 configuration targets 3 matching predictions among 5 windows.

### Layer 4: Motion confirmation

`start` and `resume` enter `AWAIT_CONFIRM`.

They require a separate `confirm` utterance within three seconds. Saying `cancel` or providing another command rejects the pending action.

### Layer 5: Guard interlock

`start`, `resume`, and `faster` are blocked while the guard door is open.

The interlock is rechecked at the final confirmation step. Opening the door during a running state also stops the motor.

### Layer 6: Refractory period

After accepted actuation, input is ignored for one second. This reduces repeated or duplicate command triggers.

### Layer 7: Anti-babble cooldown

Three consecutive rejects enter a ten-second cooldown. This prevents repeated false detections from acting as a continuous input stream.

## 11.3 E-stop behavior

The E-stop is authoritative.

When tripped:

- Motor output is set OFF.
- Relay enable is cleared.
- Pending confirmation is discarded.
- Vote history is cleared.
- The FSM enters `LOCKOUT`.
- Further wake words and commands are ignored.

Reset only works after the E-stop condition is released.

---

## 12. Machine Behavior

The `Machine` model mirrors hardware outputs:

| Property | Meaning |
|---|---|
| `motor_on` | Logical motor state |
| `speed` | Speed level from 1 to 5 |
| `paused_speed` | Speed remembered during PAUSE |
| `relay_enable` | Relay enable output |
| `relay_direction` | Direction output |

### 12.1 Speed duty cycle

| Speed | PWM duty |
|---|---|
| 1 | 90 |
| 2 | 130 |
| 3 | 165 |
| 4 | 205 |
| 5 | 255 |

The implementation limits the speed to the range 1–5.

### 12.2 Command effects

| Command | Effect |
|---|---|
| START | Enters confirmation; motor starts only after CONFIRM |
| HALT | Motor OFF; saved state cleared |
| PAUSE | Motor OFF; current speed retained |
| RESUME | Restores retained speed after confirmation |
| FASTER | Increment speed unless already maximum |
| SLOWER | Decrement speed unless already minimum |
| CONFIRM | Approves motion only if a command is pending |
| CANCEL | Discards pending action |

---

## 13. Live User Interface

The Tkinter demo provides:

- Current FSM state.
- OLED-like prompt text.
- Raw top-three model predictions.
- Smoothed confidence.
- Confidence threshold marker.
- Microphone level.
- Motor animation.
- Relay state.
- Speed and PWM duty.
- E-stop and guard-door indicators.
- Acceptance/rejection audit log.
- Inference p95 time.
- Audio-block drop count.
- Process uptime.

Keyboard controls:

| Key | Action |
|---|---|
| E | Toggle E-stop |
| G | Toggle guard-door interlock |
| R | Reset lockout |
| Q | Quit demo |

The demo writes events to `models/demo_audit_log.json` when closed.

---

## 14. Audit and Event Logging

Every emitted safety event contains:

- Timestamp.
- FSM state.
- Event kind.
- Label.
- Confidence.
- Outcome.
- Human-readable message.

The event kinds include:

- `accepted`
- `rejected`
- `prompt`
- `safety`
- `state`
- `ignored`

The audit trail supports checking:

- Which command was heard.
- Whether it passed confidence and voting rules.
- Whether an interlock blocked it.
- Whether confirmation happened.
- Whether E-stop or reset changed the state.

---

## 15. Model Evaluation

`tools/evaluate.py` evaluates the detection trade-off instead of using accuracy alone.

### 15.1 Positive evaluation

For command clips from the held-out speaker set, the tool:

- Loads the trained model.
- Measures top-1 accuracy.
- Measures confidence for correct predictions.
- Records inference time per clip.

### 15.2 Negative evaluation

For `_noise` recordings, the tool:

- Loads 16 kHz ambient audio.
- Uses one-second windows.
- Uses 250 ms stride.
- Runs the model.
- Counts command or wake predictions as false accepts.
- Calculates false accepts per hour.

### 15.3 Outputs

The evaluation tool generates:

- `models/det_curve.png`
- `models/threshold_table.md`
- `models/evaluation.json`

It sweeps thresholds from 0.50 to 0.975 in 0.025 increments.

The operating-point target is:

```text
False accepts per hour < 0.5
```

Within that constraint, the script selects the threshold with the lowest false-reject rate.

### 15.4 Current evaluation status

No `evaluation.json`, `threshold_table.md`, or `det_curve.png` is currently checked into `models/`. Therefore, a final false-accept-per-hour and latency validation is not yet present.

The project target is 0.5 false accepts per hour or less, but this requires several minutes or preferably several hours of real, representative noise and background speech.

---

## 16. ESP32-S3 Deployment Configuration

`firmware/edge_voice_assistant/config.h` contains the target pin map and runtime constants.

### 16.1 Target board

- ESP32-S3-DevKitC-1.
- 16 MB flash.
- 8 MB PSRAM.
- N16R8 board configuration.

### 16.2 Audio interface

Two INMP441 microphones share a stereo I2S bus:

| Function | GPIO |
|---|---|
| I2S BCLK | 4 |
| I2S LRCL | 5 |
| I2S DOUT | 6 |

The target settings are:

- 16 kHz sample rate.
- 32-bit I2S slots.
- Two channels, averaged by software.
- 1-second model window.
- 250 ms inference stride.
- Three-second ring-buffer length.

The data-shift setting for INMP441 samples is 11, based on the 24-bit left-aligned data represented in a 32-bit slot.

### 16.3 Motor outputs

| Output | GPIO |
|---|---|
| Relay 1 motor enable | 10 |
| Relay 2 direction | 11 |
| Spare relay 3 | 12 |
| Spare relay 4 | 13 |
| Motor IN1 | 16 |
| Motor IN2 | 17 |
| Motor PWM ENA | 18 |

PWM configuration:

- 1 kHz frequency.
- 8-bit resolution.
- 0–255 duty range.

### 16.4 Feedback

| Output | GPIO |
|---|---|
| Buzzer | 14 |
| Green ready LED | 21 |
| Blue listening LED | 1 |
| Red fault LED | 2 |
| OLED SDA | 8 |
| OLED SCL | 9 |

### 16.5 Safety inputs

| Input | GPIO | Safe state |
|---|---|---|
| E-stop | 15 | LOW with normally-closed circuit intact |
| Guard interlock | 7 | LOW when guard circuit is intact |
| Reset button | 3 | Manual reset |

All safety inputs use pull-up logic. A broken normally-closed circuit reads HIGH and is considered tripped.

### 16.6 Firmware timing

| Rule | Target |
|---|---|
| Confidence threshold | 0.85 |
| Voting | 3 of last 5 windows |
| Command window | 3 seconds |
| Confirmation timeout | 3 seconds |
| Refractory period | 1 second |
| Maximum rejects | 3 |
| Cooldown | 10 seconds |
| Watchdog | 5 seconds |

### 16.7 Deployment limitation

The repository currently contains configuration for ESP32-S3, but not a complete `.ino` or C/C++ firmware source that performs I2S capture and on-device inference. Full edge deployment is therefore pending.

---

## 17. Safety Model

## 17.1 Safety hierarchy

The following priority applies:

1. Hardwired E-stop.
2. Guard interlock.
3. Firmware watchdog and fail-safe state.
4. Confirmation FSM.
5. Confidence and voting.
6. Wake-word gate.

The fail-safe state is motor OFF.

## 17.2 Assumed safe behavior

- Power loss turns motor outputs off.
- E-stop forces LOCKOUT.
- A watch-dog reset should leave outputs disabled.
- Opening the guard stops motion.
- Voice commands cannot bypass confirmation.
- Malformed or unknown output labels are not dispatched.

## 17.3 Certification boundary

This project is a software prototype and is not presented as:

- ISO 13849-compliant.
- SIL-rated.
- An independent safety-rated control system.
- A replacement for a physical emergency stop.

Any real industrial implementation requires hardware relays, independent safety circuits, risk assessment, and appropriate certification.

---

## 18. Software Testing

## 18.1 FSM test suite

`tools/test_fsm.py` runs 34 safety tests without audio or hardware.

The verified coverage includes:

- Wake gate.
- Confidence threshold.
- N-of-M voting.
- Confirmation and timeout.
- Cancel behavior.
- Interlock.
- Refractory period.
- Anti-babble cooldown.
- E-stop.
- Manual reset.
- Speed limits.
- Pause/resume.
- Audit events.

The latest run produced:

```text
34 passed, 0 failed
```

This verifies the Python state-machine behavior, not the physical relay or firmware behavior.

## 18.2 Feature-parity tests

`tests/test_feature_parity.py` checks:

- One training WAV produces the same feature tensor as a live rolling buffer.
- Peak normalization gives the same features under different gain levels.

These tests require `librosa`, `numpy`, and the current dataset. In the current environment, the test runner could not execute because `librosa` was not installed.

## 18.3 Verification commands

```powershell
python tools\test_fsm.py
python -m unittest discover -s tests -v
```

The intended environment setup is:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install tensorflow librosa soundfile sounddevice matplotlib tqdm numpy scipy
```

---

## 19. Installation and Execution

## 19.1 Dataset recording

```powershell
python tools\record_dataset.py --speaker <speaker_id>
python tools\record_dataset.py --speaker <speaker_id> --noise
```

## 19.2 Live-style recording

```powershell
python tools\record_live.py --speaker <speaker_id> --label hey_machina --count 40
python tools\record_live.py --speaker <speaker_id> --label start --count 40
python tools\record_live.py --speaker <speaker_id> --label _unknown --count 40
python tools\record_live.py --speaker <speaker_id> --label _noise --seconds 180
```

## 19.3 Augmentation

```powershell
python tools\augment.py --per-clip 8
```

## 19.4 Training

```powershell
python tools\train_model.py --epochs 50 --batch 32 --test-speakers 1 --seed 42
```

## 19.5 Live demonstration

```powershell
python demo\live_demo.py
python demo\live_demo.py --threshold 0.70 --gain 1.5
python demo\live_demo.py --list-devices
python demo\live_demo.py --device 2 --dump demo_clips
```

## 19.6 Replay test

```powershell
python tools\replay_live.py data\raw\hey_machina\nalin_001.wav data\raw\start\nalin_001.wav
```

## 19.7 Evaluation

```powershell
python tools\evaluate.py
```

---

## 20. Success Criteria

| Criterion | Target | Current evidence |
|---|---|---|
| Wake recall at 75 dBA | >95% | Not yet measured |
| Wake recall at 90 dBA | >85% | Not yet measured |
| Held-out command accuracy | >95% | 40.51% in checked-in report |
| False accepts | <0.5/hour | Not yet measured |
| Inference p95 end-to-end | <500 ms | No final hardware/laptop soak result |
| Unsafe confirm-free motion | 0 | FSM tests passed 34/34 |
| Continuous uptime | 72 hours | Not yet measured |

The software currently demonstrates safety logic and data/training infrastructure, but it does not yet meet the full stated recognition and performance targets.

---

## 21. Known Current Limitations

1. **Limited held-out accuracy:** The stored test accuracy is 40.51%.
2. **Incomplete speaker diversity:** The report is based on five listed speakers.
3. **Unknown and confirmation recall is weak:** `_unknown`, `confirm`, and `resume` require substantially more and more representative samples.
4. **No final false-accept result:** Evaluation artifacts are not currently checked in.
5. **No ESP32 firmware source:** Only target pin and timing configuration is present.
6. **No deployed physical latency test:** Laptop inference time is not an ESP32 guarantee.
7. **No 72-hour uptime test:** Long-duration reliability is not demonstrated.
8. **No field noise validation:** Noise data must represent real fans, machines, rooms, and speech.
9. **No independent hardware safety certification:** Voice control is not a replacement for hardwired industrial safety.

---

## 22. Required Improvements

### 22.1 Dataset

- Record at least ten genuinely distinct speakers.
- Balance every command, unknown phrase, and noise class.
- Include each command repeatedly in realistic noise.
- Use 0.3 m and 1 m microphone distances.
- Include quiet, normal, fast, and accented speech.
- Record several minutes or hours of representative background noise.
- Keep a separate unseen-speaker test set.

### 22.2 Training

- Retrain after adding sufficient real clips.
- Report per-speaker results.
- Report confidence and false-accept curves.
- Compare the CNN with quantized alternatives.
- Do not rely on augmentation alone.

### 22.3 Live system

- Continue periodic true-overlap testing.
- Tune smoothing and confidence with measured data.
- Save misclassified windows.
- Add model-version and dataset-version metadata.
- Persist complete live audit events.

### 22.4 Firmware

- Add complete ESP32-S3 I2S capture code.
- Deploy the model using TFLite or Edge Impulse runtime.
- Port the feature extraction exactly.
- Port the FSM and safety inputs.
- Set watchdog and fail-safe relay initialization.
- Verify relay polarity and motor direction.
- Perform brownout and power-loss testing.

### 22.5 Safety

- Independently fuse E-stop relays.
- Add diagnostic monitoring for safety inputs.
- Test broken-wire behavior.
- Integrate hardware watchdog.
- Perform end-to-end actuation testing.
- Conduct an independent risk assessment.

---

## 23. Repository File Guide

| Path | Purpose |
|---|---|
| `src/features.py` | Shared MFCC feature extraction and rolling buffer |
| `src/intent_fsm.py` | Safety state machine and command dispatch |
| `tools/record_dataset.py` | Interactive dataset recorder |
| `tools/record_live.py` | Live-path 16 kHz speaker dataset recorder |
| `tools/augment.py` | Noise and acoustic augmentation |
| `tools/train_model.py` | Speaker-disjoint Keras training |
| `tools/evaluate.py` | Accuracy, false accept, threshold, and latency evaluation |
| `tools/replay_live.py` | Replay WAV recordings through listener and FSM |
| `tools/test_fsm.py` | Safety state-machine tests |
| `demo/live_demo.py` | Laptop microphone GUI and machine simulation |
| `tests/test_feature_parity.py` | Training/live feature parity tests |
| `models/kws_model.keras` | Trained model |
| `models/labels.json` | Label and output order |
| `models/report.json` | Existing held-out training report |
| `models/confusion_matrix.png` | Existing confusion matrix |
| `models/training_curve.png` | Existing training curve |
| `firmware/edge_voice_assistant/config.h` | ESP32 pins and system constants |
| `docs/00-scope.md` | Frozen vocabulary and project scope |
| `docs/diagnosis.md` | Baseline issues and diagnosis |
| `README_SOFTWARE.md` | Quick software run order |

---

## 24. Conclusion

The software implementation provides a complete prototype pipeline from microphone input to a safe command state machine.

The most important completed components are:

- Shared MFCC preprocessing.
- Speaker-disjoint model training.
- A compact CNN keyword classifier.
- Live rolling-window microphone processing.
- Probability smoothing and confidence thresholds.
- Wake-word gating.
- Motion confirmation.
- Guard and E-stop handling.
- Bounded speed control.
- Refractory and cooldown protection.
- Audit logging.
- A laptop GUI demonstration.
- ESP32-S3 hardware configuration.

The implementation has a verified safety FSM, with 34 of 34 Python safety tests passing. However, the checked-in model currently achieves only 40.51% held-out accuracy, and false-accept, noise, final latency, uptime, and physical hardware tests remain incomplete.

The next software milestone is to collect a larger and more representative speaker-disjoint dataset, retrain, run the evaluation tool, tune the operating threshold, deploy the exact preprocessing to ESP32-S3, and complete end-to-end hardware safety testing.
