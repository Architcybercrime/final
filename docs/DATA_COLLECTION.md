# Data collection procedure (what is needed before accuracy can be measured)

**Why:** the repo currently has one speaker. With one speaker there is no honest speaker-independent test,
so `train_model.py` refuses to produce one. A measured number needs >= 3 speakers (1 train-only is not
enough: need train, validation and test voices). Target from `00-scope.md`: 8-10.

## Minimum that makes the numbers meaningful

| Item | Minimum | Better |
|---|---|---|
| Speakers (different people) | 3 (train / val / test) | 6-10 |
| Per speaker, per word (10 classes below) | 25 clips | 40 |
| `hey_machina` and `halt` (weakest today) | 40 per speaker | 60 |
| `_unknown` per speaker | 60 clips: other words, sentences, near-words | 100 |
| `_noise` recordings | 3 x 60 s (room, fan/motor running, talking nearby) | 5 x 180 s |

Classes: `hey_machina start halt pause resume faster slower confirm cancel _unknown` (+ `_noise` -> `_silence`).

## Rules that keep the result honest

1. **Same microphone and distance as the demo** (laptop mic at the normal operating position, plus a few at ~1 m).
2. One speaker id per person, used for **every** clip of that person (`--speaker ravi`). Never reuse an id.
3. Do not record the same utterance twice and save both. Vary speed, loudness, tone; say each word on its own.
4. `_unknown` must include **near-words** that cause trouble: *stop, stat, hold, hello, machine, hey, pass, pose,
   resume's cousins "assume", "presume", "faster"/"fast", "slow", "confirmed", "cancel it"*, and normal chatter.
5. Record noise with the machine/fan actually running; keep it as `_noise` (long recordings, cut automatically).
6. Never copy/duplicate clips to "increase" counts. Augmentation is done by the trainer on the train split only.
7. Keep a speaker who is *never* used for tuning as the test voice. Do not re-split after seeing the test score.

## Commands (PowerShell)

```powershell
python tools\record_live.py --speaker ravi --label hey_machina --count 40
python tools\record_live.py --speaker ravi --label halt --count 40
# ... start pause resume faster slower confirm cancel, then:
python tools\record_live.py --speaker ravi --label _unknown --count 60
python tools\record_live.py --speaker ravi --label _noise --count 1 --seconds 180
python tools\train_model.py --dry-run     # check the split tables first
python tools\train_model.py
```
(`record_dataset.py` works too; `record_live.py` uses the exact live capture path.)

## After training

Open `models\report.json`: look at `speaker_independent` (must be `true`), `per_class`, and
`threshold_sweep` (false accepts and wrong-command accepts at your demo threshold). Quote **those**
numbers, with the number of test clips, not the project targets.
