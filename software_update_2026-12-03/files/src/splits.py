"""
splits.py - leakage-free dataset splitting. Pure Python/numpy (no audio, no TF).

Rules enforced here (and tested in tests/test_splits.py):
  * 'speaker' mode: every speaker lives in exactly ONE of train / validation / test.
    Refuses (InsufficientSpeakers) when there are too few speakers. This is the only
    mode whose test score may be called speaker-independent.
  * 'dev' mode: one or two speakers only. Splits whole RECORDINGS (files), stratified
    per class, so the same file is never in two splits - but the same voice IS in
    train and test, so the score is optimistic and must be labelled
    speaker_independent=False. For development/debugging only.
  * Background noise recordings are cut into non-overlapping 1 s windows and assigned
    to splits in CONTIGUOUS blocks, so neighbouring windows never straddle splits.
  * Augmentation happens after splitting, on the train split only.
"""
import random
import re

SPLITS = ('train', 'validation', 'test')


class InsufficientSpeakers(Exception):
    pass


def speaker_of(path):
    """<speaker>_<number>.wav -> speaker. Falls back to the first '_' token."""
    import os
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r'^(.+)_\d+(?:_.*)?$', stem)
    return m.group(1) if m else stem.split('_')[0]


def split_by_speaker(speakers, test_speakers=1, seed=42):
    """speakers: iterable of speaker ids (one per clip). Returns dict speaker -> split."""
    uniq = sorted(set(speakers))
    if test_speakers < 1:
        raise ValueError('test_speakers must be >= 1')
    if len(uniq) < test_speakers + 2:
        raise InsufficientSpeakers(
            f'{len(uniq)} speaker(s) found; need at least {test_speakers + 2} '
            f'(>=1 train, >=1 validation, {test_speakers} test)')
    rng = random.Random(seed)
    test = set(rng.sample(uniq, test_speakers))
    rest = [s for s in uniq if s not in test]
    val = {rng.choice(rest)}
    out = {}
    for s in uniq:
        out[s] = 'test' if s in test else 'validation' if s in val else 'train'
    return out


def split_recordings(labels, fractions=(0.70, 0.15, 0.15), seed=42):
    """DEV mode. labels: one class id per recording. Returns a split name per recording,
    stratified per class, whole recordings only. Classes with >=3 recordings get at
    least one in each split."""
    rng = random.Random(seed)
    by_class = {}
    for i, c in enumerate(labels):
        by_class.setdefault(c, []).append(i)
    out = [None] * len(labels)
    for c, idx in sorted(by_class.items(), key=lambda kv: str(kv[0])):
        rng.shuffle(idx)
        n = len(idx)
        if n >= 3:
            n_val = max(1, round(n * fractions[1]))
            n_test = max(1, round(n * fractions[2]))
        else:
            n_val = n_test = 0
        for k, i in enumerate(idx):
            out[i] = 'test' if k < n_test else 'validation' if k < n_test + n_val else 'train'
    return out


def noise_windows(n_samples, win=16000):
    """Non-overlapping [start, end) windows of exactly `win` samples."""
    return [(s, s + win) for s in range(0, n_samples - win + 1, win)]


def assign_blocks(n_windows, fractions=(0.70, 0.15, 0.15)):
    """Contiguous blocks: first block train, then validation, then test.
    Files with < 3 windows cannot be split without sharing context -> all train."""
    if n_windows < 3:
        return ['train'] * n_windows
    n_val = max(1, round(n_windows * fractions[1]))
    n_test = max(1, round(n_windows * fractions[2]))
    n_train = n_windows - n_val - n_test
    if n_train < 1:
        n_train, n_val, n_test = n_windows - 2, 1, 1
    return ['train'] * n_train + ['validation'] * n_val + ['test'] * n_test


def coverage_problems(counts, labels):
    """counts[label][split] -> int. Returns human-readable problems for any class that
    has nothing in validation or test (its metrics would be meaningless)."""
    problems = []
    for lab in labels:
        for sp in SPLITS:
            if counts.get(lab, {}).get(sp, 0) == 0:
                problems.append(f'class "{lab}" has 0 clips in {sp}')
    return problems


def verify_no_leakage(entries, speaker_mode):
    """entries: list of dicts {'file','speaker','split','label'}. Raises AssertionError
    on any recording appearing in two splits (noise windows are keyed file#start) or,
    in speaker mode, any speaker appearing in two splits."""
    seen = {}
    for e in entries:
        key = e['file']
        assert seen.setdefault(key, e['split']) == e['split'], f'recording in two splits: {key}'
    if speaker_mode:
        sp = {}
        for e in entries:
            if e.get('speaker') is None:
                continue
            assert sp.setdefault(e['speaker'], e['split']) == e['split'], \
                f'speaker in two splits: {e["speaker"]}'
    return True
