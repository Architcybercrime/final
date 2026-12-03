"""
train_model.py - train the keyword-spotting model on the collected dataset.

Run:
    python tools/train_model.py                      # speaker-independent (needs >= 3 speakers)
    python tools/train_model.py --test-speakers 2 --epochs 60
    python tools/train_model.py --dry-run            # show the split tables, train nothing
    python tools/train_model.py --dev-split          # 1-2 speakers: DEV ONLY, not speaker-independent

Reads original recordings from data/raw/<label>/*.wav (+ data/raw/_noise/*.wav)
Writes models/kws_model.keras, labels.json, report.json, split_manifest.json,
       confusion_matrix.png, training_curve.png   (previous outputs are archived first)

Honesty rules baked in:
  * split FIRST (by speaker), augment AFTER, on the train split only
  * refuses to train with too few speakers instead of falling back to a leaking split
  * --dev-split is explicit, loud, and stamps speaker_independent=false in the report
  * the report states what was measured; it never claims a target was met
"""

import argparse
from datetime import datetime
import glob
import json
import os
import random
import shutil
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
import splits as SP            # noqa: E402
import metrics as MT           # noqa: E402

DATA_RAW = os.path.join('data', 'raw')
OUT = 'models'
SR = 16000
speaker_of = SP.speaker_of


def collect(root):
    """-> labels, items[{'path','label','speaker'}], noise_files"""
    labels = sorted(d for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d)) and d != '_noise')
    noise_files = sorted(glob.glob(os.path.join(root, '_noise', '*.wav')))
    if noise_files and '_silence' not in labels:
        labels.append('_silence')
        labels.sort()
    items = []
    for li, lab in enumerate(labels):
        for f in sorted(glob.glob(os.path.join(root, lab, '*.wav'))):
            items.append({'path': f, 'label': li, 'speaker': speaker_of(f)})
    return labels, items, noise_files


def noise_plan(noise_files):
    """Cut each noise recording into non-overlapping 1 s windows, assigned to splits in
    contiguous blocks. Returns list of {'path','start','split'} (start in samples @16k)."""
    import soundfile as sf
    plan = []
    for f in noise_files:
        info = sf.info(f)
        n = int(info.frames * SR / info.samplerate)
        wins = SP.noise_windows(n, SR)
        for (st, _), sp in zip(wins, SP.assign_blocks(len(wins))):
            plan.append({'path': f, 'start': st, 'split': sp})
    return plan


def archive_existing_outputs():
    names = ('kws_model.keras', 'labels.json', 'report.json', 'split_manifest.json',
             'confusion_matrix.png', 'training_curve.png')
    existing = [name for name in names if os.path.isfile(os.path.join(OUT, name))]
    if not existing:
        return
    archive = os.path.join(OUT, 'archive', datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    os.makedirs(archive, exist_ok=False)
    for name in existing:
        shutil.copy2(os.path.join(OUT, name), os.path.join(archive, name))
    print(f'archived previous model/results -> {archive}')


def previous_report():
    path = os.path.join(OUT, 'report.json')
    if os.path.isfile(path):
        try:
            return json.load(open(path))
        except Exception:
            return None
    return None


def print_split_table(labels, y, split_for, noise_counts):
    print('\nclip counts by split and class (original recordings, before augmentation):')
    print(f'{"class":<16} {"train":>8} {"validation":>12} {"test":>8}')
    table = {}
    for li, lab in enumerate(labels):
        c = {sp: int(np.sum((y == li) & (split_for == sp))) for sp in SP.SPLITS}
        if lab == '_silence':
            for sp in SP.SPLITS:
                c[sp] += noise_counts.get(sp, 0)
        table[lab] = c
        print(f'{lab:<16} {c["train"]:>8} {c["validation"]:>12} {c["test"]:>8}')
    return table


def augment_waves(waves, noise_pool, copies, rng):
    """Train-only augmentation: random time shift (+-100 ms) and, 70% of the time,
    additive background noise at 5-20 dB SNR. Peak normalisation in features.prepare
    removes plain gain changes, so gain is not augmented."""
    out = []
    for w in waves:
        for _ in range(copies):
            x = np.roll(w, int(rng.integers(-1600, 1601)))
            if noise_pool and rng.random() < 0.7:
                n = noise_pool[int(rng.integers(len(noise_pool)))]
                n = np.resize(n, len(x))        # clips may be longer than 1 s
                snr_db = rng.uniform(5, 20)
                sig = float(np.sqrt(np.mean(x ** 2))) + 1e-8
                noi = float(np.sqrt(np.mean(n ** 2))) + 1e-8
                x = x + n * (sig / noi) * 10 ** (-snr_db / 20)
            out.append(np.clip(x, -1, 1).astype(np.float32))
    return out


def build_model(n_classes):
    from tensorflow import keras
    from tensorflow.keras import layers as L
    from features import INPUT_SHAPE
    regularizer = keras.regularizers.l2(1e-4)

    def ds_block(x, filters, stride=1):
        x = L.SeparableConv2D(filters, 3, strides=stride, padding='same', use_bias=False,
                              depthwise_regularizer=regularizer,
                              pointwise_regularizer=regularizer)(x)
        x = L.BatchNormalization()(x)
        return L.ReLU()(x)

    inp = keras.Input(shape=INPUT_SHAPE)
    x = L.Conv2D(32, 3, strides=2, padding='same', use_bias=False,
                 kernel_regularizer=regularizer)(inp)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = ds_block(x, 48)
    x = ds_block(x, 64, stride=2)
    x = ds_block(x, 64)
    x = ds_block(x, 96, stride=2)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(n_classes, activation='softmax', kernel_regularizer=regularizer)(x)
    return keras.Model(inp, out, name='kws_dscnn')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--test-speakers', type=int, default=1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--augment-copies', type=int, default=2,
                    help='augmented copies per TRAIN clip (0 = none). Validation/test never augmented.')
    ap.add_argument('--dev-split', action='store_true',
                    help='DEV ONLY: split whole recordings when there are too few speakers. '
                         'Result is NOT speaker-independent and is stamped as such.')
    ap.add_argument('--dry-run', action='store_true', help='print split tables and stop')
    args = ap.parse_args()
    if args.test_speakers < 1:
        ap.error('--test-speakers must be at least one')
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    root = DATA_RAW
    if not os.path.isdir(root):
        sys.exit('No dataset found. Run tools/record_dataset.py first.')
    print(f'dataset: {root}')

    labels, items, noise_files = collect(root)
    if not items and not noise_files:
        sys.exit('No wav files found.')
    y = np.array([it['label'] for it in items], dtype=int)
    spk = np.array([it['speaker'] for it in items])
    speakers = sorted({str(x) for x in spk})

    def names_in(sp):
        return sorted({str(x) for x in spk[split_for == sp]})
    print(f'{len(items)} clips | {len(noise_files)} noise recordings | {len(labels)} classes | '
          f'{len(speakers)} speakers: {speakers}')

    # ---------------- split (BEFORE any augmentation)
    speaker_independent = True
    try:
        spk_split = SP.split_by_speaker(spk, args.test_speakers, args.seed)
        split_for = np.array([spk_split[s] for s in spk])
    except SP.InsufficientSpeakers as e:
        if not args.dev_split:
            sys.exit(f'\nINSUFFICIENT SPEAKERS: {e}.\n'
                     'No leaking random clip split is allowed. Record more speakers '
                     '(see docs/DATA_COLLECTION.md), or pass --dev-split for a clearly '
                     'labelled development-only split.')
        speaker_independent = False
        split_for = np.array(SP.split_recordings(list(y), seed=args.seed))
        print('\n' + '!' * 70)
        print('DEV SPLIT: whole recordings are split, but the SAME VOICE appears in train and')
        print('test. The test score below is OPTIMISTIC and NOT speaker-independent.')
        print('!' * 70)
    if speaker_independent:
        for sp in SP.SPLITS:
            print(f'{sp:<11} speakers: {names_in(sp)}')

    nplan = noise_plan(noise_files) if noise_files else []
    noise_counts = {sp: sum(1 for w in nplan if w['split'] == sp) for sp in SP.SPLITS}
    table = print_split_table(labels, y, split_for, noise_counts)
    problems = SP.coverage_problems(table, labels)
    for p_ in problems:
        print('  WARNING:', p_)

    entries = [{'file': it['path'], 'speaker': it['speaker'], 'split': sp,
                'label': labels[it['label']]} for it, sp in zip(items, split_for)]
    entries += [{'file': f"{w['path']}#{w['start']}", 'speaker': None, 'split': w['split'],
                 'label': '_silence'} for w in nplan]
    SP.verify_no_leakage(entries, speaker_mode=speaker_independent)
    print('\nleakage check passed: no recording' +
          (' or speaker' if speaker_independent else '') + ' appears in two splits')
    if args.dry_run:
        print('--dry-run: stopping before feature extraction and training.')
        return
    if any('in validation' in p_ or 'in test' in p_ for p_ in problems):
        sys.exit('\nA class has no validation/test clips, so its metrics would be meaningless. '
                 'Record more clips (docs/DATA_COLLECTION.md) and re-run.')

    # ---------------- features (shared with the live demo)
    from features import load_wave, prepare, INPUT_SHAPE
    print('\nextracting MFCC features...')
    waves = [load_wave(it['path']) for it in items]
    noise_cache = {}
    nwaves, nsplit = [], []
    for w in nplan:
        if w['path'] not in noise_cache:
            noise_cache[w['path']] = load_wave(w['path'])
        nwaves.append(noise_cache[w['path']][w['start']:w['start'] + SR])
        nsplit.append(w['split'])
    sil = labels.index('_silence') if '_silence' in labels else None

    def feats(ws):
        return np.stack([prepare(w) for w in ws])[..., None] if ws else \
            np.zeros((0,) + tuple(INPUT_SHAPE), np.float32)

    data = {}
    for sp in SP.SPLITS:
        idx = [i for i, s_ in enumerate(split_for) if s_ == sp]
        nidx = [i for i, s_ in enumerate(nsplit) if s_ == sp]
        X = np.concatenate([feats([waves[i] for i in idx]), feats([nwaves[i] for i in nidx])])
        yy = np.concatenate([y[idx], np.full(len(nidx), sil if sil is not None else 0, int)])
        data[sp] = (X, yy)
    n_orig_train = len(data['train'][1])

    n_aug = 0
    if args.augment_copies > 0:
        noise_pool = [nwaves[i] for i, s_ in enumerate(nsplit) if s_ == 'train']
        tr_idx = [i for i, s_ in enumerate(split_for) if s_ == 'train']
        aug_w = augment_waves([waves[i] for i in tr_idx], noise_pool, args.augment_copies, rng)
        aug_y = np.repeat(y[tr_idx], args.augment_copies)
        Xtr, ytr = data['train']
        data['train'] = (np.concatenate([Xtr, feats(aug_w)]), np.concatenate([ytr, aug_y]))
        n_aug = len(aug_w)
    Xtr, ytr = data['train']
    Xval, yval = data['validation']
    Xte, yte = data['test']
    print(f'train {n_orig_train} original + {n_aug} augmented | val {len(yval)} | test {len(yte)}')

    # ---------------- train
    from tensorflow import keras
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    model = build_model(len(labels))
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.07),
                  metrics=['accuracy'])
    model.summary()

    os.makedirs(OUT, exist_ok=True)
    class_counts = np.bincount(ytr, minlength=len(labels))
    class_weights = {i: float(len(ytr) / (len(labels) * max(int(c), 1)))
                     for i, c in enumerate(class_counts)}
    for label in ('halt', 'pause', 'hey_machina', 'start'):
        if label in labels:
            class_weights[labels.index(label)] *= 1.25
    print('class weights (inverse frequency; 1.25x for historically confused '
          'halt/pause and wake/start):')
    print({label: round(class_weights[i], 3) for i, label in enumerate(labels)})
    cbs = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5),
    ]
    hist = model.fit(Xtr, keras.utils.to_categorical(ytr, len(labels)),
                     validation_data=(Xval, keras.utils.to_categorical(yval, len(labels))),
                     epochs=args.epochs, batch_size=args.batch, callbacks=cbs,
                     class_weight=class_weights, verbose=2)

    # ---------------- evaluate (test split touched exactly once, here)
    probs = model.predict(Xte, verbose=0)
    pred = probs.argmax(1)
    acc = float((pred == yte).mean())
    val_acc = float((model.predict(Xval, verbose=0).argmax(1) == yval).mean())
    tag = 'HELD-OUT-SPEAKER' if speaker_independent else 'DEV (same voice, NOT speaker-independent)'
    print(f'\n{tag} TEST ACCURACY: {acc*100:.2f}%   (validation {val_acc*100:.2f}%)')

    cm = MT.confusion(yte, pred, len(labels))
    per_class = MT.per_class(cm, labels)
    sweep = MT.threshold_sweep(probs, yte, labels)
    print(f'\n{"class":<14}{"support":>8}{"precision":>11}{"recall":>9}')
    for lab, m in per_class.items():
        print(f'{lab:<14}{m["support"]:>8}{str(m["precision"]):>11}{str(m["recall"]):>9}')
    print('\nthreshold  false-accept  wrong-command  false-reject   (counts / denominators)')
    for r in sweep:
        print(f'  {r["threshold"]:.2f}      {r["false_accepts"]}/{r["background_clips"]:<6}'
              f'   {r["wrong_command_accepts"]}/{r["command_clips"]:<6}'
              f'     {r["false_rejects"]}/{r["command_clips"]}')

    prev = previous_report()
    comparison = None
    if prev and 'test_accuracy' in prev:
        comparable = (prev.get('speaker_independent', None) == speaker_independent
                      and prev.get('held_out') == names_in('test'))
        comparison = {'previous_test_accuracy': prev['test_accuracy'],
                      'new_test_accuracy': acc,
                      'same_test_speakers_and_mode': bool(comparable)}
        print(f'\nbefore/after: previous {prev["test_accuracy"]*100:.1f}% -> new {acc*100:.1f}%'
              + ('' if comparable else '   (NOT directly comparable: different split/test set)'))

    archive_existing_outputs()
    model.save(os.path.join(OUT, 'kws_model.keras'))
    json.dump(labels, open(os.path.join(OUT, 'labels.json'), 'w'), indent=2)
    json.dump(entries, open(os.path.join(OUT, 'split_manifest.json'), 'w'), indent=1)
    held_out = names_in('test') if speaker_independent else []
    json.dump({'created': datetime.now().isoformat(timespec='seconds'),
               'speaker_independent': speaker_independent,
               'split_mode': 'speaker' if speaker_independent else 'dev-recording',
               'test_accuracy': acc, 'validation_accuracy': val_acc,
               'n_clips': len(items), 'n_noise_windows': len(nplan), 'speakers': speakers,
               'train_speakers': names_in('train') if speaker_independent else [],
               'validation_speakers': names_in('validation') if speaker_independent else [],
               'held_out': held_out,
               'split_counts': table,
               'train_original': n_orig_train, 'train_augmented': n_aug,
               'augment_copies': args.augment_copies, 'seed': args.seed,
               'per_class': per_class, 'threshold_sweep': sweep,
               'confusion_matrix': cm.tolist(), 'labels': labels,
               'comparison_with_previous': comparison,
               'note': 'Measured on the test split above. Project accuracy targets are '
                       'goals, not results.'},
              open(os.path.join(OUT, 'report.json'), 'w'), indent=2)

    # ---------------- plots
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
        ax.set_yticks(range(len(labels)), labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha='center', va='center',
                            color='white' if norm[i, j] > 0.5 else 'black', fontsize=8)
        ax.set_xlabel('predicted'); ax.set_ylabel('actual')
        ax.set_title(f'Confusion matrix - {"held-out speakers" if speaker_independent else "DEV split, same voice"} ({acc*100:.1f}%)')
        fig.tight_layout(); fig.savefig(os.path.join(OUT, 'confusion_matrix.png'), dpi=140)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(hist.history['accuracy'], label='train')
        ax.plot(hist.history['val_accuracy'], label='validation')
        ax.set_xlabel('epoch'); ax.set_ylabel('accuracy'); ax.legend(); ax.grid(alpha=.3)
        ax.set_title('Training curve')
        fig.tight_layout(); fig.savefig(os.path.join(OUT, 'training_curve.png'), dpi=140)
        print('saved confusion_matrix.png and training_curve.png')
    except Exception as e:
        print('plotting skipped:', e)

    print(f'\nmodel -> {OUT}/kws_model.keras')
    print('next:  python demo/live_demo.py')


if __name__ == '__main__':
    main()
