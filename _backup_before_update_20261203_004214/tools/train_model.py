"""
train_model.py — train the keyword-spotting model on the collected dataset.

Run:
    python tools/train_model.py
    python tools/train_model.py --epochs 60 --test-speakers 2

Reads original recordings from data/raw/<label>/*.wav only
Writes models/kws_model.keras, models/labels.json, models/report.json,
       models/confusion_matrix.png, models/training_curve.png

Splits original recordings by speaker into train, validation, and test before
training. It refuses to train when there are too few speakers rather than
silently falling back to a leaking random clip split.
"""

import argparse
from datetime import datetime
import glob
import json
import os
import random
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from features import load_mfcc, INPUT_SHAPE  # noqa: E402

DATA_RAW = os.path.join('data', 'raw')
OUT = 'models'


def speaker_of(path):
    """Extract the speaker from <speaker>_<number>.wav recordings."""
    match = re.match(r'^(.+)_\d+(?:_.*)?$', os.path.splitext(os.path.basename(path))[0])
    return match.group(1) if match else os.path.basename(path).split('_')[0]


def collect(root):
    labels = sorted(d for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d))
                    and d != '_noise')
    if os.path.isdir(os.path.join(root, '_noise')) and '_silence' not in labels:
        labels.append('_silence')
        labels.sort()
    files, ys, spk = [], [], []
    for li, lab in enumerate(labels):
        source_labels = [lab]
        if lab == '_silence' and os.path.isdir(os.path.join(root, '_noise')):
            source_labels.append('_noise')
        for source_label in source_labels:
            for f in sorted(glob.glob(os.path.join(root, source_label, '*.wav'))):
                files.append(f)
                ys.append(li)
                spk.append(speaker_of(f))
    return labels, files, np.array(ys), np.array(spk)


def archive_existing_outputs():
    names = ('kws_model.keras', 'labels.json', 'report.json',
             'confusion_matrix.png', 'training_curve.png')
    existing = [name for name in names if os.path.isfile(os.path.join(OUT, name))]
    if not existing:
        return
    archive = os.path.join(OUT, 'archive',
                           datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    os.makedirs(archive, exist_ok=False)
    for name in existing:
        shutil.copy2(os.path.join(OUT, name), os.path.join(archive, name))
    print(f'archived previous model/results -> {archive}')


def build_model(n_classes):
    from tensorflow import keras
    from tensorflow.keras import layers as L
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
    args = ap.parse_args()
    if args.test_speakers < 1:
        ap.error('--test-speakers must be at least one')
    random.seed(args.seed)
    np.random.seed(args.seed)

    root = DATA_RAW
    if not os.path.isdir(root):
        sys.exit('No dataset found. Run tools/record_dataset.py first.')
    print(f'dataset: {root}')

    labels, files, y, spk = collect(root)
    if not files:
        sys.exit('No wav files found.')
    speakers = sorted(set(spk))
    print(f'{len(files)} clips | {len(labels)} classes | {len(speakers)} speakers: {speakers}')
    for li, lab in enumerate(labels):
        print(f'   {lab:<14} {int((y == li).sum())}')

    # Split original recordings by speaker before any augmentation.
    if len(speakers) < args.test_speakers + 2:
        sys.exit('\nINSUFFICIENT SPEAKERS: at least one training, one validation, '
                 'and the requested test speaker(s) are required. No random clip '
                 'split is allowed because it leaks speakers and recordings.')
    held_test = set(random.sample(speakers, args.test_speakers))
    remaining = [s for s in speakers if s not in held_test]
    held_val = {random.choice(remaining)}
    train_speakers = set(remaining) - held_val
    print(f'\ntraining speakers: {sorted(train_speakers)}')
    print(f'validation speakers: {sorted(held_val)}')
    print(f'test speakers: {sorted(held_test)}')
    split_for = np.array([
        'test' if s in held_test else 'validation' if s in held_val else 'train'
        for s in spk
    ])
    print('\nclip counts by split and class (original recordings; no augmented copies):')
    print(f'{"class":<16} {"train":>8} {"validation":>12} {"test":>8}')
    for li, lab in enumerate(labels):
        counts = [int(np.sum((y == li) & (split_for == split)))
                  for split in ('train', 'validation', 'test')]
        print(f'{lab:<16} {counts[0]:>8} {counts[1]:>12} {counts[2]:>8}')

    # ---------------- features
    print('\nextracting MFCC features...')
    X = np.stack([load_mfcc(f) for f in files])[..., None]
    print(f'feature tensor: {X.shape}')

    tr_i = np.flatnonzero(split_for == 'train')
    val_i = np.flatnonzero(split_for == 'validation')
    te_i = np.flatnonzero(split_for == 'test')
    Xtr, ytr = X[tr_i], y[tr_i]
    Xval, yval = X[val_i], y[val_i]
    Xte, yte = X[te_i], y[te_i]
    print(f'train {len(tr_i)} | val {len(val_i)} | test {len(te_i)}')

    # ---------------- train
    from tensorflow import keras
    model = build_model(len(labels))
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.07),
                  metrics=['accuracy'])
    model.summary()

    os.makedirs(OUT, exist_ok=True)
    class_counts = np.bincount(ytr, minlength=len(labels))
    class_weights = {
        i: float(len(ytr) / (len(labels) * max(int(count), 1)))
        for i, count in enumerate(class_counts)
    }
    for label in ('halt', 'pause', 'hey_machina', 'start'):
        if label in labels:
            class_weights[labels.index(label)] *= 1.25
    print('class weights (inverse frequency; 1.25x for historically confused '
          'halt/pause and wake/start):')
    print({label: round(class_weights[i], 3) for i, label in enumerate(labels)})
    cbs = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=12,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5),
    ]
    hist = model.fit(Xtr, keras.utils.to_categorical(ytr, len(labels)),
                     validation_data=(Xval, keras.utils.to_categorical(yval, len(labels))),
                     epochs=args.epochs, batch_size=args.batch, callbacks=cbs,
                     class_weight=class_weights, verbose=2)

    # ---------------- evaluate
    probs = model.predict(Xte, verbose=0)
    pred = probs.argmax(1)
    acc = float((pred == yte).mean())
    print(f'\nHELD-OUT TEST ACCURACY: {acc*100:.2f}%')

    cm = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(yte, pred):
        cm[t, p] += 1

    per_class = {}
    for i, lab in enumerate(labels):
        tot = int(cm[i].sum())
        per_class[lab] = {'support': tot,
                          'recall': round(float(cm[i, i] / tot), 4) if tot else None}

    archive_existing_outputs()
    model.save(os.path.join(OUT, 'kws_model.keras'))
    json.dump(labels, open(os.path.join(OUT, 'labels.json'), 'w'), indent=2)
    json.dump({'test_accuracy': acc, 'n_clips': len(files), 'speakers': speakers,
               'train_speakers': sorted(train_speakers),
               'validation_speakers': sorted(held_val),
               'held_out': sorted(held_test),
               'per_class': per_class, 'confusion_matrix': cm.tolist(),
               'labels': labels},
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
        ax.set_title(f'Confusion matrix - held-out speakers ({acc*100:.1f}%)')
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
