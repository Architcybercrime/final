"""
evaluate.py — the numbers that go in the report.

Run:
    python tools/evaluate.py

Produces:
    models/det_curve.png        false rejects vs false accepts per hour
    models/threshold_table.md   operating points, for the slide
    models/evaluation.json      machine-readable results

Why a DET curve and not just accuracy: in keyword spotting the question is
not "how often is it right" but "how often does it act when it should not".
Accuracy hides that. A DET curve shows the whole trade-off, so a threshold
can be chosen deliberately rather than by default.
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from features import load_mfcc, mfcc, SR  # noqa: E402

OUT = 'models'
WINDOW_S = 1.0
STRIDE_S = 0.25


def load_test_entries():
    """The TEST split recorded by train_model.py. Evaluating anything else would score
    training data and inflate every number."""
    path = os.path.join(OUT, 'split_manifest.json')
    if not os.path.isfile(path):
        sys.exit('models/split_manifest.json not found. Re-run tools/train_model.py (this '
                 'evaluator only scores the held-out TEST split it recorded).')
    return [e for e in json.load(open(path)) if e['split'] == 'test']


def main():
    labels = json.load(open(os.path.join(OUT, 'labels.json')))
    report = json.load(open(os.path.join(OUT, 'report.json')))
    independent = bool(report.get('speaker_independent', False))
    test = load_test_entries()
    if not independent:
        print('NOTE: report says speaker_independent=false (dev split). Numbers below use the '
              'recorded test split but share voices with training: OPTIMISTIC.')

    from tensorflow import keras
    model = keras.models.load_model(os.path.join(OUT, 'kws_model.keras'))

    # ---------------------------------------------------------- positives (test split only)
    pos_files, pos_y, unk_files = [], [], []
    for e in test:
        lab = e['label']
        if '#' in e['file']:
            continue
        if lab == '_unknown':
            unk_files.append(e['file'])
        elif not lab.startswith('_'):
            pos_files.append(e['file'])
            pos_y.append(labels.index(lab))
    if not pos_files:
        sys.exit('No test-split command clips. Record more data (docs/DATA_COLLECTION.md).')
    print(f'{len(pos_files)} test command clips for FRR measurement '
          f'({len(unk_files)} test _unknown clips)')

    X = np.stack([load_mfcc(f) for f in pos_files])[..., None]
    t0 = time.perf_counter()
    P = model.predict(X, verbose=0)
    per_clip_ms = (time.perf_counter() - t0) / len(X) * 1000
    pos_conf = P.max(1)
    pos_pred = P.argmax(1)
    correct = pos_pred == np.array(pos_y)

    unk_conf = np.array([])
    if unk_files:
        U = model.predict(np.stack([load_mfcc(f) for f in unk_files])[..., None], verbose=0)
        keep = [i for i, k in enumerate(U.argmax(1)) if not labels[k].startswith('_')]
        unk_conf = U.max(1)[keep] if keep else np.array([])

    # ---------------------------------------------------------- negatives: TEST noise windows only
    from features import load_wave
    neg_conf = []
    n_windows = 0
    cache = {}
    wins = [(e['file'].rsplit('#', 1)[0], int(e['file'].rsplit('#', 1)[1]))
            for e in test if '#' in e['file']]
    if wins:
        F = []
        for path, st in wins:
            if path not in cache:
                cache[path] = load_wave(path)
            F.append(mfcc(cache[path][st:st + int(WINDOW_S * SR)]))
        Q = model.predict(np.stack(F)[..., None], verbose=0)
        n_windows = len(F)
        for row in Q:
            k = int(row.argmax())
            if not labels[k].startswith('_'):           # a command was predicted
                neg_conf.append(float(row[k]))
    total_noise_s = n_windows * WINDOW_S
    if n_windows:
        print(f'{total_noise_s/60:.1f} min of held-out ambient audio scanned '
              f'({len(neg_conf)} command-like windows)')
    else:
        print('WARNING: no test-split noise windows - false-accept rate cannot be measured.')

    neg_conf = np.array(neg_conf) if neg_conf else np.array([])
    hours = max(total_noise_s / 3600.0, 1e-9)

    # ---------------------------------------------------------- sweep
    rows = []
    for thr in np.arange(0.50, 1.00, 0.025):
        frr = float((~(correct & (pos_conf >= thr))).mean())
        fa = int((neg_conf >= thr).sum()) if neg_conf.size else 0
        rows.append({'threshold': round(float(thr), 3),
                     'frr': round(frr, 4),
                     'false_accepts': fa,
                     'fa_per_hour': round(fa / hours, 3) if n_windows else None,
                     'unknown_false_accepts': int((unk_conf >= thr).sum()),
                     'n_unknown_clips': len(unk_files)})

    # operating point: lowest FRR that still keeps FA/hr under 0.5
    chosen = None
    for r in rows:
        if r['fa_per_hour'] is not None and r['fa_per_hour'] < 0.5 and r['unknown_false_accepts'] == 0:
            chosen = r
            break
    if chosen is None:
        chosen = min(rows, key=lambda r: r['frr'])

    acc = float(correct.mean())
    results = {
        'top1_accuracy': round(acc, 4),
        'n_command_clips': len(pos_files),
        'speaker_independent': independent,
        'n_unknown_clips': len(unk_files),
        'ambient_minutes_scanned': round(total_noise_s / 60, 2),
        # a '< 0.5 false accepts/hour' claim needs ~6 h of clean held-out audio with zero events
        'fa_per_hour_claim_supported': bool(hours >= 6.0),
        'inference_ms_per_clip': round(per_clip_ms, 2),
        'recommended_threshold': chosen,
        'sweep': rows,
    }
    json.dump(results, open(os.path.join(OUT, 'evaluation.json'), 'w'), indent=2)

    # ---------------------------------------------------------- markdown
    md = ['| Threshold | False reject rate | False accepts/hour |',
          '|---|---|---|']
    for r in rows[::4]:
        fa = '—' if r['fa_per_hour'] is None else f"{r['fa_per_hour']:.2f}"
        md.append(f"| {r['threshold']:.2f} | {r['frr']*100:.1f}% | {fa} |")
    md.append('')
    md.append(f"**Chosen operating point: threshold {chosen['threshold']:.2f} "
              f"→ FRR {chosen['frr']*100:.1f}%, "
              f"FA/hr {chosen['fa_per_hour'] if chosen['fa_per_hour'] is not None else 'n/a'}**")
    open(os.path.join(OUT, 'threshold_table.md'), 'w').write('\n'.join(md))

    # ---------------------------------------------------------- plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        if neg_conf.size:
            ax.plot([r['fa_per_hour'] for r in rows],
                    [r['frr'] * 100 for r in rows], marker='o', ms=3, color='#e08900')
            ax.set_xlabel('false accepts per hour')
            ax.axvline(0.5, ls='--', color='#888', lw=1)
            ax.text(0.52, ax.get_ylim()[1] * 0.92, 'target < 0.5/hr', fontsize=9, color='#555')
        else:
            ax.plot([r['threshold'] for r in rows], [r['frr'] * 100 for r in rows],
                    marker='o', ms=3, color='#e08900')
            ax.set_xlabel('confidence threshold')
        ax.set_ylabel('false reject rate (%)')
        ax.set_title('Detection error tradeoff')
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'det_curve.png'), dpi=140)
        print('saved det_curve.png')
    except Exception as e:
        print('plot skipped:', e)

    if hours < 6.0:
        print(f'\nCAUTION: only {total_noise_s/60:.1f} min of held-out noise: FA/hour is an '
              'estimate, NOT evidence for the < 0.5/hour target (needs ~6 h).')
    print(f'\ntop-1 accuracy          {acc*100:.2f}%')
    print(f'inference per clip      {per_clip_ms:.1f} ms')
    print(f"recommended threshold   {chosen['threshold']:.2f} "
          f"(FRR {chosen['frr']*100:.1f}%, FA/hr {chosen['fa_per_hour']})")
    print(f'\nwrote {OUT}/evaluation.json, threshold_table.md, det_curve.png')


if __name__ == '__main__':
    main()
