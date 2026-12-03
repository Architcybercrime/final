"""
metrics.py - evaluation numbers for the keyword spotter. numpy only.

Definitions (command words = every label except _unknown/_silence; the wake word
counts as a command word here because it also opens the gate):
  false accept        a clip whose true class is _unknown/_silence that the system
                      would ACT on: predicted as a command word with conf >= threshold
  wrong-command accept a real command word predicted as a DIFFERENT command word
                      with conf >= threshold (e.g. halt heard as start). Most dangerous.
  false reject        a real command word NOT accepted as itself at that threshold
All rates report their numerator and denominator so a tiny test set cannot hide.
"""
import numpy as np

BACKGROUND = ('_unknown', '_silence')


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class(cm, labels):
    out = {}
    for i, lab in enumerate(labels):
        tp = int(cm[i, i])
        support = int(cm[i].sum())
        predicted = int(cm[:, i].sum())
        prec = tp / predicted if predicted else None
        rec = tp / support if support else None
        f1 = (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if support else None)
        out[lab] = {'support': support, 'precision': _r(prec), 'recall': _r(rec), 'f1': _r(f1)}
    return out


def _r(x):
    return None if x is None else round(float(x), 4)


def rates_at_threshold(probs, y_true, labels, threshold):
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)
    pred = probs.argmax(1)
    conf = probs.max(1)
    names = np.array(labels)
    is_bg_true = np.isin(names[y_true], BACKGROUND)
    is_bg_pred = np.isin(names[pred], BACKGROUND)
    accepted = (conf >= threshold) & ~is_bg_pred          # system would act on it

    bg = int(is_bg_true.sum())
    cmd = int((~is_bg_true).sum())
    false_accept = int((is_bg_true & accepted).sum())
    wrong_cmd = int((~is_bg_true & accepted & (pred != y_true)).sum())
    correct_acc = int((~is_bg_true & accepted & (pred == y_true)).sum())
    return {
        'threshold': float(threshold),
        'background_clips': bg, 'command_clips': cmd,
        'false_accepts': false_accept,
        'false_accept_rate': _r(false_accept / bg) if bg else None,
        'wrong_command_accepts': wrong_cmd,
        'wrong_command_rate': _r(wrong_cmd / cmd) if cmd else None,
        'correct_accepts': correct_acc,
        'false_rejects': cmd - correct_acc,
        'false_reject_rate': _r((cmd - correct_acc) / cmd) if cmd else None,
    }


def threshold_sweep(probs, y_true, labels, thresholds=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)):
    return [rates_at_threshold(probs, y_true, labels, t) for t in thresholds]
