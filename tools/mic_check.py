"""
mic_check.py - first test of the INMP441 stream. No model, no motor, no UI.

    python tools/mic_check.py --port COM3

Phase 1: stay quiet for 3 s (measures noise floor and DC offset).
Phase 2: say "hey machina, start" at normal volume for 4 s (measures level).
Writes data/mic_check.wav so you can listen to exactly what the model will hear.
"""
import argparse
import os
import sys
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))

from hw_bridge import HardwareBridge          # noqa: E402

SR = 16000


def collect(bridge, seconds):
    """Collect `seconds` of streamed audio, keeping the board's host watchdog fed."""
    chunks, end, last_ka = [], time.monotonic() + seconds, 0.0
    while time.monotonic() < end:
        if time.monotonic() - last_ka > 0.4:
            bridge.send('KA')
            last_ka = time.monotonic()
        try:
            chunks.append(bridge.audio_q.get(timeout=0.2))
        except Exception:
            pass
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def level(x):
    if not len(x):
        return None
    return {'dc': float(np.mean(x)), 'rms': float(np.sqrt(np.mean(x ** 2))),
            'peak': float(np.max(np.abs(x))), 'clip_pct': 100.0 * float(np.mean(np.abs(x) > 0.98))}


def verdict(stats, quiet, speech, secs):
    msgs = []
    ok = True
    expected = SR * secs
    if len(quiet) + len(speech) < 0.8 * expected:
        ok = False
        msgs.append('FAIL  too little audio arrived - check SD (D34), SCK (D26), WS (D25) and 3V3/GND')
    if stats['loss_pct'] > 2:
        ok = False
        msgs.append('WARN  %.1f%% of frames lost - close other serial monitors, try another USB port/cable' % stats['loss_pct'])
    q, s = level(quiet), level(speech)
    if q and s:
        if s['peak'] < 0.02 and q['rms'] < 1e-4:
            ok = False
            msgs.append('FAIL  signal is (almost) all zeros - SD wire loose, or L/R pin not on GND, or no 3V3')
        elif s['peak'] < 4 * max(q['peak'], 1e-4):
            msgs.append('WARN  speech is not clearly above the noise - speak closer / check the mic hole is uncovered')
        if s['clip_pct'] > 1:
            msgs.append('WARN  clipping %.1f%% - lower MIC_SHIFT gain (raise it to 12 or 13) or move back' % s['clip_pct'])
        if q['rms'] > 0.05:
            msgs.append('WARN  noisy even when quiet (rms %.3f) - keep the mic away from motor/buzzer/relay wires' % q['rms'])
    if ok and not msgs:
        msgs.append('PASS  stream looks healthy')
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', required=True)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'mic_check.wav'))
    args = ap.parse_args()

    print('opening', args.port, '(board resets, wait ~2 s) ...')
    bridge = HardwareBridge(args.port)
    bridge.mic(True)
    time.sleep(0.5)
    collect(bridge, 0.5)                              # discard start-up chunk
    bridge.parser.reset_stats()
    print('\nPhase 1/2: stay QUIET for 3 s ...')
    quiet = collect(bridge, 3.0)
    print('Phase 2/2: say "hey machina, start" now (4 s) ...')
    speech = collect(bridge, 4.0)
    stats = bridge.parser.stats()
    err = bridge.mic_error
    bridge.mic(False)
    bridge.close()

    if err:
        print('\nFAIL', err)
        sys.exit(1)
    print('\n%-14s %s' % ('metric', 'value'))
    print('%-14s %d (%.0f/s, expect ~125/s)' % ('frames ok', stats['frames_ok'], stats['frames_ok'] / 7.0))
    print('%-14s %d' % ('bad frames', stats['bad_frames']))
    print('%-14s %d (%.2f%%)' % ('lost frames', stats['lost_frames'], stats['loss_pct']))
    for name, x in (('quiet', quiet), ('speech', speech)):
        st = level(x)
        if st:
            print('%-14s dc %+.4f  rms %.4f  peak %.3f  clip %.2f%%' % (name, st['dc'], st['rms'], st['peak'], st['clip_pct']))
        else:
            print('%-14s no audio' % name)
    print()
    for m in verdict(stats, quiet, speech, 7.0):
        print(m)

    allx = np.concatenate([quiet, speech])
    if len(allx):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with wave.open(args.out, 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(allx, -1, 1) * 32767).astype('<i2').tobytes())
        print('saved', args.out, '- play it back: this is what the model hears')


if __name__ == '__main__':
    main()
