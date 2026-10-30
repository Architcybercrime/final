"""Replay real WAVs through the exact Listener classification and FSM path."""

import argparse
import json
import os
import queue
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'demo'))

from features import SR, load_wave  # noqa: E402
from intent_fsm import Config, IntentFSM  # noqa: E402
from live_demo import Listener  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav_files', nargs='+', help='real WAV recordings to replay in order')
    parser.add_argument('--threshold', type=float, default=0.85)
    parser.add_argument('--audit', help='optional JSON path for replay FSM events')
    args = parser.parse_args()

    labels = json.loads((ROOT / 'models' / 'labels.json').read_text(encoding='utf-8'))
    from tensorflow import keras
    model = keras.models.load_model(ROOT / 'models' / 'kws_model.keras')
    listener = Listener(model, labels, queue.Queue())
    fsm = IntentFSM(cfg=Config(conf_threshold=args.threshold))
    stride = SR // 10
    elapsed_ms = 0

    for path in args.wav_files:
        audio = load_wave(path)
        print(f'replaying {path} ({len(audio) / SR:.2f} s)')
        for offset in range(0, len(audio), stride):
            result = listener.process_block(audio[offset:offset + stride])
            label, confidence, latency_ms, _, top3 = result
            fsm.feed(label, confidence, elapsed_ms)
            if elapsed_ms % 500 == 0:
                print(f'  {elapsed_ms:6d} ms  {label:<14} {confidence:.3f}  '
                      f'inference {latency_ms:.1f} ms  top3={top3}')
            elapsed_ms += 100

    if args.audit:
        audit_path = Path(args.audit)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(fsm.log, indent=2), encoding='utf-8')
        print(f'audit log -> {audit_path} ({len(fsm.log)} events)')
    else:
        print(f'replay complete; FSM events: {len(fsm.log)}')


if __name__ == '__main__':
    main()
