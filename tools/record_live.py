"""Record live microphone samples for speaker-tagged training data.

Example:
    python tools/record_live.py --speaker alice --label hey_machina --count 40
    python tools/record_live.py --speaker alice --label _unknown --count 40
    python tools/record_live.py --speaker alice --label _noise --seconds 180
"""

import argparse
import os
import queue
import sys
import time

import numpy as np
import sounddevice as sd
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from features import RollingBuffer, SR  # noqa: E402

STRIDE_MS = 100
STRIDE = SR * STRIDE_MS // 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speaker', required=True, help='unique speaker ID')
    parser.add_argument('--label', required=True,
                        help='command label, _unknown, or _noise')
    parser.add_argument('--count', type=int, default=40)
    parser.add_argument('--seconds', type=float, default=1.5)
    parser.add_argument('--device', type=int, default=None)
    args = parser.parse_args()
    if args.count < 1 or args.seconds <= 0:
        parser.error('--count and --seconds must be positive')

    try:
        sd.check_input_settings(device=args.device, samplerate=SR, channels=1)
        input_rate = SR
    except sd.PortAudioError:
        device_info = sd.query_devices(args.device, 'input')
        input_rate = int(device_info['default_samplerate'])
        print(f'16 kHz unavailable; capturing at {input_rate} Hz and resampling')

    output_dir = os.path.join('data', 'raw', args.label)
    os.makedirs(output_dir, exist_ok=True)
    existing = [name for name in os.listdir(output_dir)
                if name.startswith(args.speaker + '_') and name.endswith('.wav')]
    next_index = len(existing) + 1
    while os.path.exists(os.path.join(output_dir,
                                      f'{args.speaker}_{next_index:04d}.wav')):
        next_index += 1
    blocks = queue.Queue(maxsize=32)

    def callback(indata, frames, timing, status):
        samples = indata[:, 0].copy()
        try:
            blocks.put_nowait(samples)
        except queue.Full:
            try:
                blocks.get_nowait()
            except queue.Empty:
                pass
            blocks.put_nowait(samples)

    print(f"device: {sd.query_devices(args.device, 'input')['name']} @ {input_rate} Hz")
    print(f'Output: {output_dir}; label={args.label}; speaker={args.speaker}')
    if args.label == '_noise':
        print('Do not speak. Record representative fan/TV/room noise for the full duration.')
    else:
        print('Vary speaking distance (0.3 m and 1 m), pace, and realistic room noise.')
    stream_stride = max(1, input_rate * STRIDE_MS // 1000)
    with sd.InputStream(samplerate=input_rate, channels=1, dtype='float32',
                        blocksize=stream_stride, device=args.device,
                        callback=callback):
        for repetition in range(args.count):
            prompt = (f'[{repetition + 1}/{args.count}] Press ENTER to record ambient noise > '
                      if args.label == '_noise' else
                      f'[{repetition + 1}/{args.count}] Press ENTER, then say "{args.label}" > ')
            input(prompt)
            while True:
                try:
                    blocks.get_nowait()
                except queue.Empty:
                    break
            started = time.monotonic()
            captured = []
            ring = RollingBuffer()
            required = int(args.seconds * input_rate)
            samples_read = 0
            while samples_read < required:
                try:
                    block = blocks.get(timeout=1.0)
                except queue.Empty:
                    raise RuntimeError('No microphone audio received for one second')
                captured.append(block)
                samples_read += len(block)
                if input_rate == SR:
                    ring.push(block)
            recording = np.concatenate(captured)
            if input_rate != SR:
                import librosa
                recording = librosa.resample(recording, orig_sr=input_rate, target_sr=SR)
                ring.push(recording)
            peak = float(np.max(np.abs(recording)))
            if peak < 0.005:
                print(f'  skipped: audio is too quiet (peak {peak:.4f})')
                continue
            path = os.path.join(output_dir, f'{args.speaker}_{next_index:04d}.wav')
            sf.write(path, recording, SR)
            next_index += 1
            print(f'  saved {path} (peak {peak:.3f}, {time.monotonic()-started:.1f}s)')

    print('Recording complete. Record each command and _unknown with the same speaker ID.')


if __name__ == '__main__':
    main()
