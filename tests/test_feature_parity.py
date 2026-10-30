import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from features import CLIP_LEN, RollingBuffer, fit_length, load_mfcc, load_wave, prepare


class FeatureParityTests(unittest.TestCase):
    def test_training_and_live_ring_buffer_features_match(self):
        raw = ROOT / 'data' / 'raw'
        paths = [
            raw / 'hey_machina' / 'nalin_001.wav',
            raw / 'start' / 'nalin_001.wav',
            raw / 'pause' / 'nalin_001.wav',
        ]

        for path in paths:
            self.assertTrue(path.is_file(), f'missing real training recording: {path}')
            training_features = load_mfcc(str(path))

            # Feed the exact centered training window as 100 ms live blocks.
            window = fit_length(load_wave(str(path)))
            ring = RollingBuffer()
            for offset in range(0, CLIP_LEN, 1600):
                ring.push(window[offset:offset + 1600])
            live_features = prepare(ring.data)

            np.testing.assert_allclose(live_features, training_features, rtol=0, atol=1e-6)

    def test_peak_normalization_is_invariant_to_amplitude(self):
        path = ROOT / 'data' / 'raw' / 'hey_machina' / 'nalin_001.wav'
        self.assertTrue(path.is_file(), f'missing real training recording: {path}')
        wave = load_wave(str(path))
        peak = np.max(np.abs(wave))
        self.assertGreater(peak, 0)
        wave = wave * (0.1 / peak)

        reference = prepare(wave)
        for gain in (0.25, 4.0):
            np.testing.assert_allclose(prepare(wave * gain), reference, rtol=0, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
