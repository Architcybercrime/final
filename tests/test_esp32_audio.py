import os
import queue
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from esp32_audio import FrameParser, build_frame, FRAME_SAMPLES   # noqa: E402


def tone(n=FRAME_SAMPLES, k=0):
    return (np.sin(np.arange(n) * 0.05 + k) * 12000).astype('<i2')


def test_roundtrip_exact():
    p = FrameParser()
    x = tone()
    chunks, lines = p.feed(build_frame(x, 0))
    assert lines == [] and len(chunks) == 1
    assert np.allclose(chunks[0], x / 32768.0)


def test_text_and_audio_mixed_and_byte_by_byte():
    stream = b'S 0 1 0 0\n' + build_frame(tone(k=0), 0) + b'PONG\n' + build_frame(tone(k=1), 1) + b'S 0 1 0 0\n'
    p = FrameParser()
    chunks, lines = [], []
    for b in stream:                                  # worst case: 1-byte reads
        c, l = p.feed(bytes([b]))
        chunks += c; lines += l
    assert lines == ['S 0 1 0 0', 'PONG', 'S 0 1 0 0']
    assert len(chunks) == 2 and p.lost_frames == 0 and p.bad_frames == 0


def test_payload_containing_newline_and_magic_bytes():
    x = np.array([0x0A0A, 0x5AA5, 0x0A5A] * 40 + [0] * 8, dtype='<i2')[:FRAME_SAMPLES]
    p = FrameParser()
    chunks, lines = p.feed(build_frame(x, 5))
    assert len(chunks) == 1 and lines == []
    assert np.allclose(chunks[0], x / 32768.0)


def test_corrupt_frame_dropped_then_resync():
    bad = bytearray(build_frame(tone(), 0)); bad[10] ^= 0xFF
    p = FrameParser()
    chunks, _ = p.feed(bytes(bad) + build_frame(tone(k=2), 1))
    assert len(chunks) == 1 and p.bad_frames >= 1       # never accepts the corrupt one


def test_lost_frames_counted_with_wraparound():
    p = FrameParser()
    for s in (254, 255, 2):                             # 0 and 1 missing
        p.feed(build_frame(tone(), s))
    assert p.lost_frames == 2 and abs(p.stats()['loss_pct'] - 40.0) < 1e-6


def test_garbage_before_stream_ignored():
    p = FrameParser()
    chunks, lines = p.feed(b'\xff\xfe\x00garbage ets Jun\n' + build_frame(tone(), 0))
    assert len(chunks) == 1


def test_bridge_feed_routes_audio_and_status():
    from hw_bridge import HardwareBridge
    b = HardwareBridge.__new__(HardwareBridge)          # no serial port needed
    b.parser = FrameParser(); b.audio_q = queue.Queue(); b.events = queue.Queue()
    b.state = {'es': 0, 'il': 1, 'run': 0, 'latched': 0}
    b.seen_status = False; b.last_status = None; b.mic_error = None
    b.feed(b'S 0 1 0 0\n' + build_frame(tone(), 0) + b'MICERR\n')
    assert b.audio_q.qsize() == 1 and b.seen_status and b.mic_error
    assert 'ES0' in b.poll()


def test_bridge_queue_is_bounded():
    from hw_bridge import HardwareBridge
    b = HardwareBridge.__new__(HardwareBridge)
    b.parser = FrameParser(); b.audio_q = queue.Queue(); b.events = queue.Queue()
    for i in range(700):
        b.feed(build_frame(tone(), i))
    assert b.audio_q.qsize() <= 501


def test_firmware_matches_python_frame_format():
    ino = open(next(os.path.join(r, f) for r, _, fs in os.walk(ROOT) for f in fs
                    if f == 'edge_actuator.ino' and '.venv' not in r)).read()
    assert int(re.search(r'#define MIC_FRAME_SAMPLES\s+(\d+)', ino).group(1)) == FRAME_SAMPLES
    assert 'frame[0] = 0xA5; frame[1] = 0x5A' in ino
    assert re.search(r'PIN_I2S_SCK = 26, PIN_I2S_WS = 25, PIN_I2S_SD = 34', ino)
    cfg = open(next(os.path.join(r, f) for r, d, fs in os.walk(ROOT) for f in fs
                    if f == 'config.h' and '.venv' not in r and 'software_update' not in r
                    and not os.path.basename(r).startswith('_backup'))).read()
    assert re.search(r'I2S_SCK_PIN\s+26', cfg) and re.search(r'I2S_WS_PIN\s+25', cfg) and re.search(r'I2S_SD_PIN\s+34', cfg)
    assert re.search(r'INMP441_SHIFT\s+(\d+)', cfg).group(1) == re.search(r'#define MIC_SHIFT\s+(\d+)', ino).group(1)


def test_listener_uses_source_queue():
    import pytest
    try:
        import sounddevice, tkinter            # noqa: F401  (PortAudio/Tk missing in CI sandboxes)
    except (ImportError, OSError):
        pytest.skip('sounddevice/tkinter unavailable here')
    sys.path.insert(0, os.path.join(ROOT, 'demo'))
    from live_demo import Listener
    src = type('S', (), {'audio_q': queue.Queue()})()
    L = Listener(lambda f: np.zeros((1, 10)), ['a'], queue.Queue(), source=src)
    assert L.audio_q is src.audio_q
