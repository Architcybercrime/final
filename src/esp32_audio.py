"""
esp32_audio.py - audio frames streamed from the ESP32 (INMP441) over the USB serial link.

The same serial line also carries ASCII status lines (S ..., PONG, RST, WDOG ...), so
audio is sent as self-delimiting binary frames:

    A5 5A | seq (u8) | n (u8, samples) | n x int16 little-endian | xor (u8)

xor = XOR of seq, n and every payload byte. ASCII text never contains 0xA5, so the
parser can always find the next frame start again after a lost or corrupted byte.
A bad frame is DROPPED (never guessed at); a gap in `seq` is counted as lost audio.
"""
import numpy as np

MAGIC = b'\xa5\x5a'
FRAME_SAMPLES = 128                      # must match MIC_FRAME_SAMPLES in the firmware
SAMPLE_RATE = 16000


def build_frame(samples, seq):
    """Encode int16 samples as one frame (used by tests and the simulator)."""
    s = np.asarray(samples, dtype='<i2')
    if not 0 < len(s) <= 255:
        raise ValueError('frame must hold 1..255 samples')
    body = bytes([seq & 0xFF, len(s)]) + s.tobytes()
    x = 0
    for b in body:
        x ^= b
    return MAGIC + body + bytes([x])


class FrameParser:
    """Incremental parser: feed() raw bytes, get (audio_chunks, text_lines) back."""

    def __init__(self):
        self.buf = bytearray()
        self.text = bytearray()
        self.frames_ok = 0
        self.bad_frames = 0
        self.lost_frames = 0
        self._last_seq = None

    def feed(self, data):
        self.buf += data
        chunks, lines = [], []
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                # keep a trailing 0xA5: it may be the first half of a magic split across reads
                keep = 1 if self.buf.endswith(MAGIC[:1]) else 0
                self._text(self.buf[:len(self.buf) - keep], lines)
                del self.buf[:len(self.buf) - keep]
                break
            if i:
                self._text(self.buf[:i], lines)
                del self.buf[:i]
            if len(self.buf) < 4:
                break
            n = self.buf[3]
            total = 4 + 2 * n + 1
            if n == 0:                                   # impossible frame -> resync
                self._bad()
                del self.buf[:1]
                continue
            if len(self.buf) < total:
                break
            x = 0
            for b in self.buf[2:total - 1]:
                x ^= b
            if x != self.buf[total - 1]:
                self._bad()
                del self.buf[:1]                         # resync on the next magic
                continue
            seq = self.buf[2]
            if self._last_seq is not None:
                self.lost_frames += (seq - self._last_seq - 1) & 0xFF
            self._last_seq = seq
            pcm = np.frombuffer(bytes(self.buf[4:total - 1]), dtype='<i2')
            chunks.append(pcm.astype(np.float32) / 32768.0)
            self.frames_ok += 1
            del self.buf[:total]
        return chunks, lines

    def _bad(self):
        self.bad_frames += 1

    def _text(self, raw, lines):
        self.text += raw
        while b'\n' in self.text:
            line, rest = bytes(self.text).split(b'\n', 1)
            self.text = bytearray(rest)
            lines.append(line.decode('ascii', 'ignore').strip())
        if len(self.text) > 512:                         # runaway garbage, never grow unbounded
            self.text.clear()

    def reset_stats(self):
        self.frames_ok = self.bad_frames = self.lost_frames = 0
        self._last_seq = None

    def stats(self):
        tot = self.frames_ok + self.lost_frames
        return {'frames_ok': self.frames_ok, 'bad_frames': self.bad_frames,
                'lost_frames': self.lost_frames,
                'loss_pct': 100.0 * self.lost_frames / tot if tot else 0.0}
