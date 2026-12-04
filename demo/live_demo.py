"""
live_demo.py - the full system on a laptop, no hardware required.

    microphone -> MFCC -> trained model -> posterior smoothing -> safety FSM -> simulated machine

Run:
    python demo/live_demo.py
    python demo/live_demo.py --list-devices
    python demo/live_demo.py --device 2
    python demo/live_demo.py --threshold 0.6 --gain 2.0
    python demo/live_demo.py --dump demo_clips      # save what the model heard, as wav

Keyboard (click the window first):
    E   toggle the hardwired EMERGENCY STOP
    G   toggle the guard-door interlock
    R   manual reset after lockout (refused while E-stop is engaged)
    W   push-to-talk wake (only with --ptt; never overrides E-stop/lockout)
    Q   quit

What changed vs the first version (why "it hears me but never reacts"):
  * The FSM only saw ONE window at >= 0.85 confidence. A spoken word crosses the
    1 s window at a different offset every time, so confidence peaks for a moment
    and the gate usually never opened. Now: 100 ms stride + smoothing over the
    last few windows (average of probabilities), default threshold 0.70.
  * model.predict() per window has large fixed overhead and the audio queue could
    back up, so you were classifying audio that was already seconds old.
    Now: direct model call (tf.function) and the backlog is drained every cycle.
  * The mic may not support 16 kHz. Now falls back to the device rate and resamples.
  * Optional --gain / --norm to match how the TRAINING clips were scaled.
    (The real fix is for features.py to own normalisation so train and demo share it.)
  * The UI always shows the raw top-3 guesses (even below threshold) so you can see
    what the model thinks, and --dump saves the audio the model heard.
"""

import argparse
import collections
import contextlib
import json
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
import wave

import numpy as np
import sounddevice as sd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))

from features import mfcc, SR, CLIP_LEN, INPUT_SHAPE   # noqa: E402
from intent_fsm import IntentFSM, Config               # noqa: E402
from display import describe_heard, describe_outcome   # noqa: E402

MODEL_PATH = os.path.join(ROOT, 'models', 'kws_model.keras')
LABELS_PATH = os.path.join(ROOT, 'models', 'labels.json')
BACKGROUND = ('_silence', '_unknown')

BG, PANEL, FG, DIM = '#11181d', '#1b252c', '#eef3f6', '#7d8f9b'
AMBER, GREEN, RED, BLUE = '#e08900', '#2ecc71', '#e74c3c', '#3498db'


# ------------------------------------------------------------------ audio
def resample(x, src, dst):
    if src == dst:
        return x
    try:
        from scipy.signal import resample_poly
        g = math.gcd(int(src), int(dst))
        return resample_poly(x, int(dst) // g, int(src) // g).astype(np.float32)
    except Exception:
        n = max(1, int(round(len(x) * dst / src)))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


class Listener(threading.Thread):
    """Captures audio, classifies the last 1 s every stride, emits smoothed results.

    out_q items: (label, confidence, latency_ms, mic_level, top3)
    """

    def __init__(self, infer, labels, out_q, device=None, gain=1.0, norm='none',
                 stride_ms=100, smooth=3, dump_dir=None, source=None):
        super().__init__(daemon=True)
        self.infer, self.labels, self.out_q = infer, labels, out_q
        self.device, self.gain, self.norm = device, gain, norm
        self.stride_ms, self.dump_dir = stride_ms, dump_dir
        self.ring = np.zeros(CLIP_LEN, np.float32)
        self.hist = collections.deque(maxlen=max(1, smooth))
        # source: object with .audio_q of float32 chunks @16 kHz (the ESP32 mic); None = laptop mic
        self.source = source
        self.audio_q = source.audio_q if source is not None else queue.Queue()
        self.running = True
        self.error = None
        self.dropped = 0
        self._last_dump = 0.0

    # --- device / stream
    def _pick_rate(self):
        for rate in (SR, int(sd.query_devices(self.device, 'input')['default_samplerate'])):
            try:
                sd.check_input_settings(device=self.device, samplerate=rate, channels=1)
                return rate
            except Exception:
                continue
        raise RuntimeError('input device supports neither 16 kHz nor its default rate')

    def _cb(self, indata, frames, t, status):
        if status:
            self.dropped += 1
        self.audio_q.put(indata[:, 0].copy())

    # --- signal path (keep identical to training: see features.py)
    def _prep(self, x):
        x = x * self.gain
        if self.norm == 'peak':
            x = x / max(float(np.max(np.abs(x))), 1e-3) * 0.9
        elif self.norm == 'rms':
            x = x / max(float(np.sqrt(np.mean(x ** 2))), 1e-4) * 0.1
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def _dump(self, window, label, conf):
        if not self.dump_dir or time.time() - self._last_dump < 1.0:
            return
        if label in BACKGROUND or conf < 0.30:
            return
        self._last_dump = time.time()
        os.makedirs(self.dump_dir, exist_ok=True)
        path = os.path.join(self.dump_dir, f'{time.strftime("%H%M%S")}_{label}_{conf:.2f}.wav')
        with wave.open(path, 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(window, -1, 1) * 32767).astype('<i2').tobytes())

    def run(self):
        try:
            if self.source is not None:
                rate, stream = SR, contextlib.nullcontext()
            else:
                rate = self._pick_rate()
                blocksize = rate * self.stride_ms // 1000
                stream = sd.InputStream(samplerate=rate, channels=1, dtype='float32',
                                        blocksize=blocksize, device=self.device,
                                        callback=self._cb)
            with stream:
                while self.running:
                    try:
                        blocks = [self.audio_q.get(timeout=0.5)]
                    except queue.Empty:
                        continue
                    # drain any backlog so we always classify the NEWEST audio
                    while True:
                        try:
                            blocks.append(self.audio_q.get_nowait())
                        except queue.Empty:
                            break
                    new = resample(np.concatenate(blocks), rate, SR)
                    new = new[-CLIP_LEN:]
                    n = len(new)
                    self.ring = np.concatenate([self.ring[n:], new])
                    level = float(np.max(np.abs(new))) * self.gain

                    t0 = time.perf_counter()
                    window = self._prep(self.ring)
                    feat = mfcc(window)[None, ..., None].astype(np.float32)
                    probs = np.asarray(self.infer(feat))[0]
                    ms = (time.perf_counter() - t0) * 1000

                    self.hist.append(probs)
                    sm = np.mean(self.hist, axis=0)
                    i = int(sm.argmax())
                    top3 = [(self.labels[j], float(sm[j])) for j in np.argsort(sm)[::-1][:3]]
                    self._dump(window, self.labels[i], float(sm[i]))
                    self.out_q.put((self.labels[i], float(sm[i]), ms, level, top3))
        except Exception as e:                      # surfaced in the UI, not swallowed
            self.error = f'{type(e).__name__}: {e}'
            self.running = False


# ------------------------------------------------------------------ ui
class App:
    def __init__(self, root, fsm, q, listener, ptt=False):
        self.ptt = ptt
        self.fsm, self.q, self.listener = fsm, q, listener
        self.t0 = time.time()
        self.latencies = []
        self.events = []
        self.level = 0.0

        root.title('Edge Voice Assistant - live demo')
        root.configure(bg=BG)
        root.geometry('1000x700')
        self.root = root

        tk.Label(root, text='AI SPEECH-GUIDED EDGE VOICE ASSISTANT', bg=BG, fg=AMBER,
                 font=('Consolas', 11, 'bold')).pack(pady=(14, 0))
        tk.Label(root, text='offline  ·  on-device  ·  no network in the signal path',
                 bg=BG, fg=DIM, font=('Consolas', 9)).pack()

        body = tk.Frame(root, bg=BG); body.pack(fill='both', expand=True, padx=16, pady=12)
        left = tk.Frame(body, bg=BG); left.pack(side='left', fill='both', expand=True)
        right = tk.Frame(body, bg=BG); right.pack(side='right', fill='both', padx=(14, 0))

        self.state_lbl = tk.Label(left, text='IDLE', bg=PANEL, fg=FG,
                                  font=('Consolas', 26, 'bold'), pady=14)
        self.state_lbl.pack(fill='x')

        oled = tk.Frame(left, bg='#04131a', highlightbackground='#2b3942', highlightthickness=1)
        oled.pack(fill='x', pady=10)
        tk.Label(oled, text='OLED', bg='#04131a', fg=DIM,
                 font=('Consolas', 8)).pack(anchor='w', padx=8, pady=(5, 0))
        self.oled1 = tk.Label(oled, text='Say "Hey Machina"', bg='#04131a', fg='#5df2c8',
                              font=('Consolas', 15, 'bold'), anchor='w')
        self.oled1.pack(fill='x', padx=8)
        self.oled2 = tk.Label(oled, text='', bg='#04131a', fg='#5df2c8',
                              font=('Consolas', 11), anchor='w')
        self.oled2.pack(fill='x', padx=8, pady=(0, 8))

        hf = tk.Frame(left, bg=PANEL); hf.pack(fill='x', pady=(0, 10))
        tk.Label(hf, text='HEARD  (display only - never triggers hardware; grey = uncertain)', bg=PANEL, fg=DIM,
                 font=('Consolas', 8)).pack(anchor='w', padx=10, pady=(6, 0))
        self.heard = tk.Label(hf, text='—', bg=PANEL, fg=FG,
                              font=('Consolas', 17, 'bold'), anchor='w')
        self.heard.pack(fill='x', padx=10)
        self.outcome = tk.Label(hf, text='Outcome: -', bg=PANEL, fg=DIM,
                                font=('Consolas', 12, 'bold'), anchor='w', wraplength=520,
                                justify='left')
        self.outcome.pack(fill='x', padx=10, pady=(2, 0))
        self.conf_c = tk.Canvas(hf, height=12, bg='#243039', highlightthickness=0)
        self.conf_c.pack(fill='x', padx=10, pady=(4, 4))
        self.conf_txt = tk.Label(hf, text='confidence 0.00', bg=PANEL, fg=DIM,
                                 font=('Consolas', 9), anchor='w')
        self.conf_txt.pack(fill='x', padx=10)
        self.top3_txt = tk.Label(hf, text='', bg=PANEL, fg=DIM, font=('Consolas', 9), anchor='w')
        self.top3_txt.pack(fill='x', padx=10, pady=(0, 2))

        tk.Label(hf, text='MIC LEVEL  (red = too quiet, raise --gain or move closer)', bg=PANEL,
                 fg=DIM, font=('Consolas', 8)).pack(anchor='w', padx=10)
        self.level_c = tk.Canvas(hf, height=8, bg='#243039', highlightthickness=0)
        self.level_c.pack(fill='x', padx=10, pady=(2, 8))

        mf = tk.Frame(left, bg=PANEL); mf.pack(fill='x')
        tk.Label(mf, text='MACHINE OUTPUTS', bg=PANEL, fg=DIM,
                 font=('Consolas', 8)).pack(anchor='w', padx=10, pady=(6, 2))
        row = tk.Frame(mf, bg=PANEL); row.pack(fill='x', padx=10, pady=(0, 8))
        self.motor_c = tk.Canvas(row, width=92, height=92, bg=PANEL, highlightthickness=0)
        self.motor_c.pack(side='left')
        info = tk.Frame(row, bg=PANEL); info.pack(side='left', padx=14)
        self.relay_lbl = tk.Label(info, text='RELAY 1   OPEN', bg=PANEL, fg=DIM,
                                  font=('Consolas', 12, 'bold'), anchor='w')
        self.relay_lbl.pack(anchor='w')
        self.speed_lbl = tk.Label(info, text='SPEED  3/5    PWM duty 0', bg=PANEL, fg=FG,
                                  font=('Consolas', 12), anchor='w')
        self.speed_lbl.pack(anchor='w', pady=3)
        self.led_c = tk.Canvas(info, width=200, height=30, bg=PANEL, highlightthickness=0)
        self.led_c.pack(anchor='w')
        self.angle = 0.0

        sf = tk.Frame(right, bg=PANEL, width=330); sf.pack(fill='x')
        tk.Label(sf, text='SAFETY INPUTS  (hardwired)', bg=PANEL, fg=DIM,
                 font=('Consolas', 8)).pack(anchor='w', padx=10, pady=(6, 2))
        self.estop_lbl = tk.Label(sf, text='[E]  E-STOP      OK', bg=PANEL, fg=GREEN,
                                  font=('Consolas', 11, 'bold'), anchor='w')
        self.estop_lbl.pack(fill='x', padx=10)
        self.guard_lbl = tk.Label(sf, text='[G]  GUARD DOOR  CLOSED', bg=PANEL, fg=GREEN,
                                  font=('Consolas', 11, 'bold'), anchor='w')
        self.guard_lbl.pack(fill='x', padx=10, pady=(2, 2))
        tk.Label(sf, text='[R]  reset      [Q]  quit', bg=PANEL, fg=DIM,
                 font=('Consolas', 9), anchor='w').pack(fill='x', padx=10, pady=(0, 8))

        lf = tk.Frame(right, bg=PANEL); lf.pack(fill='both', expand=True, pady=(10, 0))
        tk.Label(lf, text='AUDIT LOG', bg=PANEL, fg=DIM,
                 font=('Consolas', 8)).pack(anchor='w', padx=10, pady=(6, 2))
        self.log = tk.Text(lf, bg='#121b21', fg=FG, font=('Consolas', 9), width=42,
                           height=18, bd=0, highlightthickness=0, wrap='word')
        self.log.pack(fill='both', expand=True, padx=10, pady=(0, 8))
        for tag, col in (('accepted', GREEN), ('rejected', RED), ('ignored', DIM),
                         ('prompt', AMBER), ('safety', RED), ('state', DIM)):
            self.log.tag_config(tag, foreground=col)

        self.stats = tk.Label(root, text='', bg=BG, fg=DIM, font=('Consolas', 9))
        self.stats.pack(pady=(0, 8))

        root.bind('<Key>', self.on_key)
        root.after(40, self.loop)

    def now(self):
        return int((time.time() - self.t0) * 1000)

    def on_key(self, e):
        k = e.char.lower()
        t = self.now()
        if k == 'e':
            evs = self.fsm.set_estop(not self.fsm.estop_tripped, t)
            self.render_events(evs)
            if not self.fsm.estop_tripped:
                self.push('E-stop released - press R to reset', 'state')
        elif k == 'g':
            self.render_events(self.fsm.set_interlock(not self.fsm.interlock_open, t))
            if not self.fsm.interlock_open:
                self.push('Guard door closed', 'state')
        elif k == 'r':
            self.render_events(self.fsm.reset(t))
        elif k == 'w' and self.ptt:
            self.render_events(self.fsm.manual_wake(t))
        elif k == 'q':
            self.listener.running = False
            self.root.destroy()

    def push(self, text, tag):
        self.log.insert('end', f"{time.strftime('%H:%M:%S')}  {text}\n", tag)
        self.log.see('end')

    def render_events(self, evs):
        for ev in evs:
            tag = ev.kind if ev.kind in ('accepted', 'rejected', 'prompt', 'safety') else 'state'
            txt = ev.message or ev.label
            if ev.label and ev.kind in ('accepted', 'rejected', 'prompt'):
                txt = f'{ev.label.upper():<12} {txt}'
            self.push(txt, tag)
            if ev.kind in ('accepted', 'prompt'):
                self.oled1.config(text=(ev.label or '').upper() or 'OK')
                self.oled2.config(text=ev.message[:34])
            elif ev.kind == 'rejected':
                self.oled1.config(text='REJECTED')
                self.oled2.config(text=ev.message[:34])
            elif ev.kind == 'safety':
                self.oled1.config(text=ev.label or 'SAFETY')
                self.oled2.config(text=ev.message[:34])
            self.events.append(ev)
            if ev.kind != 'state' or ev.outcome in ('wake', 'wake_manual', 'cooldown',
                                                     'cooldown_end', 'window_timeout'):
                txt2, kind = describe_outcome(ev)
                col = {'ok': GREEN, 'wait': AMBER, 'bad': RED, 'safety': RED}.get(kind, DIM)
                self.outcome.config(text='Outcome: ' + txt2, fg=col)

    def loop(self):
        if self.listener.error:
            self.push(f'AUDIO ERROR: {self.listener.error}', 'safety')
            self.listener.error = None

        self.render_events(self.fsm.tick(self.now()))

        # Process everything queued, but only paint the newest result.
        latest = None
        while True:
            try:
                latest_item = self.q.get_nowait()
            except queue.Empty:
                break
            label, conf, ms, level, top3 = latest_item
            self.latencies.append(ms)
            self.render_events(self.fsm.feed(label, conf, self.now()))
            latest = latest_item

        if latest:
            label, conf, ms, level, top3 = latest
            self.level = level
            thr = self.fsm.cfg.conf_threshold
            htxt, hkind = describe_heard(label, conf, thr, self.fsm.state.value)
            self.heard.config(text=htxt, fg={'heard': FG, 'uncertain': AMBER,
                                             'blocked': RED}.get(hkind, DIM))
            self.draw_conf(conf)
            self.conf_txt.config(text=f'confidence {conf:.2f}   ·   threshold {thr:.2f}   '
                                      f'·   inference {ms:.0f} ms')
            self.top3_txt.config(text='   '.join(f'{n} {p:.2f}' for n, p in top3))

        self.draw_level()
        self.render_panel()
        self.root.after(40, self.loop)

    def draw_conf(self, conf):
        c = self.conf_c
        w_total = max(c.winfo_width(), 1)
        c.delete('all')
        w = max(1, int(w_total * min(conf, 1.0)))
        colour = GREEN if conf >= self.fsm.cfg.conf_threshold else DIM
        c.create_rectangle(0, 0, w, 12, fill=colour, width=0)
        thr_x = int(w_total * self.fsm.cfg.conf_threshold)
        c.create_line(thr_x, 0, thr_x, 12, fill=AMBER, width=2)

    def draw_level(self):
        c = self.level_c
        w_total = max(c.winfo_width(), 1)
        c.delete('all')
        frac = min(self.level / 0.25, 1.0)
        colour = RED if self.level < 0.03 else (AMBER if self.level < 0.08 else GREEN)
        c.create_rectangle(0, 0, max(1, int(w_total * frac)), 8, fill=colour, width=0)

    def render_panel(self):
        s = self.fsm.status()
        colours = {'IDLE': DIM, 'LISTENING': BLUE, 'AWAIT_CONFIRM': AMBER,
                   'COOLDOWN': AMBER, 'LOCKOUT': RED}
        self.state_lbl.config(text=s['state'], fg=colours.get(s['state'], FG))

        if s['state'] == 'IDLE' and not s['motor_on']:
            self.oled1.config(text='Say "Hey Machina"')

        self.relay_lbl.config(text=f"RELAY 1   {'CLOSED' if s['relay_enable'] else 'OPEN'}",
                              fg=GREEN if s['relay_enable'] else DIM)
        self.speed_lbl.config(text=f"SPEED  {s['speed']}/5    PWM duty {s['duty']}")

        c = self.motor_c
        c.delete('all')
        c.create_oval(6, 6, 86, 86, outline='#39474f', width=2)
        if s['motor_on']:
            self.angle += 0.08 * s['speed']
        for k in range(3):
            a = self.angle + k * 2 * math.pi / 3
            c.create_line(46, 46, 46 + 34 * math.cos(a), 46 + 34 * math.sin(a),
                          fill=GREEN if s['motor_on'] else '#39474f', width=4)
        c.create_oval(40, 40, 52, 52, fill=GREEN if s['motor_on'] else '#39474f', width=0)

        lc = self.led_c
        lc.delete('all')
        st = s['state']
        leds = [(GREEN, st == 'IDLE' and not s['estop']),
                (BLUE, st in ('LISTENING', 'AWAIT_CONFIRM')),
                (RED, st == 'LOCKOUT' or s['estop'])]
        for i, (col, on) in enumerate(leds):
            x = 8 + i * 34
            lc.create_oval(x, 6, x + 20, 26, fill=col if on else '#243039', width=0)

        self.estop_lbl.config(text=f"[E]  E-STOP      {'TRIPPED' if s['estop'] else 'OK'}",
                              fg=RED if s['estop'] else GREEN)
        self.guard_lbl.config(
            text=f"[G]  GUARD DOOR  {'OPEN' if s['interlock_open'] else 'CLOSED'}",
            fg=RED if s['interlock_open'] else GREEN)

        if self.latencies:
            arr = np.array(self.latencies[-200:])
            acc = sum(1 for e in self.events if e.kind == 'accepted')
            rej = sum(1 for e in self.events if e.kind == 'rejected')
            self.stats.config(text=f'inference p95 {np.percentile(arr, 95):.0f} ms   ·   '
                                   f'windows {len(self.latencies)}   ·   '
                                   f'accepted {acc}   ·   rejected {rej}   ·   '
                                   f'dropped audio blocks {self.listener.dropped}   ·   '
                                   f'uptime {int(time.time()-self.t0)} s')


def load_infer():
    """Load model + labels, check they agree, return (labels, infer(np)->probs).
    Shared by live_demo.py and live_demo_hw.py so both use the same signal path."""
    if not os.path.exists(MODEL_PATH):
        sys.exit(f'Model not found at {MODEL_PATH}\nRun: python tools/train_model.py')
    labels = json.load(open(LABELS_PATH))
    print('loading model...')
    import tensorflow as tf
    from tensorflow import keras
    model = keras.models.load_model(MODEL_PATH)
    n_out = int(model.output_shape[-1])
    if n_out != len(labels):
        sys.exit(f'labels.json has {len(labels)} entries but the model outputs {n_out}. '
                 f'Retrain or fix models/labels.json.')

    @tf.function(reduce_retracing=True)
    def infer(x):
        return model(x, training=False)

    infer(tf.zeros((1,) + tuple(INPUT_SHAPE), tf.float32))          # warm-up / trace once
    return labels, (lambda x: infer(tf.constant(x)).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threshold', type=float, default=0.70,
                    help='confidence threshold on the SMOOTHED probability')
    ap.add_argument('--device', type=int, default=None, help='input device index')
    ap.add_argument('--list-devices', action='store_true')
    ap.add_argument('--gain', type=float, default=1.0, help='software mic gain')
    ap.add_argument('--norm', choices=['none', 'peak', 'rms'], default='none',
                    help='per-window normalisation; must match how training clips were scaled')
    ap.add_argument('--stride-ms', type=int, default=100, help='hop between classifications')
    ap.add_argument('--smooth', type=int, default=3, help='average probabilities over N windows')
    ap.add_argument('--votes', type=int, default=Config.vote_n,
                    help='N of the last 5 windows that must agree (default 3, matches firmware)')
    ap.add_argument('--cmd-window-ms', type=int, default=Config.cmd_window_ms,
                    help='how long the system listens for a command after the wake word')
    ap.add_argument('--confirm-ms', type=int, default=Config.confirm_timeout_ms,
                    help='how long CONFIRM/CANCEL is accepted after a START/RESUME prompt')
    ap.add_argument('--ptt', action='store_true',
                    help='allow key W as push-to-talk wake (logged as manual wake, off by default)')
    ap.add_argument('--dump', default=None, metavar='DIR',
                    help='save the 1 s windows the model reacted to, as wav files')
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    labels, infer_np = load_infer()
    print(f'ready - threshold {args.threshold:.2f}, {len(labels)} classes, '
          f'stride {args.stride_ms} ms, smoothing {args.smooth}')

    q = queue.Queue()
    fsm = IntentFSM(cfg=Config(conf_threshold=args.threshold, vote_n=args.votes,
                               cmd_window_ms=args.cmd_window_ms,
                               confirm_timeout_ms=args.confirm_ms))
    listener = Listener(infer_np, labels, q, device=args.device,
                        gain=args.gain, norm=args.norm, stride_ms=args.stride_ms,
                        smooth=args.smooth, dump_dir=args.dump)
    listener.start()

    root = tk.Tk()
    App(root, fsm, q, listener, ptt=args.ptt)
    root.mainloop()
    listener.running = False

    out = os.path.join(ROOT, 'models', 'demo_audit_log.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(fsm.log, open(out, 'w'), indent=2)
    print(f'audit log -> {out}  ({len(fsm.log)} events)')


if __name__ == '__main__':
    main()