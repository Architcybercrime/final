"""
live_demo_hw.py - the live demo, now driving the real ESP32 hardware.

    python demo/live_demo_hw.py --port COM3
    python demo/live_demo_hw.py --port COM3 --mic esp32     # INMP441 as the microphone
    python demo/live_demo_hw.py --port COM5 --no-voice      # keyboard-injected commands only

Keys (click the window first): E/G/R/Q as before, plus injected recognition for backup:
    1 wake  2 start  3 confirm  4 halt  5 pause  6 resume  7 faster  8 slower  9 cancel
Injected commands go through the SAME safety FSM and the SAME hardware. Only the
microphone->model step is skipped. Say so if you use it.
"""
import argparse
import json
import os
import queue
import sys
import tkinter as tk

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from live_demo import App, Listener, load_infer                # noqa: E402
from intent_fsm import IntentFSM, Config, Tone                 # noqa: E402
from hw_bridge import HardwareBridge, HardwareSync             # noqa: E402

TONE_CODE = {Tone.ACCEPT: 'A', Tone.REJECT: 'R', Tone.PROMPT: 'P',
             Tone.BOUNDARY: 'K', Tone.LOCKOUT: 'L'}
KEYMAP = {'1': 'hey_machina', '2': 'start', '3': 'confirm', '4': 'halt', '5': 'pause',
          '6': 'resume', '7': 'faster', '8': 'slower', '9': 'cancel'}


class NullListener:
    running = True
    error = None


class HwApp(App):
    def __init__(self, root, fsm, q, listener, bridge, ptt=False):
        super().__init__(root, fsm, q, listener, ptt=ptt)
        self.bridge = bridge
        self.sync = HardwareSync(fsm, bridge)

    def render_events(self, evs):
        super().render_events(evs)
        for ev in evs:
            code = TONE_CODE.get(ev.tone)
            if code:
                self.bridge.send('BEEP ' + code)
            if ev.message:
                self.sync.message = ev.message

    def render_panel(self):
        super().render_panel()
        evs = self.sync.step(self.now())
        if evs:
            self.render_events(evs)

    def on_key(self, e):
        k = (e.char or '').lower()
        if k in KEYMAP:
            for _ in range(self.fsm.cfg.vote_n):
                self.render_events(self.fsm.feed(KEYMAP[k], 0.99, self.now()))
            self.push('[keyboard] injected "%s"' % KEYMAP[k], 'state')
            return
        super().on_key(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', required=True, help='e.g. COM5')
    ap.add_argument('--threshold', type=float, default=0.80)
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--no-voice', action='store_true')
    ap.add_argument('--mic', choices=['laptop', 'esp32'], default='laptop',
                    help='audio source: laptop microphone, or the INMP441 on the ESP32 (USB serial)')
    ap.add_argument('--votes', type=int, default=Config.vote_n,
                    help='N of last 5 windows that must agree (default 3 = firmware)')
    ap.add_argument('--cmd-window-ms', type=int, default=Config.cmd_window_ms)
    ap.add_argument('--confirm-ms', type=int, default=Config.confirm_timeout_ms)
    ap.add_argument('--gain', type=float, default=1.0)
    ap.add_argument('--norm', choices=['none', 'peak', 'rms'], default='none')
    ap.add_argument('--stride-ms', type=int, default=100)
    ap.add_argument('--smooth', type=int, default=3)
    ap.add_argument('--ptt', action='store_true', help='allow key W push-to-talk wake')
    ap.add_argument('--dump', default=None, metavar='DIR')
    args = ap.parse_args()

    q = queue.Queue()
    print('opening', args.port, '...')
    bridge = HardwareBridge(args.port)
    if args.no_voice:
        listener = NullListener()
    else:
        labels, infer_np = load_infer()
        source = None
        if args.mic == 'esp32':
            bridge.mic(True)
            source = bridge
            print('audio source: INMP441 on the ESP32 (streamed over USB serial)')
        listener = Listener(infer_np, labels, q, device=args.device, gain=args.gain,
                            norm=args.norm, stride_ms=args.stride_ms, smooth=args.smooth,
                            dump_dir=args.dump, source=source)
        listener.start()

    fsm = IntentFSM(cfg=Config(conf_threshold=args.threshold, vote_n=args.votes,
                               cmd_window_ms=args.cmd_window_ms,
                               confirm_timeout_ms=args.confirm_ms))

    root = tk.Tk()
    HwApp(root, fsm, q, listener, bridge, ptt=args.ptt)
    root.mainloop()
    listener.running = False
    bridge.mic(False)
    bridge.close()
    out = os.path.join(ROOT, 'models', 'demo_audit_log_hw.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(fsm.log, open(out, 'w'), indent=2)
    print('audit log ->', out)


if __name__ == '__main__':
    main()
