"""Headless UI smoke test (needs tkinter + a display, e.g. xvfb-run). Not collected by
pytest. Stubs sounddevice and the model: feeds scripted (label, conf) results through the
REAL App/FSM and checks what the operator would read.

    xvfb-run -a python tests/ui_smoke.py [screenshot.png]
"""
import os
import queue
import sys
import types

sys.modules.setdefault('sounddevice', types.ModuleType('sounddevice'))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'demo')]

import tkinter as tk                      # noqa: E402
from intent_fsm import IntentFSM, Config  # noqa: E402
import live_demo                          # noqa: E402


class FakeListener:
    running, error, dropped = True, None, 0


def push(q, label, conf, n=1):
    for _ in range(n):
        q.put((label, conf, 4.0, 0.3, [(label, conf), ('_unknown', 0.1), ('_silence', 0.05)]))


def pump(app, root, ms=300):
    import time
    end = time.time() + ms / 1000
    while time.time() < end:
        root.update()
        time.sleep(0.01)


def main():
    root = tk.Tk()
    q = queue.Queue()
    fsm = IntentFSM(cfg=Config(conf_threshold=0.7))
    app = live_demo.App(root, fsm, q, FakeListener(), ptt=True)
    calls = []
    real_feed = fsm.feed
    texts = {}

    def show(step):
        pump(app, root)
        texts[step] = (app.heard.cget('text'), app.outcome.cget('text'))
        print(f'{step:<26} heard="{texts[step][0]}"  outcome="{texts[step][1]}"')

    push(q, '_silence', 0.95); show('silence')
    push(q, 'start', 0.95); show('command before wake')
    push(q, 'start', 0.50); show('low confidence')
    push(q, '_unknown', 0.9); show('unknown')
    push(q, 'hey_machina', 0.95, 4); show('wake word')
    push(q, 'start', 0.95, 4); show('start -> prompt')
    assert fsm.state.value == 'AWAIT_CONFIRM' and not fsm.machine.motor_on
    assert 'WAITING' in app.outcome.cget('text')
    push(q, 'confirm', 0.95, 4); show('confirm -> accepted')
    assert fsm.machine.motor_on and 'ACCEPTED' in app.outcome.cget('text')
    # cancel path
    fsm.machine.motor_on = False; fsm._refractory_until_ms = 0
    app.t0 -= 5                                                     # move the clock on
    push(q, 'hey_machina', 0.95, 4); pump(app, root)
    push(q, 'start', 0.95, 4); pump(app, root)
    push(q, 'cancel', 0.95, 4); show('cancel')
    assert 'CANCELLED' in app.outcome.cget('text') and not fsm.machine.motor_on
    # E-stop lockout: voice ignored, PTT refused
    app.on_key(types.SimpleNamespace(char='e')); pump(app, root, 100)
    push(q, 'start', 0.99, 4); show('E-stop engaged')
    assert 'Locked out' in app.heard.cget('text') and not fsm.machine.motor_on
    app.on_key(types.SimpleNamespace(char='w')); pump(app, root, 100)
    assert fsm.state.value == 'LOCKOUT'
    app.on_key(types.SimpleNamespace(char='r')); pump(app, root, 100)   # refused: still engaged
    assert fsm.state.value == 'LOCKOUT'
    print('\nUI smoke test: OK')
    if len(sys.argv) > 1:
        root.update()
        os.system(f'import -window root {sys.argv[1]} 2>/dev/null || xwd -root -silent | convert xwd:- {sys.argv[1]}')
    root.destroy()


main()
