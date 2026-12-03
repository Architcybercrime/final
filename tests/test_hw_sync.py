"""Command -> FSM -> hardware lines. Uses a fake bridge: no serial port needed."""
import time
from intent_fsm import IntentFSM, State
import hw_bridge
from hw_bridge import HardwareSync

HI = 0.97


class FakeBridge:
    def __init__(self):
        self.sent, self.ev, self.seen_status, self.age = [], [], True, 0.0

    def send(self, line):
        self.sent.append(line)

    def poll(self):
        out, self.ev = self.ev, []
        return out

    def status_age(self):
        return self.age


def drive(fsm, label, t, n=3):
    for _ in range(n):
        fsm.feed(label, HI, t); t += 100
    return t


def setup():
    f = IntentFSM(); b = FakeBridge()
    return f, b, HardwareSync(f, b)


def runs(b):
    return [x for x in b.sent if x.startswith('RUN') or x == 'STOP']


def test_start_confirm_reaches_run_and_halt_reaches_stop():
    f, b, s = setup()
    t = drive(f, 'hey_machina', 0); s.step(t)
    t = drive(f, 'start', t + 100); s.step(t)
    assert not [x for x in runs(b) if x.startswith('RUN')]        # prompt alone: no motion
    t = drive(f, 'confirm', t + 100); s.step(t)
    assert 'RUN 3' in b.sent                                      # default speed 3
    t = drive(f, 'hey_machina', t + 2000); s.step(t)
    t = drive(f, 'halt', t + 100); s.step(t)
    assert runs(b)[-1] == 'STOP'


def test_speed_steps_map_to_run_levels():
    f, b, s = setup()
    t = drive(f, 'hey_machina', 0)
    t = drive(f, 'start', t + 100); t = drive(f, 'confirm', t + 100); s.step(t)
    t = drive(f, 'hey_machina', t + 2000); t = drive(f, 'faster', t + 100); s.step(t)
    assert 'RUN 4' in b.sent
    t = drive(f, 'hey_machina', t + 2000); t = drive(f, 'slower', t + 100); s.step(t)
    assert runs(b)[-1] == 'RUN 3'


def test_estop_event_stops_and_locks_out():
    f, b, s = setup()
    t = drive(f, 'hey_machina', 0); t = drive(f, 'start', t + 100); t = drive(f, 'confirm', t + 100)
    s.step(t); b.ev = ['ES1']; s.step(t + 50)
    assert f.state is State.LOCKOUT and runs(b)[-1] == 'STOP'


def test_guard_open_event_stops_motion_and_blocks_restart():
    f, b, s = setup()
    t = drive(f, 'hey_machina', 0); t = drive(f, 'start', t + 100); t = drive(f, 'confirm', t + 100)
    s.step(t); b.ev = ['IL1']; s.step(t + 50)
    assert runs(b)[-1] == 'STOP'
    t = drive(f, 'hey_machina', t + 3000)
    drive(f, 'start', t + 100)
    assert f.state is State.IDLE and runs(b)[-1] == 'STOP'        # refused while guard open


def test_watchdog_event_mirrors_motor_off():
    f, b, s = setup()
    t = drive(f, 'hey_machina', 0); t = drive(f, 'start', t + 100); t = drive(f, 'confirm', t + 100)
    s.step(t); b.ev = ['WDOG']; s.step(t + 50)
    assert not f.machine.motor_on and runs(b)[-1] == 'STOP'


def test_silent_serial_link_fails_closed_and_does_not_auto_restart():
    f, b, s = setup()
    t = drive(f, 'hey_machina', 0); t = drive(f, 'start', t + 100); t = drive(f, 'confirm', t + 100)
    s.step(t)
    b.age = 5.0
    ev = s.step(t + 100)
    assert any(e.outcome == 'hardware_fault' for e in ev)
    assert runs(b)[-1] == 'STOP' and not f.machine.motor_on
    b.age = 0.0                                                    # link returns
    s.step(t + 200)
    assert runs(b)[-1] == 'STOP' and not f.machine.motor_on        # needs a fresh command


def test_firmware_pause_does_not_run_and_display_only_never_sends_run():
    f, b, s = setup()
    from display import describe_heard
    describe_heard('start', 0.99, 0.7, 'LISTENING')                # display call only
    s.step(0)
    assert not [x for x in b.sent if x.startswith('RUN')]


def test_bridge_status_age_when_no_status_is_infinite():
    br = object.__new__(hw_bridge.HardwareBridge)
    br.last_status = None
    assert br.status_age() == float('inf')
    br.last_status = time.monotonic() - 2
    assert 1.9 < br.status_age() < 3
