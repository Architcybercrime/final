"""Safety-relevant behaviour added/fixed for the real hardware rig."""
from intent_fsm import IntentFSM, Config, State

HI = 0.97


def feed_n(fsm, label, t, n=None, conf=HI, step=100):
    n = n or fsm.cfg.vote_n
    out = []
    for _ in range(n):
        out += fsm.feed(label, conf, t)
        t += step
    return out, t


def run_to_motor(fsm, t=0, echoes=0):
    _, t = feed_n(fsm, 'hey_machina', t)
    _, t = feed_n(fsm, 'start', t + 100)
    for _ in range(echoes):                      # overlapping windows hear 'start' again
        fsm.feed('start', HI, t); t += 100
    _, t = feed_n(fsm, 'confirm', t + 100)
    return t


def test_default_vote_n_matches_firmware_and_spec():
    assert Config().vote_n == 3 and Config().vote_m == 5


def test_single_window_never_acts():
    f = IntentFSM()
    f.feed('hey_machina', HI, 0)
    assert f.state is State.IDLE


def test_echo_of_start_after_prompt_is_not_a_rejection():
    f = IntentFSM()
    run_to_motor(f, echoes=4)
    assert f.machine.motor_on
    assert not [e for e in f.log if e['outcome'].startswith('rejected')]


def test_other_word_while_awaiting_confirm_still_rejects():
    f = IntentFSM()
    _, t = feed_n(f, 'hey_machina', 0)
    _, t = feed_n(f, 'start', t + 100)
    feed_n(f, 'faster', t + 100)
    assert f.state is State.IDLE and not f.machine.motor_on
    assert f.log[-1]['outcome'] == 'rejected_not_confirm'


def test_start_without_confirm_never_runs_motor():
    f = IntentFSM()
    _, t = feed_n(f, 'hey_machina', 0)
    feed_n(f, 'start', t + 100)
    f.tick(t + 10_000)
    assert not f.machine.motor_on and f.state is State.IDLE


def test_confirm_rechecks_guard_at_actuation():
    f = IntentFSM()
    _, t = feed_n(f, 'hey_machina', 0)
    _, t = feed_n(f, 'start', t + 100)
    f.set_interlock(True, t)                     # door opened after the prompt
    feed_n(f, 'confirm', t + 100)
    assert not f.machine.motor_on


def test_halt_deenergises_immediately_and_needs_no_confirm():
    f = IntentFSM()
    t = run_to_motor(f)
    _, t = feed_n(f, 'hey_machina', t + 2000)
    feed_n(f, 'halt', t + 100)
    assert not f.machine.motor_on and not f.machine.relay_enable


def test_estop_cannot_be_overridden_by_reset_or_voice():
    f = IntentFSM()
    t = run_to_motor(f)
    f.set_estop(True, t)
    assert f.state is State.LOCKOUT and not f.machine.motor_on
    assert f.reset(t + 10)[0].outcome == 'reset_refused'      # still engaged
    assert f.state is State.LOCKOUT
    t2 = t + 5000
    _, t2 = feed_n(f, 'hey_machina', t2)
    _, t2 = feed_n(f, 'start', t2 + 100)
    feed_n(f, 'confirm', t2 + 100)
    assert not f.machine.motor_on                              # voice ignored in lockout
    f.set_estop(False, t2 + 1000)                              # released: still locked
    assert f.state is State.LOCKOUT
    f.reset(t2 + 1100)
    assert f.state is State.IDLE


def test_manual_wake_opens_window_only_when_idle():
    f = IntentFSM()
    assert f.manual_wake(0)[0].outcome == 'wake_manual' and f.state is State.LISTENING
    assert not f.machine.motor_on                              # a wake never moves anything


def test_manual_wake_cannot_override_estop_lockout_or_cooldown():
    f = IntentFSM()
    f.set_estop(True, 0)
    assert f.manual_wake(10)[0].outcome == 'manual_wake_refused'
    assert f.state is State.LOCKOUT
    f2 = IntentFSM()
    f2.state = State.COOLDOWN
    assert f2.manual_wake(10)[0].outcome == 'manual_wake_refused'
    assert f2.state is State.COOLDOWN


def test_manual_wake_is_audited_distinctly():
    f = IntentFSM()
    f.manual_wake(5)
    assert f.log[-1]['outcome'] == 'wake_manual'


def test_ignored_events_are_throttled_and_votes_cleared():
    f = IntentFSM()
    n = 0
    for i in range(60):                          # 6 s of someone saying 'start' with no wake
        n += len([e for e in f.feed('start', HI, i * 100) if e.kind == 'ignored'])
    assert 1 <= n <= 7                           # not one per window
    assert not f.machine.motor_on


def test_command_before_wake_never_actuates():
    f = IntentFSM()
    for c in ('start', 'resume', 'faster', 'halt', 'confirm'):
        feed_n(f, c, 0)
    assert not f.machine.motor_on and f.state is State.IDLE


def test_low_confidence_unknown_silence_take_no_action():
    f = IntentFSM()
    _, t = feed_n(f, 'hey_machina', 0)
    for lab, conf in (('start', 0.40), ('_unknown', 0.99), ('_silence', 0.99), ('start', 0.84)):
        feed_n(f, lab, t + 100, n=6, conf=conf)
    assert not f.machine.motor_on and f.state in (State.LISTENING, State.IDLE)


def test_conflicting_predictions_do_not_reach_quorum():
    f = IntentFSM()
    _, t = feed_n(f, 'hey_machina', 0)
    for k in range(10):
        f.feed(('start', 'halt', 'pause')[k % 3], HI, t + 100 * k)   # no label gets 3 of 5
    assert not f.machine.motor_on and f.state is State.LISTENING


def test_hardware_fault_stops_and_never_restarts():
    f = IntentFSM()
    t = run_to_motor(f)
    ev = f.hardware_fault('x', t + 10)
    assert ev[0].kind == 'safety' and not f.machine.motor_on and not f.machine.relay_enable
    f.tick(t + 20000)
    assert not f.machine.motor_on


def test_hardware_fault_does_not_clear_lockout():
    f = IntentFSM()
    f.set_estop(True, 0)
    f.hardware_fault('x', 10)
    assert f.state is State.LOCKOUT
