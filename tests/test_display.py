from display import describe_heard, describe_outcome


def test_confident_word_is_shown_as_heard():
    t, k = describe_heard('start', 0.93, 0.7, 'LISTENING')
    assert t.startswith('Heard: START') and k == 'heard'


def test_below_threshold_is_uncertain_not_heard():
    t, k = describe_heard('start', 0.55, 0.7, 'LISTENING')
    assert 'Uncertain' in t and 'no action' in t and k == 'uncertain'
    assert not t.startswith('Heard')


def test_unknown_and_silence_are_no_action():
    assert describe_heard('_unknown', 0.99, 0.7, 'IDLE')[1] == 'none'
    assert 'silence' in describe_heard('_silence', 0.99, 0.7, 'IDLE')[0]


def test_command_before_wake_tells_operator_to_wake_first():
    t, _ = describe_heard('start', 0.95, 0.7, 'IDLE')
    assert 'Hey Machina' in t


def test_lockout_and_cooldown_say_voice_is_ignored():
    assert describe_heard('start', 0.99, 0.7, 'LOCKOUT')[1] == 'blocked'
    assert describe_heard('start', 0.99, 0.7, 'COOLDOWN')[1] == 'blocked'


def test_outcomes():
    mk = lambda **k: dict(dict(kind='', label='', message='', outcome=''), **k)  # noqa: E731
    assert describe_outcome(mk(kind='accepted', outcome='accepted', label='halt', message='m'))[1] == 'ok'
    t, k = describe_outcome(mk(kind='prompt', outcome='awaiting_confirm', label='start'))
    assert k == 'wait' and 'CONFIRM' in t
    assert describe_outcome(mk(kind='rejected', outcome='cancelled', label='start'))[0].startswith('CANCELLED')
    assert describe_outcome(mk(kind='rejected', outcome='rejected_interlock', label='start',
                               message='Guard door open - refused'))[1] == 'bad'
    assert describe_outcome(mk(kind='ignored', outcome='command_before_wake', message='x'))[1] == 'info'
    assert describe_outcome(mk(kind='safety', outcome='lockout', message='E'))[1] == 'safety'
