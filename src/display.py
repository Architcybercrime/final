"""
display.py - pure text logic for the live "Heard / outcome" panel.

No tkinter, audio or model imports, so it is unit-tested on any machine.
Nothing here can actuate hardware: it only turns (label, confidence, state)
and FSM events into words for the operator. Actuation happens only inside
IntentFSM, after wake gate, threshold, voting, confirm and interlock.
"""

BACKGROUND_SILENCE = '_silence'
BACKGROUND_UNKNOWN = '_unknown'
WAKE = 'hey_machina'


def pretty(label):
    return 'HEY MACHINA' if label == WAKE else label.upper()


def describe_heard(label, conf, threshold, state):
    """Return (text, kind). kind: heard | uncertain | none | blocked.

    'heard' means the model is confident about a vocabulary word. It is a
    DISPLAY state only: the FSM still decides whether anything happens.
    """
    if state == 'LOCKOUT':
        return 'Locked out - E-stop engaged, voice ignored', 'blocked'
    if state == 'COOLDOWN':
        return 'Cooling down after repeated rejects - voice ignored', 'blocked'
    if label == BACKGROUND_SILENCE:
        return 'Listening...  (silence)', 'none'
    if label == BACKGROUND_UNKNOWN:
        return 'Heard: unknown sound - no action', 'none'
    if conf < threshold:
        return (f'Uncertain: {pretty(label)}?  {conf:.2f} < {threshold:.2f} - no action',
                'uncertain')
    text = f'Heard: {pretty(label)}   ({conf:.2f})'
    if state == 'IDLE' and label != WAKE:
        text += '   - say "Hey Machina" first'
    return text, 'heard'


def describe_outcome(ev):
    """Return (text, kind) for an FSM Event / audit dict. kind: ok | wait |
    bad | info | safety. Unknown outcomes fall back to the event message."""
    get = (lambda k: ev.get(k, '')) if isinstance(ev, dict) else (lambda k: getattr(ev, k, ''))
    outcome, label, msg = get('outcome'), get('label'), get('message')
    name = pretty(label) if label else ''
    if outcome == 'accepted':
        return f'ACCEPTED: {name} - {msg}', 'ok'
    if outcome == 'awaiting_confirm':
        return f'WAITING FOR CONFIRMATION: {name} - say CONFIRM or CANCEL', 'wait'
    if outcome == 'cancelled':
        return f'CANCELLED: {name} - nothing happened', 'info'
    if outcome in ('wake', 'wake_manual'):
        return 'LISTENING for a command', 'wait'
    if outcome == 'confirm_timeout':
        return f'REJECTED: {name} - no confirmation, discarded', 'bad'
    if outcome in ('command_before_wake', 'low_confidence_wake'):
        return f'IGNORED: {msg}', 'info'
    if outcome in ('lockout', 'interlock_stop', 'reset_refused'):
        return f'SAFETY: {msg}', 'safety'
    if get('kind') == 'rejected':
        return f'REJECTED: {name} - {msg}', 'bad'
    return msg or outcome, 'info'
