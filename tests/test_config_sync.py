"""Python FSM, firmware config.h and edge_actuator.ino must agree."""
import os
import re
import ast
import intent_fsm
from intent_fsm import Config, Machine

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def find(name):
    """Locate a file anywhere in the project (Arduino keeps sketches in same-named folders)."""
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in ('.venv', 'venv', '.git') and not x.startswith('_backup')]
        if name in files:
            return os.path.join(d, name)
    return None


_cfg, _ino = find('config.h'), find('edge_actuator.ino')
if not (_cfg and _ino):
    pytest.skip('config.h / edge_actuator.ino not found in project', allow_module_level=True)
CFG, INO = open(_cfg).read(), open(_ino).read()


def define(name):
    m = re.search(rf'^#define\s+{name}\s+([^\s/]+)', CFG, re.M)
    assert m, f'{name} missing from config.h'
    return m.group(1)


def ino_const(name):
    m = re.search(rf'{name}\s*=\s*(\d+)', INO)
    assert m, f'{name} missing from edge_actuator.ino'
    return int(m.group(1))


def test_decision_constants():
    c = Config()
    assert float(define('CONF_THRESHOLD').rstrip('f')) == c.conf_threshold
    assert int(define('VOTE_N')) == c.vote_n
    assert int(define('VOTE_M')) == c.vote_m
    assert int(define('CMD_WINDOW_MS')) == c.cmd_window_ms
    assert int(define('CONFIRM_TIMEOUT_MS')) == c.confirm_timeout_ms
    assert int(define('REFRACTORY_MS')) == c.refractory_ms
    assert int(define('MAX_REJECTS')) == c.max_rejects
    assert int(define('COOLDOWN_MS')) == c.cooldown_ms
    assert (int(define('SPEED_MIN')), int(define('SPEED_MAX')), int(define('SPEED_DEFAULT'))) == \
        (c.speed_min, c.speed_max, c.speed_default)


def test_duty_table_three_way():
    cfg_tbl = ast.literal_eval(re.search(r'SPEED_DUTY_TABLE\s+(\{[^}]*\})', CFG).group(1)
                               .replace('{', '[').replace('}', ']'))
    ino_tbl = [int(x) for x in re.search(r'DUTY\[6\]\s*=\s*\{([^}]*)\}', INO).group(1).split(',')]
    m = Machine(motor_on=True)
    py_tbl = [0]
    for s in range(1, 6):
        m.speed = s
        py_tbl.append(m.duty())
    assert cfg_tbl == ino_tbl == py_tbl


def test_pins_match_firmware():
    pairs = {'RELAY_1_PIN': 'PIN_RELAY', 'MOTOR_IN1_PIN': 'PIN_IN1', 'MOTOR_IN2_PIN': 'PIN_IN2',
             'MOTOR_ENA_PIN': 'PIN_ENA', 'BUZZER_PIN': 'PIN_BUZZ', 'LED_R_PIN': 'PIN_LED_R',
             'LED_G_PIN': 'PIN_LED_G', 'LED_B_PIN': 'PIN_LED_B', 'ESTOP_PIN': 'PIN_ESTOP',
             'BTN_RESET_PIN': 'PIN_RESET', 'GUARD_PIN': 'PIN_GUARD',
             'OLED_SDA_PIN': 'PIN_SDA', 'OLED_SCL_PIN': 'PIN_SCL'}
    for c_name, i_name in pairs.items():
        assert int(define(c_name)) == ino_const(i_name), c_name


def test_no_strapping_pins_used():
    used = [int(define(n)) for n in re.findall(r'^#define\s+(\w+_PIN)\s', CFG, re.M)]
    assert not ({0, 2, 5, 12, 15} & set(used))


def test_serial_and_watchdog_match():
    assert int(define('SERIAL_BAUD')) == int(re.search(r'Serial\.begin\((\d+)\)', INO).group(1))
    assert int(define('HOST_WATCHDOG_MS')) == int(re.search(r'lastHostMs\s*>\s*(\d+)', INO).group(1))


def test_relay_is_active_low_in_both():
    assert define('RELAY_ACTIVE_LOW') == '1'
    assert re.search(r'digitalWrite\(PIN_RELAY,\s*LOW\)', INO)            # energise = LOW


def test_firmware_refuses_motion_when_unsafe():
    m = re.search(r'if \(speed <= 0 \|\| latched \|\| btnEstop\.active \|\| !guardClosed\) \{ motorOff\(\); return; \}', INO)
    assert m, 'motorRun must refuse when latched / E-stop / guard open'


def test_vocabulary_is_frozen_and_consistent():
    assert intent_fsm.COMMANDS == ['start', 'halt', 'pause', 'resume', 'faster', 'slower',
                                   'confirm', 'cancel']
    assert intent_fsm.WAKE == 'hey_machina'
    assert intent_fsm.REQUIRES_CONFIRM == {'start', 'resume'}
    assert intent_fsm.BLOCKED_BY_INTERLOCK == {'start', 'resume', 'faster'}
    for name in ('CMD_START', 'CMD_HALT', 'CMD_PAUSE', 'CMD_RESUME', 'CMD_FASTER',
                 'CMD_SLOWER', 'CMD_CONFIRM', 'CMD_CANCEL', 'CMD_UNKNOWN', 'CMD_SILENCE'):
        assert name in CFG
