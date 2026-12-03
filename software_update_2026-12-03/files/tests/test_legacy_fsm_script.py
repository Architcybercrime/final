import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [os.path.join(HERE, 'test_fsm.py'), os.path.join(HERE, '..', 'tools', 'test_fsm.py')]


def test_original_31_check_safety_script_passes():
    script = next((p for p in CANDIDATES if os.path.isfile(p)), None)
    if script is None:
        pytest.skip('test_fsm.py not found in tests/ or tools/')
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    assert ' 0 failed' in r.stdout, r.stdout[-500:]
