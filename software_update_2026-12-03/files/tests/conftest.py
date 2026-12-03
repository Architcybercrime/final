import os
import sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
collect_ignore = ['test_fsm.py']   # standalone script; run via test_legacy_fsm_script.py
