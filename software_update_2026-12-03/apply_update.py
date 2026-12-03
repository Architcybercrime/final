r"""Apply the 3 Dec 2026 software update to your project.

Run from your PROJECT FOLDER (the one containing src, demo, tools):
    python path\to\update\apply_update.py            # preview only, changes nothing
    python path\to\update\apply_update.py --apply    # backs up replaced files, then copies

Every file it replaces is first copied to  _backup_before_update_<time>\ . It never touches
data\, models\, record_live.py, replay_live.py or your own tests\test_fsm.py.
"""
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'files')
ROOT = os.getcwd()
APPLY = '--apply' in sys.argv
FLEXIBLE = ('config.h', 'diagnosis.md', 'pin_map.md')     # use wherever you already keep them
SKIP_DIRS = {'.venv', 'venv', '.git', 'node_modules'}


def find_existing(name):
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith('_backup')]
        if name in files:
            return os.path.join(d, name)
    return None


def main():
    if not all(os.path.isdir(os.path.join(ROOT, d)) for d in ('src', 'demo', 'tools')):
        sys.exit('Run this from your project folder (it must contain src, demo and tools).')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    backup = os.path.join(ROOT, f'_backup_before_update_{stamp}')
    n_new = n_rep = 0
    for d, _, files in os.walk(SRC):
        for f in files:
            src = os.path.join(d, f)
            rel = os.path.relpath(src, SRC)
            dest = os.path.join(ROOT, rel)
            if f in FLEXIBLE:
                dest = find_existing(f) or dest
            exists = os.path.isfile(dest)
            print(('REPLACE ' if exists else 'NEW     ') + os.path.relpath(dest, ROOT))
            if not APPLY:
                continue
            if exists:
                b = os.path.join(backup, os.path.relpath(dest, ROOT))
                os.makedirs(os.path.dirname(b), exist_ok=True)
                shutil.copy2(dest, b)
                n_rep += 1
            else:
                n_new += 1
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(src, dest)
    if APPLY:
        print(f'\nDone: {n_rep} replaced (backed up in {os.path.basename(backup)}), {n_new} new.')
        print('Next:  python -m pytest tests -q')
    else:
        print('\nPreview only. Add --apply to make the changes.')


main()
