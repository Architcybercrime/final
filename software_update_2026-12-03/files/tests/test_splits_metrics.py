import numpy as np
import pytest
import splits as SP
import metrics as MT


def test_speaker_split_is_disjoint_and_complete():
    spk = ['a'] * 5 + ['b'] * 5 + ['c'] * 5 + ['d'] * 5
    m = SP.split_by_speaker(spk, 1, seed=1)
    assert sorted(m.values()).count('test') == 1 and sorted(m.values()).count('validation') == 1
    assert set(m.values()) == {'train', 'validation', 'test'}
    assert set(m) == {'a', 'b', 'c', 'd'}


def test_too_few_speakers_refuses():
    with pytest.raises(SP.InsufficientSpeakers):
        SP.split_by_speaker(['a', 'b'], 1)
    with pytest.raises(SP.InsufficientSpeakers):
        SP.split_by_speaker(['a'] * 9, 1)
    with pytest.raises(SP.InsufficientSpeakers):
        SP.split_by_speaker(['a', 'b', 'c'], 2)


def test_speaker_split_is_deterministic():
    spk = list('abcdef')
    assert SP.split_by_speaker(spk, 2, 7) == SP.split_by_speaker(spk, 2, 7)


def test_speaker_of():
    assert SP.speaker_of('data/raw/halt/archit_012.wav') == 'archit'
    assert SP.speaker_of('x/ravi_kumar_003.wav') == 'ravi_kumar'


def test_dev_split_recordings_are_disjoint_and_stratified():
    labels = ['a'] * 20 + ['b'] * 20
    sp = SP.split_recordings(labels, seed=3)
    for c in ('a', 'b'):
        got = {s for l, s in zip(labels, sp) if l == c}
        assert got == {'train', 'validation', 'test'}
    assert all(s is not None for s in sp)


def test_noise_windows_do_not_overlap_and_blocks_are_contiguous():
    w = SP.noise_windows(16000 * 10 + 500)
    assert len(w) == 10 and all(b - a == 16000 for a, b in w)
    assert all(w[i][1] <= w[i + 1][0] for i in range(len(w) - 1))
    blocks = SP.assign_blocks(len(w))
    order = [SP.SPLITS.index(b) for b in blocks]
    assert order == sorted(order)                     # train..., validation..., test...
    assert {'train', 'validation', 'test'} == set(blocks)


def test_short_noise_is_never_shared_across_splits():
    assert SP.assign_blocks(2) == ['train', 'train']


def test_leakage_check_catches_both_kinds():
    ok = [{'file': 'f1', 'speaker': 'a', 'split': 'train'},
          {'file': 'f2', 'speaker': 'b', 'split': 'test'}]
    assert SP.verify_no_leakage(ok, True)
    with pytest.raises(AssertionError):
        SP.verify_no_leakage(ok + [{'file': 'f1', 'speaker': 'a', 'split': 'test'}], False)
    with pytest.raises(AssertionError):
        SP.verify_no_leakage(ok + [{'file': 'f3', 'speaker': 'a', 'split': 'test'}], True)


def test_coverage_problems():
    c = {'x': {'train': 3, 'validation': 0, 'test': 1}}
    assert SP.coverage_problems(c, ['x']) == ['class "x" has 0 clips in validation']


def test_metrics_confusion_and_per_class():
    cm = MT.confusion([0, 0, 1, 1], [0, 1, 1, 1], 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    pc = MT.per_class(cm, ['a', 'b'])
    assert pc['a']['recall'] == 0.5 and pc['b']['precision'] == round(2 / 3, 4)


def test_rates_at_threshold_definitions():
    labels = ['_unknown', 'halt', 'start']
    # rows: true, probs
    probs = np.array([[0.05, 0.05, 0.90],    # unknown clip heard as start with 0.90  -> false accept
                      [0.05, 0.90, 0.05],    # halt correct
                      [0.05, 0.90, 0.05],    # start heard as halt -> wrong-command accept
                      [0.40, 0.30, 0.30]])   # start, low conf -> false reject
    y = np.array([0, 1, 2, 2])
    r = MT.rates_at_threshold(probs, y, labels, 0.85)
    assert (r['false_accepts'], r['background_clips']) == (1, 1)
    assert (r['wrong_command_accepts'], r['command_clips']) == (1, 3)
    assert r['correct_accepts'] == 1 and r['false_rejects'] == 2
    low = MT.rates_at_threshold(probs, y, labels, 0.95)
    assert low['false_accepts'] == 0 and low['false_rejects'] == 3     # stricter -> fewer accepts
