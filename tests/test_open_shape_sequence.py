import numpy as np
import pandas as pd

from src.analysis import hb_shape_sequence as sequence


def test_exact_tails_preserve_phase_edges_and_code_dwell():
    paths = np.array([
        [0, 4, 2, 2, 5],
        [1, 6, 2, 7, 7],
        [3, 8, 2, 3, 0],
        [9, 9, 2, 4, 3],
    ], dtype=np.uint8)
    words = np.repeat(paths[:, None], 4, axis=1)
    meta = pd.DataFrame(dict(subject=["A","A","A","B"],record=["one"]*4,condition=["active"]*4,
                             id=["a","b","c","d"],hb_start=[0,35,10,45]))
    pairs = sequence.exact_pairs(words, meta, cut=2, minimum_gap=30)
    np.testing.assert_array_equal(pairs, [[0,1,i] for i in range(4)])
    switched = sequence.swap_tails(words, pairs, cut=2, switches=np.ones(len(pairs),bool))
    assert not np.array_equal(words, switched)
    for site in range(4):
        for before, after in zip(sequence.count_invariants(words[:,site]), sequence.count_invariants(switched[:,site]),
                                 strict=True):
            np.testing.assert_array_equal(before,after)
    differently_aged = words.copy()
    differently_aged[1,:,1] = 2
    assert not (sequence.exact_pairs(differently_aged,meta,2,30)[:,:2] == [0,1]).all(axis=1).any()


def prior_sequence(second_order, seed, n):
    rng = np.random.default_rng(seed)
    words = rng.integers(0,5,size=(n,4,5))
    for t in range(1,5):
        earlier = t >= 2
        now = words[...,t-1]
        duration = sequence.run_lengths(words[...,:t])[...,-1]
        switches = rng.random(now.shape) < (.12 + .18 * duration)
        target = (now + rng.integers(1,5,size=now.shape)) % 5
        if second_order and earlier:
            old = words[...,t-2]
            planted = ((2*now + old + 1) % 4 + now + 1) % 5
            target = np.where(rng.random(now.shape) < .90, planted, target)
        words[...,t] = np.where(switches, now, target)
    return words


def bits(prob):
    return -np.log2(prob).mean()


def test_second_order_recovers_planted_signal_without_inventing_dwell_structure():
    scores = []
    for planted in (False,True):
        tr, ev = prior_sequence(planted,12,3000), prior_sequence(planted,45,700)
        train = sequence.design(tr, np.arange(len(tr))%2)
        test = sequence.design(ev,np.arange(len(ev))%2)
        model = sequence.fit_tables(train,np.repeat(np.arange(len(tr))//150,12))
        predicted = model.predict(test,dict(first=4,dwell=16,second=16))
        first, dwell, second = [bits(predicted[name][np.arange(len(test[-1])),test[-1]]) for name in ("first","dwell","second")]
        assert dwell < first
        scores.append(dwell-second)
    assert scores[0] < .015
    assert scores[1] > .12


def test_seed_alignment_uses_physical_waveforms_not_index():
    rng = np.random.default_rng(2)
    measured = rng.normal(size=(16,60,2))
    order = rng.permutation(16)
    assert np.array_equal(sequence.align_words(measured[order], measured),order)
