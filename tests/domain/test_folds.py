import numpy as np

from aura.domain.folds import fold_of, session_folds


def test_seven_folds_of_four_sessions_and_stable():
    sessions = np.arange(1, 29)
    mapping = session_folds(sessions)
    assert sorted(np.bincount(list(mapping.values())).tolist()) == [4] * 7
    assert mapping == session_folds(sessions[::-1])


def test_windows_follow_their_session():
    groups = np.repeat(np.arange(1, 29), 3)
    folds = fold_of(groups)
    assert all(len(set(folds[groups == g])) == 1 for g in range(1, 29))
