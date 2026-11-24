import numpy as np

from aura.domain.decision import PROTOCOL_PRIOR, balanced, sinkhorn


def test_sinkhorn_matches_prior_shares():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(6), 60)
    q = sinkhorn(probs, PROTOCOL_PRIOR, iterations=200)
    assert np.allclose(q.sum(1), 1) and np.allclose(q.sum(0), PROTOCOL_PRIOR * 60, atol=0.1)


def test_balanced_moves_an_overconfident_rest_bias():
    probs = np.full((60, 6), 0.075)
    probs[:30, 0] = 0.7
    truth = np.r_[np.zeros(30, dtype=int), 1 + np.arange(30) // 6]
    probs[30:, 0] = 0.36  # gestures look like rest to the arg-max ...
    probs[np.arange(30, 60), truth[30:]] = 0.34  # ... but favour their own class over the other gestures
    assert (probs.argmax(1)[30:] == 0).all()
    assert (balanced(probs, np.zeros(60, dtype=int)) == truth).all()
