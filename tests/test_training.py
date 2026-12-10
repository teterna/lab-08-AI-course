"""The resumable loop reproduces run_q_learning, and splitting a run changes nothing."""

import numpy as np
import pytest

import lab08_core
from lab08_core import run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, start, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The Q table run_q_learning builds, caught by wrapping the update function."""
    caught = {}

    def spy_update(q, *args):
        caught["q"] = q
        q_update(q, *args)

    run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, spy_update,
                   alpha=settings.alpha, alpha_half_life=settings.half_life,
                   epsilon=settings.epsilon)
    return caught["q"]


SETTINGS = [
    Settings(fee=0, seed=0),
    Settings(fee=200, seed=7),
    Settings(fee=500, seed=3, alpha=1.0, half_life=float("inf"), epsilon=0.0),
    Settings(fee=50, seed=11, alpha=0.1, half_life=5.0, epsilon=1.0),
]


@pytest.mark.parametrize("settings", SETTINGS, ids=repr)
@pytest.mark.parametrize("days", [1, 100, 101, 1234])
def test_one_session_matches_run_q_learning(settings, days):
    q = train(start(settings), days).q
    assert np.array_equal(q, reference_q(settings, days))


@pytest.mark.parametrize("settings", SETTINGS, ids=repr)
@pytest.mark.parametrize("a, b", [(1, 1), (37, 63), (99, 1), (100, 100), (100, 1), (250, 333)])
def test_resume_is_bit_for_bit(settings, a, b):
    whole = train(start(settings), a + b)
    split = train(train(start(settings), a), b)
    assert split.days == whole.days == a + b
    assert np.array_equal(split.q, whole.q)
    assert np.array_equal(split.visits, whole.visits)
    assert split.env_state == whole.env_state
    assert split.agent_rng_state == whole.agent_rng_state


def test_many_short_sessions_equal_one_long():
    settings = Settings(fee=200, seed=1)
    state = start(settings)
    for days in [3, 97, 1, 199, 50, 150]:
        state = train(state, days)
    assert np.array_equal(state.q, train(start(settings), 500).q)


def test_resume_does_not_replay_earlier_days(monkeypatch):
    state = train(start(Settings(fee=200, seed=0)), 400)
    calls = []
    real_step = lab08_core.InventoryEnv.step

    def counting_step(self, action):
        calls.append(action)
        return real_step(self, action)

    monkeypatch.setattr(lab08_core.InventoryEnv, "step", counting_step)
    train(state, 25)
    assert len(calls) == 25


def test_train_does_not_change_its_input():
    state = train(start(Settings(fee=0, seed=0)), 10)
    q_before = state.q.copy()
    train(state, 10)
    assert np.array_equal(state.q, q_before)


def test_zero_days_changes_nothing():
    state = train(start(Settings(fee=0, seed=0)), 10)
    again = train(state, 0)
    assert np.array_equal(again.q, state.q) and again.days == state.days


def test_same_input_same_table():
    settings = Settings(fee=100, seed=5)
    assert np.array_equal(train(start(settings), 700).q, train(start(settings), 700).q)


@pytest.mark.parametrize("kwargs", [
    {"fee": -1, "seed": 0}, {"fee": 0, "seed": -1}, {"fee": 1.5, "seed": 0},
    {"fee": 0, "seed": 0, "alpha": 0.0}, {"fee": 0, "seed": 0, "alpha": 1.01},
    {"fee": 0, "seed": 0, "half_life": 0.0}, {"fee": 0, "seed": 0, "half_life": float("nan")},
    {"fee": 0, "seed": 0, "epsilon": -0.01}, {"fee": 0, "seed": 0, "epsilon": 1.01},
])
def test_settings_outside_range_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
