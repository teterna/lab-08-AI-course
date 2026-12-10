"""Tabular Q-learning that can stop after any day and continue later, bit for bit.

The loop is the loop of ``lab08_core.run_q_learning``: same seeds, same step-size schedule, same
reset at the end of each 100-day episode. What differs is that everything the loop carries from
one day to the next is held in a ``TrainingState``, so a later session can pick it up instead of
replaying the earlier days:

* the table ``q`` and the visit counts (the step size depends on them),
* the shop (stock on the shelf, day of the episode, state of the demand generator),
* the state of the agent's own exploration generator,
* the settings and the number of days trained so far.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines a training run. Two sessions of one run must agree on all of it.

    Attributes:
        fee: Delivery fee (``ShopParams.order_fixed_cost``), an integer >= 0.
        seed: Seed of the run, an integer >= 0.
        alpha: Step size of a pair's first update, in (0, 1].
        half_life: Visits after which the step size halves, > 0; ``inf`` keeps it constant.
        epsilon: Probability of a random legal order, in [0, 1].
    """

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject settings outside the allowed ranges (``ValueError`` says which)."""
        for name in ("fee", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if math.isnan(self.half_life) or self.half_life <= 0.0:
            raise ValueError(f"half-life must be > 0 (or inf), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> ShopParams:
        """The shop these settings train on."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass(frozen=True)
class TrainingState:
    """Everything needed to continue training as if the program had never stopped.

    Attributes:
        settings: The run's settings.
        days: Days trained so far, over all sessions.
        q: Q table, shape ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: How often each (stock, order) pair has been updated.
        env_state: ``InventoryEnv.get_state()`` of the shop.
        agent_rng_state: ``bit_generator.state`` of the exploration generator.
    """

    settings: Settings
    days: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]

    @property
    def stock(self) -> int:
        """Stock on the shelf on the morning of the next day."""
        return operator.index(self.env_state["stock"])


def start(settings: Settings) -> TrainingState:
    """The state of a run before its first day, seeded as ``run_q_learning`` seeds it."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    agent_rng = np.random.default_rng(agent_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(settings, 0, q, np.zeros(mask.shape), env.get_state(),
                         agent_rng.bit_generator.state)


def restore_agent_rng(state: dict[str, Any]) -> np.random.Generator:
    """A generator that continues from a saved ``bit_generator.state``.

    Raises:
        ValueError: If ``state`` is not a PCG64 state numpy accepts.
    """
    rng = np.random.default_rng(0)
    try:
        if state.get("bit_generator") != "PCG64":
            raise ValueError("not a PCG64 generator")
        rng.bit_generator.state = state
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"not a saved generator state: {exc}") from exc
    return rng


def train(state: TrainingState, n_days: int) -> TrainingState:
    """Train for ``n_days`` more days and return the new state (``state`` is not changed).

    Raises:
        ValueError: If ``n_days`` is negative or the saved shop or generator is invalid.
    """
    if n_days < 0:
        raise ValueError(f"days must be >= 0, got {n_days}")
    settings = state.settings
    params = settings.params
    mask = legal_mask(params)
    q = state.q.copy()
    visits = state.visits.copy()
    env = InventoryEnv(params)
    env.set_state(state.env_state)
    agent_rng = restore_agent_rng(state.agent_rng_state)
    stock = state.stock
    for _ in range(n_days):
        action = int(epsilon_greedy(q, stock, settings.epsilon, mask, agent_rng))
        next_stock, reward, terminated, truncated, _ = env.step(action)
        step = settings.alpha / (1.0 + visits[stock, action] / settings.half_life)
        visits[stock, action] += 1
        q_update(q, stock, action, reward, next_stock, step, GAMMA, mask)
        stock = next_stock
        if terminated or truncated:
            stock, _ = env.reset()  # seed=None keeps the demand stream going
    return TrainingState(settings, state.days + n_days, q, visits, env.get_state(),
                         agent_rng.bit_generator.state)
