"""What ``evaluate`` and ``compare`` report, as plain dicts ready for ``json.dumps``."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from lab08_core import (ShopParams, compare_strategies, describe_policy, greedy_policy,
                        legal_mask, run_value_iteration, score_policy)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, TrainingState


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of a Q table, as the lab defines it (little-endian float64, C order)."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def optimum(params: ShopParams) -> float:
    """Score of value iteration run with our ``bellman_backup``: the best any policy scores."""
    return run_value_iteration(params, GAMMA, bellman_backup).score


def evaluate(state: TrainingState) -> dict[str, Any]:
    """Score the greedy policy of the table against the optimum."""
    settings = state.settings
    params = settings.params
    policy = greedy_policy(state.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    best = optimum(params)
    return {
        "days_trained": state.days,
        "fee": settings.fee,
        "seed": settings.seed,
        "alpha": settings.alpha,
        "half_life": "inf" if math.isinf(settings.half_life) else settings.half_life,
        "epsilon": settings.epsilon,
        "gamma": GAMMA,
        "score": score,
        "optimum": best,
        "regret": best - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_description": describe_policy(policy),
        "q_sha256": q_sha256(state.q),
    }


def compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """The three routes of Lab 07 on seeds ``0 .. n_seeds - 1``, Q-learning given ``days`` days.

    Wall-clock times are left out so that the same command prints the same object.
    """
    result = compare_strategies(ShopParams(order_fixed_cost=fee), GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update, q_steps=days,
                                seeds=tuple(range(n_seeds)))
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"} for row in result.rows()]
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "gamma": GAMMA,
            "optimum": result.optimum, "routes": routes}
