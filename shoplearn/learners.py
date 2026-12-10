"""The three learner functions from Lab 07, with the signatures ``lab08_core`` expects.

* ``bellman_backup``: one expected (model-based) backup, used by value iteration.
* ``epsilon_greedy``: picks an order, exploring with probability ``epsilon``.
* ``q_update``: one sample (model-free) Q-learning update, in place.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2] (shape: states x actions)."""
    # for every (s, a): expected reward + gamma * sum over next stock s' of P(s'|s,a) * V(s')
    future = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * future
    # orders that don't fit on the shelf get -inf, they are never picked anyway
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    # only look at orders that fit on the shelf
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        # with prob epsilon try a random legal order (explore)
        return int(rng.choice(legal))
    # otherwise take the order with the highest Q (ties -> smaller order)
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    # target = today's reward + gamma * best Q in the next state (legal orders only)
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next
    # move Q(s, a) a step of size alpha towards the target
    q[state, action] += alpha * (target - q[state, action])
