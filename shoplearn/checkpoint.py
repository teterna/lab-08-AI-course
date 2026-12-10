"""Saving and loading a ``TrainingState`` as a JSON checkpoint.

The file is one JSON object::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "...", "payload": {...}}

* ``version`` is the format version. A file of another version is refused, not guessed at.
* ``sha256`` is the hash of the payload written canonically (sorted keys, no spaces), so a
  truncated or edited file is detected before any of it is used.
* Floats are written with Python's ``repr``, which reads back to the same float64, so a table
  survives the round trip bit for bit. Orders that do not fit are ``null`` in ``q`` (JSON has no
  infinity) and become ``-inf`` again on loading.
* Writing goes to a temporary file in the same folder, then ``os.replace`` puts it in place, so
  an interrupted write never leaves a half-written checkpoint under the target name.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Settings, TrainingState, restore_agent_rng

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read or written; the message says why."""


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _encode_float(x: float) -> float | str:
    return "inf" if math.isinf(x) and x > 0 else x


def _decode_float(x: Any) -> float:
    if x == "inf":
        return math.inf
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"expected a number, got {x!r}")
    return float(x)


def _decode_int(x: Any, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"{name} must be an integer, got {x!r}")
    return x


def to_payload(state: TrainingState) -> dict[str, Any]:
    """The checkpoint's payload: plain JSON values, nothing lost."""
    s = state.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": _encode_float(s.half_life), "epsilon": s.epsilon},
        "days": state.days,
        "q": [[float(x) if math.isfinite(x) else None for x in row] for row in state.q.tolist()],
        "visits": [[int(x) for x in row] for row in state.visits.tolist()],
        "env": state.env_state,
        "agent_rng": state.agent_rng_state,
    }


def from_payload(payload: dict[str, Any]) -> TrainingState:
    """Rebuild a ``TrainingState`` and check that every part of it makes sense.

    Raises:
        ValueError: If any part is missing, of the wrong type or out of range.
    """
    raw = payload["settings"]
    settings = Settings(fee=_decode_int(raw["fee"], "fee"),
                        seed=_decode_int(raw["seed"], "seed"),
                        alpha=_decode_float(raw["alpha"]),
                        half_life=_decode_float(raw["half_life"]),
                        epsilon=_decode_float(raw["epsilon"]))
    days = _decode_int(payload["days"], "days")
    if days < 0:
        raise ValueError(f"days must be >= 0, got {days}")
    mask = legal_mask(settings.params)

    q_rows = payload["q"]
    visit_rows = payload["visits"]
    if (len(q_rows) != mask.shape[0] or len(visit_rows) != mask.shape[0]
            or any(len(r) != mask.shape[1] for r in [*q_rows, *visit_rows])):
        raise ValueError(f"q and visits must have shape {mask.shape}")
    q = np.full(mask.shape, -np.inf)
    visits = np.zeros(mask.shape)
    for s in range(mask.shape[0]):
        for a in range(mask.shape[1]):
            value, count = q_rows[s][a], _decode_int(visit_rows[s][a], "a visit count")
            if mask[s, a]:
                q[s, a] = _decode_float(value)
                if not math.isfinite(q[s, a]):
                    raise ValueError(f"q[{s}][{a}] must be finite")
            elif value is not None or count != 0:
                raise ValueError(f"q[{s}][{a}] is an order that does not fit and must be null")
            if count < 0:
                raise ValueError("visit counts must be >= 0")
            visits[s, a] = count
    if visits.sum() != days:
        raise ValueError(f"visit counts add up to {visits.sum():.0f}, not to {days} days")

    env_state = payload["env"]
    env = InventoryEnv(settings.params)
    env.set_state(env_state)  # raises ValueError if it is not a shop state
    if env_state["stock"] is None or env_state["rng"] is None:
        raise ValueError("the saved shop was never started")
    agent_rng_state = payload["agent_rng"]
    restore_agent_rng(agent_rng_state)
    return TrainingState(settings, days, q, visits, env_state, agent_rng_state)


def save(state: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write ``state`` to ``path`` atomically.

    Raises:
        CheckpointError: If the file cannot be written; ``path`` is then left as it was.
    """
    payload = to_payload(state)
    document = {"format": FORMAT_NAME, "version": FORMAT_VERSION,
                "sha256": hashlib.sha256(_canonical(payload)).hexdigest(), "payload": payload}
    text = json.dumps(document, indent=1, allow_nan=False) + "\n"
    target = Path(path)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent or ".",
                                         prefix=f".{target.name}.", suffix=".tmp",
                                         delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, target)
    except OSError as exc:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)
        raise CheckpointError(f"cannot write checkpoint {str(path)!r}: {exc.strerror or exc}") \
            from exc


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: If the file is missing, damaged, truncated, of another format version
            or holds values that cannot belong to a training run.
    """
    name = str(path)
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError as exc:
        raise CheckpointError(f"checkpoint {name!r} does not exist") from exc
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {name!r}: {exc.strerror or exc}") from exc
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(
            f"checkpoint {name!r} is damaged (not complete JSON; truncated?)") from exc
    if not isinstance(document, dict) or document.get("format") != FORMAT_NAME:
        raise CheckpointError(f"{name!r} is not a shoplearn checkpoint")
    version = document.get("version")
    if version != FORMAT_VERSION or isinstance(version, bool):
        raise CheckpointError(f"checkpoint {name!r} has format version {version!r}; "
                              f"this program reads version {FORMAT_VERSION} only")
    payload = document.get("payload")
    if not isinstance(payload, dict):
        raise CheckpointError(f"checkpoint {name!r} is damaged (no payload)")
    try:
        digest = hashlib.sha256(_canonical(payload)).hexdigest()
    except ValueError as exc:  # NaN or infinity slipped into the payload
        raise CheckpointError(f"checkpoint {name!r} is damaged ({exc})") from exc
    if digest != document.get("sha256"):
        raise CheckpointError(f"checkpoint {name!r} is damaged (checksum does not match)")
    try:
        return from_payload(payload)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint {name!r} holds invalid values: {exc}") from exc
