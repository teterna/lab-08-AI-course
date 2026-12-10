"""The command line: ``python -m shoplearn train | evaluate | compare``.

Exit codes: 0 success, 1 a checkpoint or resume problem (or the run was interrupted),
2 a missing or out-of-range argument (argparse's convention). Every failure prints one short
line on standard error and no traceback; ``train`` writes ``--out`` only after a run succeeded.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence

from shoplearn import analysis, checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Settings,
                                TrainingState, start, train)


class UsageError(Exception):
    """Arguments that are valid one by one but do not fit together (e.g. a resume mismatch)."""


# --- argument types: each returns the value or raises ArgumentTypeError with the reason ---

def _integer(text: str, low: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < low:
        raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
    return value


def _number(text: str, ok: Callable[[float], bool], allowed: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value) or not ok(value):
        raise argparse.ArgumentTypeError(f"must be {allowed}, got {text!r}")
    return value


def non_negative_int(text: str) -> int:
    return _integer(text, 0)


def positive_int(text: str) -> int:
    return _integer(text, 1)


def at_least_two(text: str) -> int:
    return _integer(text, 2)


def alpha_value(text: str) -> float:
    return _number(text, lambda x: 0.0 < x <= 1.0, "in (0, 1]")


def half_life_value(text: str) -> float:
    return _number(text, lambda x: x > 0.0, "> 0 (or inf)")


def epsilon_value(text: str) -> float:
    return _number(text, lambda x: 0.0 <= x <= 1.0, "in [0, 1]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 08 shop, with checkpoints that resume bit for bit.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("train", help="train, or continue training, and write a checkpoint")
    p.add_argument("--fee", type=non_negative_int, required=True,
                   help="delivery fee (order_fixed_cost), integer >= 0")
    p.add_argument("--days", type=positive_int, required=True,
                   help="days to train in this run, integer >= 1")
    p.add_argument("--seed", type=non_negative_int, required=True,
                   help="seed of the run, integer >= 0")
    p.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    p.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    p.add_argument("--alpha", type=alpha_value,
                   help=f"first step size in (0, 1], default {DEFAULT_ALPHA}")
    p.add_argument("--half-life", type=half_life_value,
                   help=f"step-size half-life in visits, > 0 or inf, default {DEFAULT_HALF_LIFE:g}")
    p.add_argument("--epsilon", type=epsilon_value,
                   help=f"exploration rate in [0, 1], default {DEFAULT_EPSILON}")

    p = sub.add_parser("evaluate", help="score a checkpoint's greedy policy (prints JSON)")
    p.add_argument("file", metavar="FILE", help="checkpoint to evaluate")

    p = sub.add_parser("compare", help="run the three routes of Lab 07 (prints JSON)")
    p.add_argument("--fee", type=non_negative_int, required=True,
                   help="delivery fee, integer >= 0")
    p.add_argument("--days", type=positive_int, required=True,
                   help="days of Q-learning per seed, integer >= 1")
    p.add_argument("--n-seeds", type=at_least_two, required=True,
                   help="number of seeds (0 .. K-1), integer >= 2")
    return parser


def _resume_state(args: argparse.Namespace) -> TrainingState:
    """Load ``--resume`` and check that the given settings agree with the saved ones."""
    state = checkpoint.load(args.resume)
    saved = state.settings
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    wrong = [f"--{name} {given[name]:g} but the checkpoint has {stored[name]:g}"
             for name in given if given[name] is not None and given[name] != stored[name]]
    if wrong:
        raise UsageError(f"cannot resume {args.resume!r}: " + "; ".join(wrong))
    return state


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume is not None:
        state = _resume_state(args)
    else:
        state = start(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    state = train(state, args.days)
    checkpoint.save(state, args.out)
    print(f"trained {args.days} days ({state.days} in total), checkpoint written to {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    print(json.dumps(analysis.evaluate(checkpoint.load(args.file))))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    print(json.dumps(analysis.compare(args.fee, args.days, args.n_seeds)))
    return 0


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the exit code."""
    args = build_parser().parse_args(argv)  # exits with 2 and a message on bad arguments
    try:
        return COMMANDS[args.command](args)
    except UsageError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 2
    except CheckpointError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoplearn: interrupted; nothing was written", file=sys.stderr)
        return 1
    except Exception as exc:  # last resort: a short message instead of a traceback
        print(f"shoplearn: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
