# shoplearn — a Q-learning shop manager that remembers

[![tests](https://github.com/teterna/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/teterna/lab-08-AI-course/actions/workflows/tests.yml)

Lab 08 of the Reinforcement Learning course (Narxoz University). A tabular Q-learner for the
one-product shop of `lab08_core.py`, packaged as a command-line program. It trains for some days,
**writes a checkpoint**, and a later run continues from that checkpoint **without replaying the
earlier days**. Training A days and then B more gives the same Q table, bit for bit, as training
A + B days in one go. The discount factor is γ = 0.95 everywhere.

## Requirements

- git
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (it downloads Python 3.12 by
  itself if you do not have it; the dependencies are pinned in `uv.lock`)

## From a fresh clone to an evaluated policy

```bash
git clone https://github.com/teterna/lab-08-AI-course.git
cd lab-08-AI-course
uv sync                      # creates .venv with Python 3.12 and the pinned packages
uv run pytest                # runs the test suite (about 130 tests, ~15 s)
```

Train for 2000 days, then continue for 3000 more in a second session, then evaluate:

```bash
uv run python -m shoplearn train --fee 200 --days 2000 --seed 0 --out run.ckpt.json
uv run python -m shoplearn train --fee 200 --days 3000 --seed 0 --resume run.ckpt.json --out run.ckpt.json
uv run python -m shoplearn evaluate run.ckpt.json
```

The last command printed this on our machine (one line; wrapped here):

```json
{"days_trained": 5000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "gamma": 0.95, "score": 6006.553309045136, "optimum": 6065.478214693593,
 "regret": 58.92490564845684, "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 "policy_description": "order up to 5 when stock <= 1",
 "q_sha256": "d827a1713ca127f0c628249c3efdc8b34938f55c81320946032bae322dd596a2"}
```

Training the 5000 days in one run (`--days 5000` without `--resume`) prints the same
`q_sha256`.

Compare the three routes of Lab 07 (order-up-to sweep, value iteration, Q-learning) over seeds
0, 1, 2:

```bash
uv run python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Commands

### `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write (may be the `--resume` file) | path | required |
| `--resume` | checkpoint to continue from | path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration rate | [0, 1] | 0.2 |

Without `--resume` the table is the one `lab08_core.run_q_learning` builds for the same settings.
With `--resume`, `--fee` and `--seed` must still be given and must match the checkpoint. The step
settings are taken from the checkpoint, and if you give them they must match too.

### `evaluate FILE`

Prints one JSON object: `days_trained`, `fee`, `seed`, the step settings, `score` (exact
discounted return of the greedy policy), `optimum` (value iteration with our `bellman_backup`),
`regret = optimum - score`, `policy` (order for stock 0…10), `policy_description` and
`q_sha256`.

### `compare --fee F --days N --n-seeds K`

Runs `compare_strategies` with Q-learning given N days and seeds 0…K−1 (K ≥ 2). Prints one JSON
object with `fee`, `days`, `n_seeds`, `optimum` and one entry per route, holding the numbers of
`Comparison.rows()`. Wall-clock times are left out, so the same command always prints the same
output.

### Errors

On a bad argument, a resume whose settings differ from the checkpoint, or a checkpoint that is
missing, truncated, edited or of another format version, the program prints one line on
standard error, exits non-zero (2 for argument problems, 1 for checkpoint problems) and does not
write `--out`.

## Checkpoint format

A JSON file `{"format": "shoplearn-checkpoint", "version": 1, "sha256": …, "payload": …}`. The
payload holds the settings, the days trained, the Q table, the visit counts, the shop's state
(`InventoryEnv.get_state()`) and the state of the exploration generator. The checksum covers the
payload, so damage is detected before any of it is used. Writes are atomic: a temporary file,
then `os.replace`. [DESIGN.md](DESIGN.md) explains the choices.

## Layout

```
lab08_core.py            the shop and harness (supplied, unchanged)
shoplearn/learners.py    bellman_backup, epsilon_greedy, q_update (from Lab 07)
shoplearn/training.py    the resumable Q-learning loop (TrainingState, start, train)
shoplearn/checkpoint.py  saving and loading checkpoints
shoplearn/analysis.py    what evaluate and compare report
shoplearn/cli.py         argument parsing, error handling
tests/                   pytest suite (learners, training, checkpoint, the program end to end)
.github/workflows/       CI: the tests on every push
```

## Development

- `uv run pytest -v` runs every test. `uv run pytest tests/test_training.py` runs only the
  resume tests.
- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.
- CI (`.github/workflows/tests.yml`) runs `uv sync --locked`, the tests and a train → resume →
  evaluate smoke test on every push.
