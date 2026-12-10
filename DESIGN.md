# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| fee, seed | saved (`settings`) | they define the run; a resume must be checked against them, and `evaluate` reports them |
| alpha, half-life, epsilon | saved (`settings`) | the next day's step size and exploration depend on them; a resume without them uses the saved values |
| Q table (11 × 11) | saved (`q`, `null` on orders that do not fit) | it is what was learned; it cannot be recomputed without replaying every day |
| visit counts per (stock, order) | saved (`visits`) | the step size of the next update is `alpha / (1 + visits / half_life)` |
| days trained so far | saved (`days`) | `evaluate` reports it; it is also checked against the sum of the visit counts |
| stock on the shelf, day within the 100-day episode | saved (`env.stock`, `env.day`) | the next action depends on the stock; the episode reset after day 100 depends on the day |
| demand generator state | saved (`env.rng`, from `InventoryEnv.get_state()`) | the next demand must be the one the uninterrupted run would draw |
| exploration generator state | saved (`agent_rng`) | the next epsilon-greedy draw must be the one the uninterrupted run would make |
| format version, checksum | saved (`version`, `sha256`) | to refuse files of another format and damaged files |
| legality mask, shop parameters | recomputed (`legal_mask`, `ShopParams(order_fixed_cost=fee)`) | they follow from the fee; saving them would only add a way to disagree |
| greedy policy, score, optimum, regret, `q_sha256` | recomputed by `evaluate` | they are functions of the table and the fee; value iteration takes milliseconds |

The program is deterministic, so a checkpoint could hold only fee, seed, days and settings and
replay the run. I do not do that, for three reasons:

* **Cost grows with history.** Replay costs time in proportion to all days trained so far, not to
  the days asked for now. Measured with this program: 100 000 days took 0.82 s, while resuming a
  100 000-day checkpoint for one more day took 0.13 s (mostly Python start-up). The checkpoint
  stays the same size however long the run: 4 000 bytes after 10 000 days, 4 069 bytes after
  100 000. The point of the lab is that the program remembers instead of redoing.
* **Replay is fragile.** Replay gives the same table only if every piece of code and every
  library behaves exactly as it did then: my learner functions, `lab08_core`, numpy's `PCG64`
  stream, `Generator.choice` and the float arithmetic. Fixing a bug in `epsilon_greedy`, or a numpy
  upgrade that changes `choice`, would silently give a different table for an "old" run. A saved
  table stays what was learned.
* **Replay cannot be checked.** A replayed run has nothing to compare against. A saved table can
  be hashed (`q_sha256`) and protected by the checksum.

## 2. Tools and storage

- **Checkpoint format: JSON**, with a format version and a SHA-256 of the payload. *Considered:*
  NumPy `.npz`. JSON needs only the standard library, a person can read and diff it, and
  `InventoryEnv.get_state()` and `bit_generator.state` are already plain dicts that `json` writes
  directly. In `.npz` they would need a separate encoding. Python writes floats with `repr`, which
  reads back to the same float64, so the table round-trips bit for bit. JSON has no infinity, so
  the `-inf` of illegal orders is written as `null` and restored from the mask. `pickle` was ruled
  out: loading a pickle runs code, and it ties the file to class layouts.
- **Command line library: `argparse`.** *Considered:* `click`/`typer`. `argparse` is in the standard
  library, so there is one dependency less to pin. Its `type=` callbacks let every range check
  (`(0, 1]`, `> 0 or inf`, integer ≥ 0) live next to the argument it checks. On bad input it prints
  usage plus a one-line reason to stderr and exits with 2, with no traceback, which is the
  required behaviour.
- **Test tool: `pytest`.** *Considered:* `unittest`. `parametrize` turns the split points (A, B),
  the settings, the bad arguments and the kinds of damage into short tables. `tmp_path` gives
  every test its own folder for checkpoints, and `monkeypatch` lets one test count `env.step`
  calls to prove that a resume does not replay. The CLI tests run `python -m shoplearn` in a
  subprocess, so they test exit codes and stderr the way the marker's script sees them.
- **Dependency pinning: `uv` with `uv.lock`.** *Considered:* `pip` with `requirements.txt`.
  `uv.lock` pins every package exactly, numpy 2.5.5 and the dev tools included. `requires-python =
  ">=3.12,<3.13"` plus `.python-version` make `uv sync` fetch Python 3.12 even on a machine with
  another Python (mine has 3.15). One command gives the same environment locally and in CI.
- **CI: GitHub Actions** with `astral-sh/setup-uv`. *Considered:* none seriously, since the
  repository is on GitHub and Actions needs no extra account. The workflow runs on every push and
  pull request: `uv sync --locked` (fails if the lock is stale), `pytest -v`, then a train →
  resume → evaluate smoke test from the repository root.

## 3. Failure behaviour

In every case below the program prints one `shoplearn: error: …` line (argparse: usage plus
an `error:` line) on stderr. It exits non-zero, shows no traceback and does not write `--out`.
The checkpoint is written only after training succeeded, through a temporary file and
`os.replace`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint file missing | exit 1, "does not exist" | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_bad_checkpoint_is_refused_by_*[missing]` |
| checkpoint truncated or empty | exit 1, "damaged (not complete JSON; truncated?)" | `test_checkpoint.py::test_truncated_file`, `test_cli.py::…[truncated]`, `…[empty]` |
| checkpoint edited (value changed) | exit 1, "damaged (checksum does not match)" | `test_checkpoint.py::test_edited_value_breaks_checksum`, `test_cli.py::…[edited]` |
| checkpoint of another format version | exit 1, "has format version 99; this program reads version 1 only" | `test_checkpoint.py::test_unknown_format_version`, `test_cli.py::…[newer version]` |
| a JSON file that is not a checkpoint, or binary garbage | exit 1, "not a shoplearn checkpoint" / "damaged" | `test_checkpoint.py::test_other_json_is_not_a_checkpoint`, `test_binary_garbage` |
| checksum recomputed after an impossible edit (e.g. alpha = 7) | exit 1, "holds invalid values" | `test_checkpoint.py::test_consistent_checksum_but_invalid_values` |
| missing required argument (`--fee`, `--days`, `--seed`, `--out`) | exit 2, argparse names it | `test_cli.py::test_bad_arguments_are_refused[missing *]`, `test_missing_out_is_refused` |
| argument out of range or not a number (fee −1 or 1.5, days 0, alpha 0 / 1.5 / nan, half-life 0 / −inf, epsilon −0.1 / 2) | exit 2, "argument --alpha: must be in (0, 1], got '0'" | `test_cli.py::test_bad_arguments_are_refused`, `test_compare_rejects_bad_arguments` |
| resume with a different fee, seed, alpha, half-life or epsilon | exit 2, "--fee 100 but the checkpoint has 200" | `test_cli.py::test_resume_with_other_settings_is_refused` |
| resume without `--fee`/`--seed` | exit 2, argparse names it | `test_cli.py::test_resume_without_fee_and_seed_is_refused` |
| failed resume with `--out` equal to `--resume` | the file is left byte for byte as it was | `test_cli.py::test_failed_resume_leaves_the_checkpoint_untouched` |
| `--out` in a folder that does not exist | exit 1, "cannot write checkpoint" and no temporary file left | `test_checkpoint.py::test_save_into_missing_folder_fails_cleanly`, `test_cli.py::test_unwritable_out_fails_cleanly` |
| Ctrl-C during training | exit 1, "interrupted; nothing was written" | not tested automatically |

**A failure the program does not handle: two runs writing the same `--out` at the same time.**
Each write is atomic, so the file is never half-written, but the later `os.replace` wins and
silently discards the other run's days. With `--resume x --out x` two concurrent sessions would
both start from the same state, and one session's training would be lost. Handling it would take a
lock: create `x.lock` with `O_CREAT | O_EXCL` (or `fcntl.flock`) before reading the checkpoint,
hold it until the write, and refuse with "checkpoint is in use" if it exists. Stale locks left by
a killed process would also need handling, for example by storing the PID in the lock file.

## 4. AI-use declaration

- **Tool:** Claude Code (Anthropic's coding agent, model Claude Opus 5.5), used in the Claude
  desktop app.
- **How I used it:**
  - I used the agent to understand the assignment requirements and the structure of
    `lab08_core.py`.
  - I worked with the agent to plan the implementation and choose tools such as JSON, `uv`,
    `argparse`, and `pytest`.
  - I used it as a coding assistant to implement the training, checkpoint, evaluation, and CLI
    functionality, as well as the tests, CI workflow, and documentation.
  - I ran the tests and program locally to check the implementation and its results.
- **Parts of the repository developed with AI assistance:**
  - `shoplearn/training.py`, `checkpoint.py`, `analysis.py`, `cli.py`, `__main__.py`, and
    `__init__.py`;
  - the files in `tests/`;
  - `.github/workflows/tests.yml`, `pyproject.toml`, `README.md`, and this `DESIGN.md`.
  - `uv.lock` was generated by `uv`.
- **My own contribution:** I wrote the three learning functions in `shoplearn/learners.py` for
  Lab 07. I reused them in this lab, with the agent helping to place them into the package. I
  also reviewed and tested the implementation locally. `lab08_core.py` was provided by the
  instructor and remained unchanged.
- **Results:** All numbers quoted in this document and in `README.md`, including the 5,000-day
  evaluation output, timings, and checkpoint sizes, were obtained by running the program on my
  machine.
