"""The program against its contract, run as ``python -m shoplearn`` in a subprocess."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    """Run the program; return (exit code, stdout, stderr)."""
    done = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)
    return done.returncode, done.stdout, done.stderr


def train(out, fee=200, days=300, seed=0, *extra):
    code, stdout, stderr = run("train", "--fee", fee, "--days", days, "--seed", seed,
                               "--out", out, *extra)
    assert code == 0, stderr
    return stdout


def evaluate(path):
    code, stdout, stderr = run("evaluate", path)
    assert code == 0, stderr
    assert stdout.count("\n") == 1, "evaluate must print exactly one JSON object"
    return json.loads(stdout)


def assert_failed_cleanly(code, stderr):
    assert code != 0
    assert stderr.strip(), "a failure must say what is wrong on standard error"
    assert "Traceback" not in stderr


# --- train and evaluate ----------------------------------------------------------------------

def test_evaluate_reports_every_required_key(tmp_path):
    out = tmp_path / "run.json"
    train(out, 200, 500, 3)
    report = evaluate(out)
    assert {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
            "q_sha256"} <= report.keys()
    assert (report["days_trained"], report["fee"], report["seed"]) == (500, 200, 3)
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert all(0 <= a <= 10 - s for s, a in enumerate(report["policy"]))
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6
    assert len(report["q_sha256"]) == 64


def test_score_matches_run_q_learning(tmp_path):
    out = tmp_path / "run.json"
    train(out, 200, 800, 5, "--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1")
    expected = run_q_learning(ShopParams(order_fixed_cost=200), 0.95, 800, 5, epsilon_greedy,
                              q_update, alpha=0.3, alpha_half_life=float("inf"), epsilon=0.1)
    assert evaluate(out)["score"] == expected.score


@pytest.mark.parametrize("a, b", [(1, 299), (100, 200), (137, 163)])
def test_resume_through_the_program_is_bit_for_bit(tmp_path, a, b):
    whole, part = tmp_path / "whole.json", tmp_path / "part.json"
    train(whole, 200, a + b, 2)
    train(part, 200, a, 2)
    train(part, 200, b, 2, "--resume", part)  # --out may be the --resume file
    first, second = evaluate(whole), evaluate(part)
    assert second["days_trained"] == a + b
    assert second["q_sha256"] == first["q_sha256"]


def test_resume_uses_saved_settings_when_not_given(tmp_path):
    whole, part = tmp_path / "whole.json", tmp_path / "part.json"
    custom = ("--alpha", "0.8", "--half-life", "10", "--epsilon", "0.5")
    train(whole, 0, 400, 1, *custom)
    train(part, 0, 150, 1, *custom)
    train(tmp_path / "next.json", 0, 250, 1, "--resume", part)
    assert evaluate(tmp_path / "next.json")["q_sha256"] == evaluate(whole)["q_sha256"]


def test_resume_accepts_matching_settings(tmp_path):
    part = tmp_path / "part.json"
    train(part, 0, 50, 1, "--half-life", "inf")
    train(part, 0, 50, 1, "--resume", part, "--alpha", "0.5", "--half-life", "inf",
          "--epsilon", "0.2")
    assert evaluate(part)["days_trained"] == 100


def test_same_command_same_table(tmp_path):
    train(tmp_path / "a.json", 100, 400, 9)
    train(tmp_path / "b.json", 100, 400, 9)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


# --- compare ---------------------------------------------------------------------------------

def test_compare_prints_one_object_with_all_routes():
    code, stdout, stderr = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert code == 0, stderr
    report = json.loads(stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()
    assert report["routes"][1]["regret_mean"] == 0.0


@pytest.mark.parametrize("args", [
    ["--days", 300, "--n-seeds", 2],
    ["--fee", 200, "--days", 0, "--n-seeds", 2],
    ["--fee", 200, "--days", 300, "--n-seeds", 1],
    ["--fee", -5, "--days", 300, "--n-seeds", 2],
])
def test_compare_rejects_bad_arguments(args):
    assert_failed_cleanly(*run("compare", *args)[::2])


# --- failures: non-zero exit, a message on stderr, no traceback, --out not written -----------

BAD_TRAIN_ARGS = {
    "missing fee": ["--days", 10, "--seed", 0],
    "missing days": ["--fee", 0, "--seed", 0],
    "missing seed": ["--fee", 0, "--days", 10],
    "negative fee": ["--fee", -1, "--days", 10, "--seed", 0],
    "fractional fee": ["--fee", 1.5, "--days", 10, "--seed", 0],
    "zero days": ["--fee", 0, "--days", 0, "--seed", 0],
    "negative seed": ["--fee", 0, "--days", 10, "--seed", -3],
    "word as days": ["--fee", 0, "--days", "ten", "--seed", 0],
    "alpha zero": ["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0],
    "alpha above one": ["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 1.5],
    "alpha nan": ["--fee", 0, "--days", 10, "--seed", 0, "--alpha", "nan"],
    "half-life zero": ["--fee", 0, "--days", 10, "--seed", 0, "--half-life", 0],
    "half-life negative inf": ["--fee", 0, "--days", 10, "--seed", 0, "--half-life", "-inf"],
    "epsilon negative": ["--fee", 0, "--days", 10, "--seed", 0, "--epsilon", -0.1],
    "epsilon above one": ["--fee", 0, "--days", 10, "--seed", 0, "--epsilon", 2],
}


@pytest.mark.parametrize("args", BAD_TRAIN_ARGS.values(), ids=BAD_TRAIN_ARGS.keys())
def test_bad_arguments_are_refused(tmp_path, args):
    out = tmp_path / "out.json"
    code, _, stderr = run("train", *args, "--out", out)
    assert_failed_cleanly(code, stderr)
    assert not out.exists()


def test_missing_out_is_refused():
    assert_failed_cleanly(*run("train", "--fee", 0, "--days", 1, "--seed", 0)[::2])


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "saved.json"
    train(path, 200, 120, 4, "--epsilon", "0.3")
    return path


MISMATCHES = {
    "fee": ["--fee", 100, "--seed", 4],
    "seed": ["--fee", 200, "--seed", 5],
    "alpha": ["--fee", 200, "--seed", 4, "--alpha", 0.4],
    "half-life": ["--fee", 200, "--seed", 4, "--half-life", "inf"],
    "epsilon": ["--fee", 200, "--seed", 4, "--epsilon", 0.2],
}


@pytest.mark.parametrize("args", MISMATCHES.values(), ids=MISMATCHES.keys())
def test_resume_with_other_settings_is_refused(tmp_path, saved, args):
    out = tmp_path / "out.json"
    code, _, stderr = run("train", "--days", 10, *args, "--resume", saved, "--out", out)
    assert_failed_cleanly(code, stderr)
    assert "checkpoint has" in stderr
    assert not out.exists()


def test_resume_without_fee_and_seed_is_refused(tmp_path, saved):
    out = tmp_path / "out.json"
    assert_failed_cleanly(*run("train", "--days", 10, "--resume", saved, "--out", out)[::2])
    assert not out.exists()


def test_failed_resume_leaves_the_checkpoint_untouched(saved):
    before = saved.read_bytes()
    code, _, stderr = run("train", "--fee", 999, "--days", 10, "--seed", 4,
                          "--resume", saved, "--out", saved)
    assert_failed_cleanly(code, stderr)
    assert saved.read_bytes() == before


def damage_truncate(path):
    path.write_bytes(path.read_bytes()[: len(path.read_bytes()) // 2])


def damage_empty(path):
    path.write_bytes(b"")


def damage_version(path):
    document = json.loads(path.read_text())
    document["version"] = 99
    path.write_text(json.dumps(document))


def damage_value(path):
    path.write_text(path.read_text().replace('"days": 120', '"days": 121'))


def damage_missing(path):
    path.unlink()


DAMAGE = {"truncated": damage_truncate, "empty": damage_empty, "newer version": damage_version,
          "edited": damage_value, "missing": damage_missing}


@pytest.mark.parametrize("damage", DAMAGE.values(), ids=DAMAGE.keys())
def test_bad_checkpoint_is_refused_by_train(tmp_path, saved, damage):
    damage(saved)
    out = tmp_path / "out.json"
    code, _, stderr = run("train", "--fee", 200, "--days", 10, "--seed", 4,
                          "--resume", saved, "--out", out)
    assert_failed_cleanly(code, stderr)
    assert not out.exists()


@pytest.mark.parametrize("damage", DAMAGE.values(), ids=DAMAGE.keys())
def test_bad_checkpoint_is_refused_by_evaluate(saved, damage):
    damage(saved)
    code, stdout, stderr = run("evaluate", saved)
    assert_failed_cleanly(code, stderr)
    assert stdout == ""


def test_unwritable_out_fails_cleanly(tmp_path):
    out = tmp_path / "missing-folder" / "out.json"
    code, _, stderr = run("train", "--fee", 0, "--days", 5, "--seed", 0, "--out", out)
    assert_failed_cleanly(code, stderr)
    assert not out.exists()
