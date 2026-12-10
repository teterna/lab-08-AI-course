"""A checkpoint survives the round trip exactly, and a bad one is refused with a reason."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, start, train


@pytest.fixture
def trained():
    return train(start(Settings(fee=200, seed=4, half_life=float("inf"))), 250)


@pytest.fixture
def saved(tmp_path, trained):
    path = tmp_path / "run.json"
    checkpoint.save(trained, path)
    return path


def rewrite(path, edit):
    """Load the JSON document, let ``edit`` change it, write it back."""
    document = json.loads(path.read_text())
    edit(document)
    path.write_text(json.dumps(document))


def test_round_trip_is_exact(saved, trained):
    loaded = checkpoint.load(saved)
    assert loaded.settings == trained.settings
    assert loaded.days == trained.days
    assert np.array_equal(loaded.q, trained.q)  # -inf entries included
    assert loaded.q.tobytes() == trained.q.tobytes()
    assert np.array_equal(loaded.visits, trained.visits)
    assert loaded.env_state == trained.env_state
    assert loaded.agent_rng_state == trained.agent_rng_state


def test_resume_through_a_file_is_bit_for_bit(tmp_path):
    settings = Settings(fee=150, seed=9)
    path = tmp_path / "ckpt.json"
    checkpoint.save(train(start(settings), 137), path)
    resumed = train(checkpoint.load(path), 263)
    assert resumed.q.tobytes() == train(start(settings), 400).q.tobytes()


def test_file_is_valid_standard_json(saved):
    text = saved.read_text()
    assert "Infinity" not in text and "NaN" not in text
    assert json.loads(text)["version"] == checkpoint.FORMAT_VERSION


def test_save_leaves_no_temporary_files(saved):
    assert [p.name for p in saved.parent.iterdir()] == ["run.json"]


def test_save_into_missing_folder_fails_cleanly(tmp_path, trained):
    with pytest.raises(CheckpointError, match="cannot write"):
        checkpoint.save(trained, tmp_path / "no" / "such" / "dir" / "x.json")


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0, 1, 10, 0.5, 0.99])
def test_truncated_file(saved, keep):
    data = saved.read_bytes()
    cut = keep if isinstance(keep, int) else int(len(data) * keep)
    saved.write_bytes(data[:cut])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(saved)


def test_binary_garbage(saved):
    saved.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(saved)


def test_edited_value_breaks_checksum(saved):
    rewrite(saved, lambda d: d["payload"]["q"][0].__setitem__(0, 123.0))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(saved)


@pytest.mark.parametrize("version", [0, 2, "1", None, True])
def test_unknown_format_version(saved, version):
    rewrite(saved, lambda d: d.__setitem__("version", version))
    with pytest.raises(CheckpointError, match="format version"):
        checkpoint.load(saved)


def test_other_json_is_not_a_checkpoint(saved):
    saved.write_text('{"hello": "world"}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(saved)


def test_consistent_checksum_but_invalid_values(saved):
    """A file whose checksum was recomputed after an impossible edit is still refused."""
    def edit(document):
        document["payload"]["settings"]["alpha"] = 7.0
        document["sha256"] = checkpoint.hashlib.sha256(
            checkpoint._canonical(document["payload"])).hexdigest()
    rewrite(saved, edit)
    with pytest.raises(CheckpointError, match="invalid values"):
        checkpoint.load(saved)


def test_save_overwrites_the_same_file(saved, trained):
    more = train(checkpoint.load(saved), 10)
    checkpoint.save(more, saved)
    assert checkpoint.load(saved).days == trained.days + 10
