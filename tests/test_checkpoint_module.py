"""Tests for the lower-level agent_state_checkpoint.checkpoint module.

This module provides a single-file Checkpoint with atomic writes, schema
versioning/migration, and optional rotating history snapshots.
"""

import pytest

from agent_state_checkpoint.checkpoint import (
    Checkpoint,
    CheckpointEnvelope,
    CorruptCheckpointError,
    MigrationMissingError,
)


def _cp_path(tmp_path):
    return tmp_path / "cp.json"


def test_load_missing_returns_none(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path))
    assert cp.load() is None


def test_save_then_load_roundtrip(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path))
    cp.save({"step": 3, "items": 42})
    assert cp.load() == {"step": 3, "items": 42}


def test_save_rejects_non_mapping(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path))
    with pytest.raises(TypeError):
        cp.save([1, 2, 3])  # type: ignore[arg-type]


def test_load_envelope_exposes_metadata(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path), schema_version=2)
    cp.save({"a": 1})
    env = cp.load_envelope()
    assert isinstance(env, CheckpointEnvelope)
    assert env.schema_version == 2
    assert env.state == {"a": 1}
    assert env.saved_at.endswith("+00:00")


def test_exists_and_delete(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path))
    assert cp.exists() is False
    cp.save({"x": 1})
    assert cp.exists() is True
    cp.delete()
    assert cp.exists() is False
    # delete is a no-op when the file is already gone
    cp.delete()


def test_schema_version_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        Checkpoint(_cp_path(tmp_path), schema_version=0)


def test_migration_runs_and_chains(tmp_path):
    path = _cp_path(tmp_path)
    Checkpoint(path, schema_version=1).save({"step": 1})
    cp = Checkpoint(
        path,
        schema_version=3,
        migrations={
            1: lambda s: {**s, "one_done": True},
            2: lambda s: {**s, "two_done": True},
        },
    )
    assert cp.load() == {"step": 1, "one_done": True, "two_done": True}


def test_missing_migration_raises(tmp_path):
    path = _cp_path(tmp_path)
    Checkpoint(path, schema_version=1).save({"step": 1})
    cp = Checkpoint(path, schema_version=2)  # no migration registered for 1->2
    with pytest.raises(MigrationMissingError):
        cp.load()


def test_refuses_to_downgrade(tmp_path):
    path = _cp_path(tmp_path)
    Checkpoint(path, schema_version=3).save({"step": 1})
    cp = Checkpoint(path, schema_version=1)
    with pytest.raises(ValueError):
        cp.load()


def test_corrupt_file_raises(tmp_path):
    path = _cp_path(tmp_path)
    path.write_text("{ not valid json", encoding="utf-8")
    cp = Checkpoint(path)
    with pytest.raises(CorruptCheckpointError):
        cp.load()


def test_empty_file_treated_as_missing(tmp_path):
    path = _cp_path(tmp_path)
    path.write_text("", encoding="utf-8")
    cp = Checkpoint(path)
    assert cp.load() is None


def test_history_records_snapshots(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path), keep_history=True)
    cp.save({"a": 1})
    cp.save({"a": 2})
    snaps = cp.history()
    assert {"a": 2} in snaps
    assert {"a": 1} in snaps


def test_history_disabled_returns_empty(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path), keep_history=False)
    cp.save({"a": 1})
    assert cp.history() == []


def test_history_clear(tmp_path):
    cp = Checkpoint(_cp_path(tmp_path), keep_history=True)
    cp.save({"a": 1})
    assert cp.history()
    cp.history_clear()
    assert cp.history() == []
