"""Tests for the single-file ``FileCheckpoint`` (schema migrations + history).

Standard-library only. Run with::

    python3 -m unittest discover -s tests
"""

import json
import os
import tempfile
import unittest

from agent_state_checkpoint import (
    CheckpointEnvelope,
    CorruptCheckpointError,
    FileCheckpoint,
    MigrationMissingError,
)


class FileCheckpointTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.path = os.path.join(self.dir, "state.json")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make(self, **kwargs) -> FileCheckpoint:
        return FileCheckpoint(self.path, **kwargs)

    # ---- basic save / load ----

    def test_load_missing_returns_none(self) -> None:
        self.assertIsNone(self.make().load())

    def test_save_then_load(self) -> None:
        fc = self.make()
        fc.save({"step": 1})
        self.assertEqual(fc.load(), {"step": 1})

    def test_exists(self) -> None:
        fc = self.make()
        self.assertFalse(fc.exists())
        fc.save({"a": 1})
        self.assertTrue(fc.exists())

    def test_save_creates_parent_dirs(self) -> None:
        nested = os.path.join(self.dir, "a", "b", "state.json")
        fc = FileCheckpoint(nested)
        fc.save({"x": 1})
        self.assertTrue(os.path.isfile(nested))

    def test_save_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            self.make().save(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_state_is_copied_not_aliased(self) -> None:
        fc = self.make()
        original = {"n": 1}
        fc.save(original)
        original["n"] = 999  # mutate after save
        self.assertEqual(fc.load(), {"n": 1})

    def test_delete_is_noop_when_missing(self) -> None:
        # Should not raise.
        self.make().delete()

    def test_delete_removes_file(self) -> None:
        fc = self.make()
        fc.save({"a": 1})
        fc.delete()
        self.assertFalse(fc.exists())

    def test_no_temp_files_left_behind(self) -> None:
        fc = self.make()
        fc.save({"a": 1})
        leftovers = [f for f in os.listdir(self.dir) if f.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    # ---- envelope ----

    def test_load_envelope(self) -> None:
        fc = self.make(schema_version=2)
        fc.save({"a": 1})
        env = fc.load_envelope()
        self.assertIsInstance(env, CheckpointEnvelope)
        self.assertEqual(env.schema_version, 2)
        self.assertEqual(env.state, {"a": 1})
        self.assertIsInstance(env.saved_at, str)

    def test_load_envelope_missing_returns_none(self) -> None:
        self.assertIsNone(self.make().load_envelope())

    # ---- schema validation ----

    def test_invalid_schema_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.make(schema_version=0)

    # ---- migrations ----

    def test_single_step_migration(self) -> None:
        self.make(schema_version=1).save({"v": "old"})
        upgraded = self.make(
            schema_version=2,
            migrations={1: lambda s: {**s, "v": "new"}},
        )
        self.assertEqual(upgraded.load(), {"v": "new"})

    def test_chained_migration(self) -> None:
        self.make(schema_version=1).save({"n": 0})
        upgraded = self.make(
            schema_version=3,
            migrations={
                1: lambda s: {**s, "n": s["n"] + 1},
                2: lambda s: {**s, "n": s["n"] + 10},
            },
        )
        self.assertEqual(upgraded.load(), {"n": 11})

    def test_missing_migration_raises(self) -> None:
        self.make(schema_version=1).save({"a": 1})
        with self.assertRaises(MigrationMissingError) as ctx:
            self.make(schema_version=2).load()
        self.assertEqual(ctx.exception.from_version, 1)
        self.assertEqual(ctx.exception.to_version, 2)

    def test_refuses_to_downgrade(self) -> None:
        self.make(schema_version=3).save({"a": 1})
        with self.assertRaises(ValueError):
            self.make(schema_version=1).load()

    def test_migration_returning_non_dict_raises(self) -> None:
        self.make(schema_version=1).save({"a": 1})
        bad = self.make(
            schema_version=2,
            migrations={1: lambda s: ["not", "a", "dict"]},  # type: ignore[return-value]
        )
        with self.assertRaises(TypeError):
            bad.load()

    # ---- corruption handling ----

    def test_corrupt_json_raises(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("{not valid json")
        with self.assertRaises(CorruptCheckpointError):
            self.make().load()

    def test_empty_file_treated_as_missing(self) -> None:
        open(self.path, "w", encoding="utf-8").close()
        self.assertIsNone(self.make().load())

    def test_missing_envelope_keys_raise(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"state": {"a": 1}}, f)  # missing schema / saved_at
        with self.assertRaises(CorruptCheckpointError):
            self.make().load()

    def test_non_object_envelope_raises(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump([1, 2, 3], f)
        with self.assertRaises(CorruptCheckpointError):
            self.make().load()

    # ---- history ----

    def test_history_disabled_returns_empty(self) -> None:
        fc = self.make(keep_history=False)
        fc.save({"a": 1})
        fc.save({"a": 2})
        self.assertEqual(fc.history(), [])

    def test_history_records_snapshots_newest_first(self) -> None:
        fc = self.make(keep_history=True)
        fc.save({"step": 1})
        fc.save({"step": 2})
        hist = fc.history()
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0], {"step": 2})
        self.assertEqual(hist[1], {"step": 1})

    def test_history_limit_n(self) -> None:
        fc = self.make(keep_history=True)
        for i in range(5):
            fc.save({"i": i})
        self.assertEqual(len(fc.history(n=2)), 2)

    def test_history_n_zero(self) -> None:
        fc = self.make(keep_history=True)
        fc.save({"a": 1})
        self.assertEqual(fc.history(n=0), [])

    def test_history_clear(self) -> None:
        fc = self.make(keep_history=True)
        fc.save({"a": 1})
        fc.history_clear()
        self.assertEqual(fc.history(), [])

    # ---- properties ----

    def test_path_and_schema_properties(self) -> None:
        fc = self.make(schema_version=4)
        self.assertEqual(str(fc.path), self.path)
        self.assertEqual(fc.schema_version, 4)


if __name__ == "__main__":
    unittest.main()
