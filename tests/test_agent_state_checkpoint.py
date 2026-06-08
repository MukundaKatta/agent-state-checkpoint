"""Tests for the multi-key ``StateCheckpoint`` store.

Uses only the Python standard library (``unittest`` + ``tempfile``) so the
suite runs with no third-party dependencies:

    python3 -m unittest discover -s tests
"""

import os
import tempfile
import time
import unittest

from agent_state_checkpoint import (
    Checkpoint,
    CheckpointMeta,
    CheckpointNotFound,
    StateCheckpoint,
)


class StateCheckpointTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.cp = StateCheckpoint(self.dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ---- save / load ----

    def test_save_and_load(self) -> None:
        self.cp.save("run-1", {"step": 1, "done": False})
        loaded = self.cp.load("run-1")
        self.assertEqual(loaded.state["step"], 1)
        self.assertIs(loaded.state["done"], False)
        self.assertIsInstance(loaded, Checkpoint)

    def test_save_returns_checkpoint(self) -> None:
        c = self.cp.save("run-1", {"x": 1})
        self.assertEqual(c.key, "run-1")
        self.assertEqual(c.version, 1)
        self.assertEqual(c.state, {"x": 1})

    def test_load_missing_raises(self) -> None:
        with self.assertRaises(CheckpointNotFound):
            self.cp.load("missing")

    def test_load_or_none_missing(self) -> None:
        self.assertIsNone(self.cp.load_or_none("missing"))

    def test_load_or_none_present(self) -> None:
        self.cp.save("run-1", {"a": 1})
        self.assertIsNotNone(self.cp.load_or_none("run-1"))

    # ---- existence ----

    def test_exists_true(self) -> None:
        self.cp.save("run-1", {})
        self.assertTrue(self.cp.exists("run-1"))

    def test_exists_false(self) -> None:
        self.assertFalse(self.cp.exists("nope"))

    # ---- versioning ----

    def test_version_increments(self) -> None:
        self.cp.save("run-1", {"step": 1})
        self.cp.save("run-1", {"step": 2})
        self.assertEqual(self.cp.load("run-1").version, 2)

    def test_created_at_stable_across_saves(self) -> None:
        c1 = self.cp.save("run-1", {"step": 1})
        time.sleep(0.01)
        c2 = self.cp.save("run-1", {"step": 2})
        self.assertEqual(c1.meta.created_at, c2.meta.created_at)

    def test_updated_at_advances(self) -> None:
        c1 = self.cp.save("run-1", {"step": 1})
        time.sleep(0.01)
        c2 = self.cp.save("run-1", {"step": 2})
        self.assertGreaterEqual(c2.meta.updated_at, c1.meta.updated_at)

    # ---- update ----

    def test_update_merges(self) -> None:
        self.cp.save("run-1", {"step": 1, "name": "test"})
        self.cp.update("run-1", {"step": 2})
        loaded = self.cp.load("run-1")
        self.assertEqual(loaded.state["step"], 2)
        self.assertEqual(loaded.state["name"], "test")

    def test_update_missing_raises(self) -> None:
        with self.assertRaises(CheckpointNotFound):
            self.cp.update("nope", {"x": 1})

    def test_update_preserves_tags(self) -> None:
        self.cp.save("run-1", {"a": 1}, tags=["t1"])
        self.cp.update("run-1", {"b": 2})
        self.assertIn("t1", self.cp.load("run-1").meta.tags)

    # ---- tags ----

    def test_tags_persist(self) -> None:
        self.cp.save("run-1", {}, tags=["production", "v2"])
        tags = self.cp.load("run-1").meta.tags
        self.assertIn("production", tags)
        self.assertIn("v2", tags)

    def test_tags_carry_forward_when_not_specified(self) -> None:
        self.cp.save("run-1", {"a": 1}, tags=["keep"])
        # A subsequent save without ``tags`` should retain the prior tags.
        self.cp.save("run-1", {"a": 2})
        self.assertIn("keep", self.cp.load("run-1").meta.tags)

    # ---- delete / clear ----

    def test_delete_existing(self) -> None:
        self.cp.save("run-1", {})
        self.assertTrue(self.cp.delete("run-1"))
        self.assertFalse(self.cp.exists("run-1"))

    def test_delete_missing(self) -> None:
        self.assertFalse(self.cp.delete("nope"))

    def test_clear_returns_count_and_empties(self) -> None:
        self.cp.save("a", {})
        self.cp.save("b", {})
        self.assertEqual(self.cp.clear(), 2)
        self.assertEqual(len(self.cp), 0)

    # ---- enumeration ----

    def test_keys(self) -> None:
        self.cp.save("a", {})
        self.cp.save("b", {})
        self.assertEqual(set(self.cp.keys()), {"a", "b"})

    def test_keys_ignores_non_json_files(self) -> None:
        self.cp.save("a", {})
        with open(os.path.join(self.dir, "notes.txt"), "w", encoding="utf-8"):
            pass
        self.assertEqual(self.cp.keys(), ["a"])

    def test_len(self) -> None:
        self.cp.save("a", {})
        self.cp.save("b", {})
        self.assertEqual(len(self.cp), 2)

    def test_list_checkpoints(self) -> None:
        self.cp.save("a", {"x": 1})
        self.cp.save("b", {"x": 2})
        self.assertEqual(len(self.cp.list_checkpoints()), 2)

    def test_list_checkpoints_by_tag(self) -> None:
        self.cp.save("a", {}, tags=["prod"])
        self.cp.save("b", {}, tags=["dev"])
        prod = self.cp.list_checkpoints(tag="prod")
        self.assertEqual(len(prod), 1)
        self.assertEqual(prod[0].key, "a")

    # ---- Checkpoint / CheckpointMeta helpers ----

    def test_checkpoint_get_helper(self) -> None:
        self.cp.save("run-1", {"step": 5})
        c = self.cp.load("run-1")
        self.assertEqual(c.get("step"), 5)
        self.assertEqual(c.get("missing", 99), 99)

    def test_checkpoint_not_found_is_key_error(self) -> None:
        self.assertIsInstance(CheckpointNotFound("run-99"), KeyError)

    def test_age_seconds_non_negative(self) -> None:
        c = self.cp.save("run-1", {})
        self.assertGreaterEqual(c.meta.age_seconds(), 0.0)

    def test_meta_dataclass_fields(self) -> None:
        c = self.cp.save("run-1", {})
        self.assertIsInstance(c.meta, CheckpointMeta)
        self.assertEqual(c.meta.key, "run-1")

    # ---- directory creation / robustness ----

    def test_nested_directory_created(self) -> None:
        new_dir = os.path.join(self.dir, "nested", "dir")
        StateCheckpoint(new_dir, create=True)
        self.assertTrue(os.path.isdir(new_dir))

    def test_round_trip_unicode_and_nesting(self) -> None:
        payload = {"emoji": "café-❤", "nested": {"a": [1, 2, 3]}}
        self.cp.save("u", payload)
        self.assertEqual(self.cp.load("u").state, payload)

    def test_no_temp_files_left_behind(self) -> None:
        self.cp.save("run-1", {"x": 1})
        leftovers = [f for f in os.listdir(self.dir) if f.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    # ---- regression: missing-directory robustness (create=False) ----

    def test_keys_on_missing_directory_returns_empty(self) -> None:
        store = StateCheckpoint(os.path.join(self.dir, "never-made"), create=False)
        self.assertEqual(store.keys(), [])

    def test_len_on_missing_directory_is_zero(self) -> None:
        store = StateCheckpoint(os.path.join(self.dir, "never-made"), create=False)
        self.assertEqual(len(store), 0)

    def test_list_checkpoints_on_missing_directory_is_empty(self) -> None:
        store = StateCheckpoint(os.path.join(self.dir, "never-made"), create=False)
        self.assertEqual(store.list_checkpoints(), [])

    def test_exists_on_missing_directory_is_false(self) -> None:
        store = StateCheckpoint(os.path.join(self.dir, "never-made"), create=False)
        self.assertFalse(store.exists("x"))


if __name__ == "__main__":
    unittest.main()
