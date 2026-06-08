# agent-state-checkpoint

Durable JSON checkpoints for long-running agent jobs. **Atomic writes**
(write-to-temp + `os.replace`) mean a crash mid-write never corrupts the
previous good state. Pure standard library — **zero runtime dependencies**.

The package ships two complementary APIs:

| Class | Backing store | Use it when you want… |
| --- | --- | --- |
| [`StateCheckpoint`](#statecheckpoint-multi-key-store) | a **directory** of JSON files (one per key) | many independent runs/jobs keyed by id, with versioning + tags |
| [`FileCheckpoint`](#filecheckpoint-single-file-with-migrations) | a **single** JSON file | one evolving state blob with schema-version migrations and optional rotating history |

Both are JSON-only by design: portable, human-inspectable, and free of the
`pickle` security risk. If your state holds non-JSON values (numpy arrays,
tensors, custom objects), serialize them to JSON-friendly types yourself.

## Install

```bash
pip install agent-state-checkpoint
```

Or from source:

```bash
git clone https://github.com/MukundaKatta/agent-state-checkpoint
cd agent-state-checkpoint
pip install -e .
```

Requires Python 3.10+.

## `StateCheckpoint` — multi-key store

A directory-backed store that keeps one versioned checkpoint per key. Each
save auto-increments a `version`, preserves a stable `created_at`, and bumps
`updated_at`. Tags let you group and query related checkpoints.

```python
from agent_state_checkpoint import StateCheckpoint

cp = StateCheckpoint("/tmp/my-agent")  # directory is created if missing

# save a checkpoint under a key
cp.save("run-1", {"step": 3, "items_processed": 42})

# resume later
state = cp.load("run-1")
print(state.version)        # 1
print(state.get("step"))    # 3

# incremental update (merges into existing state, keeps prior tags)
cp.update("run-1", {"step": 4})
print(cp.load("run-1").version)   # 2

# tag-based grouping and listing
cp.save("run-2", {}, tags=["production"])
for c in cp.list_checkpoints(tag="production"):
    print(c.key, c.meta.tags)
```

### `StateCheckpoint` API

| Method | Description |
| --- | --- |
| `StateCheckpoint(directory, create=True)` | Open/create a store rooted at `directory`. |
| `save(key, state, tags=None) -> Checkpoint` | Atomically create/overwrite. Bumps `version`; keeps prior `tags` if `tags` is omitted. |
| `update(key, updates) -> Checkpoint` | Shallow-merge `updates` into existing state. Raises `CheckpointNotFound` if absent. |
| `load(key) -> Checkpoint` | Load a checkpoint. Raises `CheckpointNotFound` if absent. |
| `load_or_none(key) -> Checkpoint \| None` | Like `load` but returns `None` instead of raising. |
| `exists(key) -> bool` | Whether a checkpoint exists for `key`. |
| `delete(key) -> bool` | Delete; returns `True` if something was removed. |
| `clear() -> int` | Delete every checkpoint; returns the count removed. |
| `keys() -> list[str]` | Stored keys (empty if the directory was never created). |
| `list_checkpoints(tag=None) -> list[Checkpoint]` | All checkpoints, optionally filtered by `tag`. |
| `len(store)` | Number of stored checkpoints. |

A returned `Checkpoint` exposes `.key`, `.state`, `.version`, `.get(field, default)`,
and `.meta` (a `CheckpointMeta` with `created_at`, `updated_at`, `version`,
`tags`, and `age_seconds()`).

> **Key naming:** keys are mapped to filenames with `/` and `..` replaced by
> `_` to prevent path traversal. As a result, keys that differ only in those
> characters (e.g. `"a/b"` and `"a_b"`) map to the same file and collide.
> Prefer flat, filename-safe keys.

## `FileCheckpoint` — single file with migrations

When you have a single evolving state blob rather than many keyed runs, use
`FileCheckpoint`. It wraps the state in a small envelope carrying a
`schema_version` and `saved_at` timestamp, supports **forward migrations**
between schema versions, and can keep a rotating **history** of past saves.

```python
from agent_state_checkpoint import FileCheckpoint

# v1 of your agent
cp = FileCheckpoint("~/.agent/state.json", schema_version=1, keep_history=True)
cp.save({"cursor": 0, "name": "alice"})
print(cp.load())                 # {'cursor': 0, 'name': 'alice'}

# Later, your state schema changes. Bump the version and supply a migration
# that upgrades a v1 state dict to v2 (here: split `name` into first/last).
def v1_to_v2(state):
    first, _, last = state.pop("name", "").partition(" ")
    return {**state, "first": first, "last": last}

cp = FileCheckpoint("~/.agent/state.json", schema_version=2,
                    migrations={1: v1_to_v2})
print(cp.load())                 # {'cursor': 0, 'first': 'alice', 'last': ''}

# Inspect rotating snapshots (newest first); requires keep_history=True
for snap in cp.history(n=5):
    print(snap)
```

### `FileCheckpoint` API

| Method | Description |
| --- | --- |
| `FileCheckpoint(path, *, schema_version=1, migrations=None, keep_history=False)` | Open a single-file checkpoint. `~` is expanded; parent dirs are created on save. |
| `save(state)` | Atomically write `state` (a mapping). fsyncs before rename. |
| `load() -> dict \| None` | Load and migrate to `schema_version`. `None` if no/empty file. |
| `load_envelope() -> CheckpointEnvelope \| None` | Raw envelope (`schema_version`, `saved_at`, `state`) with no migration. |
| `exists() -> bool` | Whether the file exists. |
| `delete()` | Remove the checkpoint file (no-op if missing). |
| `history(n=10) -> list[dict]` | Most recent `n` snapshots, newest first (needs `keep_history=True`). |
| `history_clear()` | Remove the history directory. |
| `path` / `schema_version` | Read-only properties. |

Migrations are a `{from_version: callable}` mapping; the callable takes a state
dict at version *N* and returns one at *N+1*. Steps are chained automatically.
Loading raises:

- `MigrationMissingError` if a step in the chain has no registered migration,
- `ValueError` if the on-disk version is **newer** than the code (refusing to
  silently downgrade and lose data),
- `CorruptCheckpointError` if the file exists but is not a valid envelope
  (bad JSON, missing keys, wrong types).

## Durability guarantees

Every write goes to a temp file in the same directory, is flushed and
`fsync`'d, then atomically renamed over the target with `os.replace`. Because
the rename happens on the same filesystem, it is atomic: a crash at any point
leaves either the old complete file or the new complete file — never a partial
one.

## Development

```bash
pip install -e .
python -m unittest discover -s tests -v
```

The test suite uses only the standard-library `unittest` module, so it runs
with no third-party dependencies.

## License

MIT — see [LICENSE](LICENSE).
