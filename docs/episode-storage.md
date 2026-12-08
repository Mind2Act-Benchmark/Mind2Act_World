# Episode Storage and Kit Cache Management

Mind2Act World isolates per-episode scratch artifacts from reusable Omniverse Kit
and USD station-relocation caches so multi-case evaluations remain fast without
duplicating large shader and CUDA caches across cases.

## Recommended Configuration (`M2A_CACHE_ROOT`)

For cluster or multi-case evaluations, export `M2A_CACHE_ROOT` to a writable,
node-local directory (for example, on local NVMe storage) shared by evaluation
workers on the same host:

```sh
export M2A_CACHE_ROOT=/local/nvme/mind2act-cache
```

Guidelines:

- `M2A_CACHE_ROOT` must be an absolute physical path without symlink components.
- Place it on node-local storage rather than a network shared filesystem (NFS/Lustre).
- Do not place `M2A_CACHE_ROOT` inside an episode or per-case output directory.

When `M2A_CACHE_ROOT` is configured, all workers on the same host reuse the
shared cache and no automatic cache reclamation is performed after each attempt.

## Cache Directory Layout and Concurrency

Both configured and fallback caches use the same UID- and node-scoped layout:

```text
<cache_root>/kit-cache/uid-<uid>/<node-hash>/
  active.lock
  shaders/
  driver-shaders/
  cuda/
  extensions/
  textures/
  station-layers/
```

- **Isolation**: `uid-<uid>` isolates users on shared hosts, and `<node-hash>`
  (the first 24 hex characters of SHA-256 of the hostname) isolates hosts.
- **Concurrent access (`active.lock`)**: Each supervised worker acquires a shared
  lease (`fcntl.LOCK_SH`) on `active.lock` before launching and passes the open
  lock file descriptor to the child process. Parallel workers on the same host
  share the cache without serializing on one another.
- **Inherited worker cache**: Managed subprocesses inherit the active cache path
  and lock descriptor via `worker_cache()`, including strict station-relocation
  preparation.

## Fallback Mode (When `M2A_CACHE_ROOT` Is Unset)

If `M2A_CACHE_ROOT` is not set, the supervisor logs a notice to `stderr` and
uses a fallback cache root:

1. **Run-root hoisting**: Nested per-case layouts are hoisted to a single
   `.mind2act-cache` directory at the run root instead of creating one cache per
   case:
   - `<run_root>/cases/<case_id>/<attempt_dir>` -> `<run_root>/.mind2act-cache`
   - `<run_root>/cases/<case_id>/run/<attempt_dir>` -> `<run_root>/.mind2act-cache`
   - If the target path ends in `station-relocation`, its parent directory is
     evaluated first.
   - Other layouts default to `<attempt_parent>/.mind2act-cache`.
2. **Idle auto-reclamation**: After a supervised attempt exits and releases its
   `LOCK_SH` lease, the supervisor attempts a non-blocking exclusive lock
   (`LOCK_EX | LOCK_NB`) on `active.lock`:
   - If another worker still holds `LOCK_SH`, reclamation is skipped cleanly
     (`status: "skipped_busy"`) without blocking or disturbing active files.
   - If the cache is idle, the regenerable subdirectories (`shaders`,
     `driver-shaders`, `cuda`, `extensions`, `textures`) are preflight-checked
     against symlink/device tampering and removed.
3. **Strict retention boundary**: `station-layers` (required for thin station
   projections and replay), `active.lock`, and the node cache directory itself
   are always retained.

Each attempt records `"cache_mode"` (`"configured"` or `"fallback"`) and
`"fallback_cache_reclaim"` in its `batch-exit.json` receipt.
