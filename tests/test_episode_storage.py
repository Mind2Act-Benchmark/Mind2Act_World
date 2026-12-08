from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading

import pytest

from mind2act_eval.episode_storage import (
    CACHE_REGENERABLE,
    CACHE_RETAINED,
    CACHE_SUBDIRS,
    cache_use_lock,
    fallback_cache_root,
    node_cache,
    reclaim_fallback_cache,
)


def _populate_cache(cache_dir: Path) -> int:
    total_regenerable = 0
    for idx, name in enumerate(CACHE_REGENERABLE):
        payload = f"regenerable-{name}-{idx}".encode() * (idx + 1)
        target = cache_dir / name / f"{name}.bin"
        target.write_bytes(payload)
        total_regenerable += len(payload)
    (cache_dir / "station-layers" / "station.usda").write_text("#usda 1.0\n", encoding="utf-8")
    return total_regenerable


def test_configured_cache_root_sharing_node_isolation_and_concurrent_lock_sh(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    cache_root = root / "shared-nvme"
    monkeypatch.setenv("M2A_CACHE_ROOT", str(cache_root))

    attempt_a = root / "run-1" / "cases" / "case-a" / "attempt-01"
    attempt_b = root / "run-1" / "cases" / "case-b" / "attempt-01"
    attempt_a.mkdir(parents=True)
    attempt_b.mkdir(parents=True)

    cache_a = node_cache(attempt_a, hostname="node-alpha")
    cache_b = node_cache(attempt_b, hostname="node-alpha")
    cache_other = node_cache(attempt_a, hostname="node-beta")

    expected_alpha = hashlib.sha256(b"node-alpha").hexdigest()[:24]
    expected_beta = hashlib.sha256(b"node-beta").hexdigest()[:24]

    assert cache_a == cache_b
    assert cache_a == cache_root / "kit-cache" / f"uid-{os.getuid()}" / expected_alpha
    assert cache_other == cache_root / "kit-cache" / f"uid-{os.getuid()}" / expected_beta
    assert cache_a != cache_other
    for name in CACHE_SUBDIRS:
        assert (cache_a / name).is_dir()

    barrier = threading.Barrier(3)
    errors: list[Exception] = []

    def hold_shared():
        try:
            with cache_use_lock(cache_a, blocking=False):
                barrier.wait(timeout=5)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=hold_shared) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert not errors


def test_fallback_cache_root_layouts_and_default_node_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("M2A_CACHE_ROOT", raising=False)
    run_root = tmp_path.resolve() / "eval-run"

    case_attempt = run_root / "cases" / "CP01_00" / "attempt-01"
    case_run_attempt = run_root / "cases" / "CP01_00" / "run" / "episode-1-attempt-1"
    plain_attempt = run_root / "attempt-01"
    relocation_case = case_attempt / "station-relocation"
    relocation_case_run = case_run_attempt / "station-relocation"

    expected = run_root / ".mind2act-cache"
    assert fallback_cache_root(case_attempt) == expected
    assert fallback_cache_root(case_run_attempt) == expected
    assert fallback_cache_root(plain_attempt) == expected
    assert fallback_cache_root(relocation_case) == expected
    assert fallback_cache_root(relocation_case_run) == expected

    case_attempt.mkdir(parents=True)
    case_run_attempt.mkdir(parents=True)
    cache_1 = node_cache(case_attempt, hostname="node-local")
    cache_2 = node_cache(case_run_attempt, hostname="node-local")
    assert cache_1 == cache_2
    assert cache_1.is_relative_to(expected / "kit-cache" / f"uid-{os.getuid()}")


def test_reclaim_fallback_cache_reclaims_regenerable_and_retains_station_layers(tmp_path, monkeypatch):
    monkeypatch.delenv("M2A_CACHE_ROOT", raising=False)
    run_root = tmp_path.resolve() / "eval-run"
    attempt = run_root / "cases" / "CP02_00" / "attempt-01"
    attempt.mkdir(parents=True)

    cache = node_cache(attempt, hostname="node-local")
    with cache_use_lock(cache, blocking=False):
        expected_bytes = _populate_cache(cache)

    receipt = reclaim_fallback_cache(cache)

    assert receipt["status"] == "reclaimed"
    assert receipt["cache"] == str(cache)
    assert receipt["reclaimed_paths"] == list(CACHE_REGENERABLE)
    assert receipt["reclaimed_bytes"] == expected_bytes
    assert receipt["retained_paths"] == list(CACHE_RETAINED)

    for name in CACHE_REGENERABLE:
        assert not (cache / name).exists()
    assert cache.is_dir()
    assert (cache / "active.lock").is_file()
    assert (cache / "station-layers" / "station.usda").read_text(encoding="utf-8") == "#usda 1.0\n"

    bad_dir = tmp_path.resolve() / "not-a-kit-cache"
    bad_dir.mkdir()
    with pytest.raises(ValueError, match="kit-cache"):
        reclaim_fallback_cache(bad_dir)


def test_reclaim_fallback_cache_skips_when_lock_sh_is_held(tmp_path, monkeypatch):
    monkeypatch.delenv("M2A_CACHE_ROOT", raising=False)
    run_root = tmp_path.resolve() / "eval-run"
    attempt = run_root / "cases" / "CP03_00" / "attempt-01"
    attempt.mkdir(parents=True)

    cache = node_cache(attempt, hostname="node-local")
    _populate_cache(cache)

    with cache_use_lock(cache, blocking=False):
        receipt = reclaim_fallback_cache(cache)

    assert receipt == {
        "status": "skipped_busy",
        "cache": str(cache),
        "reclaimed_paths": [],
        "reclaimed_bytes": 0,
        "retained_paths": list(CACHE_RETAINED),
    }
    for name in CACHE_REGENERABLE:
        assert (cache / name / f"{name}.bin").is_file()
    assert (cache / "station-layers" / "station.usda").is_file()


def test_reclaim_fallback_cache_rejects_symlink_injection_without_deleting(tmp_path, monkeypatch):
    monkeypatch.delenv("M2A_CACHE_ROOT", raising=False)
    root = tmp_path.resolve()
    attempt = root / "eval-run" / "cases" / "CP04_00" / "attempt-01"
    attempt.mkdir(parents=True)

    cache = node_cache(attempt, hostname="node-local")
    _populate_cache(cache)

    outside = root / "outside-secret.txt"
    outside.write_text("keep-me", encoding="utf-8")
    (cache / "textures" / "escape").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        reclaim_fallback_cache(cache)

    assert outside.read_text(encoding="utf-8") == "keep-me"
    for name in CACHE_REGENERABLE:
        assert (cache / name / f"{name}.bin").is_file()
    assert (cache / "station-layers" / "station.usda").is_file()
