from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import textwrap

from mind2act_eval.batch import EpisodeJob, run_attempt
from mind2act_eval.contracts import ConsumerKind, InstanceSpec
from mind2act_eval.episode_storage import (
    CACHE_REGENERABLE,
    CACHE_RETAINED,
    cache_use_lock,
    node_cache,
)


def _demo_spec() -> InstanceSpec:
    return InstanceSpec(
        task_id="demo",
        instance_id="demo-0",
        difficulty="easy",
        source_id="unit-test",
        config_version="v1",
        asset_version="v1",
        protocol_version="v1",
    )


def _worker_script() -> str:
    return textwrap.dedent(
        """
        import json
        import os
        from pathlib import Path
        import sys

        from mind2act_eval.contracts import ConsumerKind, Result, Termination
        from mind2act_eval.episode_storage import CACHE_REGENERABLE, worker_cache
        from mind2act_eval.runner import write_json
        from mind2act_eval.sealing import seal_worker_outputs

        output = Path(sys.argv[sys.argv.index("--output") + 1])
        cache = worker_cache()
        assert cache is not None, "worker_cache() must resolve inherited node cache"

        for name in CACHE_REGENERABLE:
            (cache / name / f"{name}.cache").write_bytes(b"x" * 64)
        (cache / "station-layers" / "retained.usda").write_text("#usda 1.0\\n", encoding="utf-8")

        result = Result(
            task_id="demo",
            instance_id="demo-0",
            score=100.0,
            termination=Termination.COMPLETED,
            infra_valid=True,
            consumer_kind=ConsumerKind.MODEL,
            model_tested=True,
        )
        write_json(output / "result.json", result)
        write_json(output / "evidence.json", {"ok": True})
        write_json(output / "score.json", {"score": 100.0})
        pid = os.getpid()
        write_json(
            output / "run-episode-returned.json",
            {"schema": "mind2act_eval.worker_lifecycle.v1", "stage": "run_episode_returned", "pid": pid, "infra_valid": True},
        )
        write_json(
            output / "worker-returned.json",
            {"schema": "mind2act_eval.worker_lifecycle.v1", "stage": "worker_returned", "pid": pid, "exit_code": 0},
        )
        write_json(
            output / "cli-returned.json",
            {"schema": "mind2act_eval.worker_lifecycle.v1", "stage": "cli_returned", "pid": pid, "exit_code": 0},
        )
        seal_worker_outputs(output, expected_consumer=ConsumerKind.MODEL)
        """
    ).strip()


def _demo_job() -> EpisodeJob:
    return EpisodeJob(
        spec=_demo_spec(),
        argv=(sys.executable, "-c", _worker_script()),
        consumer_kind=ConsumerKind.MODEL,
        wall_s=30.0,
        retries=0,
    )


def test_run_attempt_fallback_hoists_warns_and_reclaims_when_idle(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("M2A_CACHE_ROOT", raising=False)
    run_root = tmp_path.resolve() / "eval-run"
    attempt_dir = run_root / "cases" / "CP01_00" / "attempt-01"

    result = run_attempt(_demo_job(), attempt_dir, poll_s=0.02)
    captured = capsys.readouterr()

    assert result.infra_valid is True
    assert captured.out == ""
    assert "M2A_CACHE_ROOT" in captured.err
    assert str(run_root / ".mind2act-cache") in captured.err

    hoisted_cache_root = run_root / ".mind2act-cache"
    assert hoisted_cache_root.is_dir()
    assert not (attempt_dir.parent / ".mind2act-cache").exists()

    batch_exit = json.loads((attempt_dir / "batch-exit.json").read_text(encoding="utf-8"))
    assert batch_exit["cache_mode"] == "fallback"
    reclaim = batch_exit["fallback_cache_reclaim"]
    assert reclaim is not None
    assert reclaim["status"] == "reclaimed"
    assert reclaim["reclaimed_paths"] == list(CACHE_REGENERABLE)
    assert reclaim["reclaimed_bytes"] == 64 * len(CACHE_REGENERABLE)
    assert reclaim["retained_paths"] == list(CACHE_RETAINED)

    cache_dir = Path(reclaim["cache"])
    assert cache_dir.is_relative_to(hoisted_cache_root / "kit-cache" / f"uid-{os.getuid()}")
    for name in CACHE_REGENERABLE:
        assert not (cache_dir / name).exists()
    assert (cache_dir / "active.lock").is_file()
    assert (cache_dir / "station-layers" / "retained.usda").read_text(encoding="utf-8") == "#usda 1.0\n"


def test_run_attempt_fallback_skips_reclaim_when_concurrent_lock_sh_held(tmp_path, monkeypatch):
    monkeypatch.delenv("M2A_CACHE_ROOT", raising=False)
    run_root = tmp_path.resolve() / "eval-run"
    attempt_dir = run_root / "cases" / "CP02_00" / "attempt-01"

    precreated_cache = node_cache(attempt_dir)
    with cache_use_lock(precreated_cache, blocking=False):
        result = run_attempt(_demo_job(), attempt_dir, poll_s=0.02)

    assert result.infra_valid is True
    batch_exit = json.loads((attempt_dir / "batch-exit.json").read_text(encoding="utf-8"))
    assert batch_exit["cache_mode"] == "fallback"
    reclaim = batch_exit["fallback_cache_reclaim"]
    assert reclaim["status"] == "skipped_busy"
    assert reclaim["reclaimed_paths"] == []
    assert reclaim["reclaimed_bytes"] == 0

    for name in CACHE_REGENERABLE:
        assert (precreated_cache / name / f"{name}.cache").read_bytes() == b"x" * 64
    assert (precreated_cache / "station-layers" / "retained.usda").read_text(encoding="utf-8") == "#usda 1.0\n"


def test_run_attempt_configured_cache_root_retains_all_cache_files(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    configured_root = root / "node-nvme-cache"
    monkeypatch.setenv("M2A_CACHE_ROOT", str(configured_root))

    attempt_dir = root / "eval-run" / "cases" / "CP03_00" / "attempt-01"
    result = run_attempt(_demo_job(), attempt_dir, poll_s=0.02)
    captured = capsys.readouterr()

    assert result.infra_valid is True
    assert captured.out == ""
    assert captured.err == ""

    batch_exit = json.loads((attempt_dir / "batch-exit.json").read_text(encoding="utf-8"))
    assert batch_exit["cache_mode"] == "configured"
    assert batch_exit["fallback_cache_reclaim"] is None

    cache_dir = node_cache(attempt_dir)
    assert cache_dir.is_relative_to(configured_root / "kit-cache" / f"uid-{os.getuid()}")
    for name in CACHE_REGENERABLE:
        assert (cache_dir / name / f"{name}.cache").read_bytes() == b"x" * 64
    assert (cache_dir / "station-layers" / "retained.usda").read_text(encoding="utf-8") == "#usda 1.0\n"
