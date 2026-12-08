from __future__ import annotations

from collections import Counter
import hashlib
from importlib.resources import files
import importlib.util
import json
from pathlib import Path
import re
from types import SimpleNamespace

from mind2act_eval.contracts import InstanceSpec, to_json
from mind2act_eval.public_layouts import validate as validate_public
from mind2act_eval.sim import recording_cameras
from mind2act_eval.sim.asset_provenance import _catalogue as approval_catalogue
from mind2act_eval.spec_identity import spec_digest
from mind2act_eval.tasks.P2.binding import validate as validate_p2
from mind2act_eval.tasks.P2.instances import spec_from_source as p2_spec_from_source

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mini_samples():
    module_path = REPO_ROOT / "tests" / "test_mini_layouts_and_summary.py"
    spec = importlib.util.spec_from_file_location("_mini_samples", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.REAL_PR1_CLEAN, module.REAL_PR1_RANDOM
STANDARD_CAMERAS_640 = {
    "head": {"path": "/World/HeadCamera", "resolution": [640, 480]},
    "left_wrist": {
        "path": "/World/RobotLeft/Asset/camera/PhysCoWristCamera",
        "resolution": [640, 480],
    },
    "right_wrist": {
        "path": "/World/RobotRight/Asset/camera/PhysCoWristCamera",
        "resolution": [640, 480],
    },
}


def test_public_layouts_tasks_complete_and_sorted():
    data = json.loads(files("mind2act_eval.env_cfg").joinpath("public_layouts.json").read_bytes())
    tasks = data["tasks"]
    record_tasks = sorted({row["task_id"] for row in data["records"]})

    assert len(tasks) == 30
    assert tasks == sorted(tasks)
    assert "CP07" in tasks
    assert "CP09" in tasks
    assert tasks == record_tasks
    assert len(data["records"]) == 2700

    p2_splits = Counter(row["split"] for row in data["records"] if row["task_id"] == "P2")
    assert p2_splits == {"train": 60, "validation": 30}


def test_repo_camera_resolutions_are_640x480():
    configured, observations = recording_cameras(None, include_wrists=True)
    assert observations == ("head",)
    assert set(configured) == {"head", "left_wrist", "right_wrist"}
    for name, cam in configured.items():
        assert list(cam["resolution"]) == [640, 480], f"default camera {name} resolution differs"

    real_pr1_clean, real_pr1_random = _load_mini_samples()
    for sample_name, sample in (("REAL_PR1_CLEAN", real_pr1_clean), ("REAL_PR1_RANDOM", real_pr1_random)):
        for cam_name, cam in sample["config"]["cameras"].items():
            assert cam["resolution"] == [640, 480], f"{sample_name}.{cam_name} resolution differs"

    json_checked = 0
    for path in sorted((REPO_ROOT / "task").rglob("*.json")):
        data = json.loads(path.read_text())

        def walk(obj, loc=""):
            nonlocal json_checked
            if isinstance(obj, dict):
                if "cameras" in obj and isinstance(obj["cameras"], dict):
                    for cam_name, cam_val in obj["cameras"].items():
                        if isinstance(cam_val, dict) and "resolution" in cam_val:
                            json_checked += 1
                            assert cam_val["resolution"] == [640, 480], (
                                f"{path.relative_to(REPO_ROOT)}{loc}.cameras.{cam_name} = {cam_val['resolution']}"
                            )
                for key, val in obj.items():
                    walk(val, f"{loc}.{key}")
            elif isinstance(obj, list):
                for idx, val in enumerate(obj):
                    walk(val, f"{loc}[{idx}]")

        walk(data)
    assert json_checked > 0

    res_pattern = re.compile(r"resolution['\"]?\s*[:=]\s*[\[\(]\s*(\d+)\s*,\s*(\d+)\s*[\]\)]")
    py_checked = 0
    for directory in ("env", "eval", "task", "tests"):
        for path in sorted((REPO_ROOT / directory).rglob("*.py")):
            text = path.read_text()
            for match in res_pattern.finditer(text):
                py_checked += 1
                res = [int(match.group(1)), int(match.group(2))]
                assert res == [640, 480], f"{path.relative_to(REPO_ROOT)} has non-640x480 resolution {res}"
    assert py_checked >= 8


def test_p2_spec_from_source_640x480_contract(tmp_path):
    row = {
        "instance_id": "P_easy_unit_001",
        "difficulty": "easy",
        "split": "train",
        "seed": 1,
        "target_foods_bottom_to_top": ["shaomai", "baozi", "egg_tart"],
        "decoy_foods": [],
        "decoy_xyz": {},
    }
    asset_files = {}
    for asset_id, filename in (
        ("station", "station.usda"),
        ("task_scene", "task_scene.usda"),
        ("x5", "x5.usd"),
        ("food_shaomai", "shaomai.usda"),
        ("food_baozi", "baozi.usda"),
        ("food_egg_tart", "egg_tart.usda"),
    ):
        file_path = tmp_path / filename
        file_path.write_text("#usda 1.0\n")
        asset_files[asset_id] = file_path

    food_hashes = {
        food: hashlib.sha256(asset_files["food_" + food].read_bytes()).hexdigest()
        for food in row["target_foods_bottom_to_top"]
    }
    spec = p2_spec_from_source(
        row,
        assets={k: str(v.name) for k, v in asset_files.items()},
        asset_version="unit-p2-v1",
        scene_sha256=hashlib.sha256(asset_files["station"].read_bytes()).hexdigest(),
        task_scene_sha256=hashlib.sha256(asset_files["task_scene"].read_bytes()).hexdigest(),
        food_assets_sha256=food_hashes,
        instance_id="P_STEAMER_easy_unit_001",
        cameras=STANDARD_CAMERAS_640,
    )

    assert set(spec.config["cameras"]) == {"head", "left_wrist", "right_wrist"}
    for cam_name, cam in spec.config["cameras"].items():
        assert list(cam["resolution"]) == [640, 480], f"P2 {cam_name} resolution differs"

    roundtrip = InstanceSpec.from_dict(to_json(spec))
    assert spec_digest(roundtrip) == spec_digest(spec)
    assert len(spec_digest(spec)) == 64

    validated_row = validate_public(spec)
    assert validated_row["task_id"] == "P2"
    assert validated_row["split"] == "train"

    ctx = SimpleNamespace(assets=SimpleNamespace(resolve=asset_files.__getitem__))
    validated_source, geom = validate_p2(spec, ctx)
    assert validated_source["seed"] == 1
    assert set(geom["target_initial_xyz"]) == {"Tier1", "Tier2", "Tier3"}

    rec_cams, obs = recording_cameras(to_json(spec.config["cameras"]), include_wrists=True)
    assert obs == ("head", "left_wrist", "right_wrist")
    assert all(list(rec_cams[k]["resolution"]) == [640, 480] for k in obs)

    approvals = approval_catalogue()["approvals"]
    p2_approvals = [row for row in approvals if row["identity"]["task_id"] == "P2"]
    assert len(p2_approvals) == 90

