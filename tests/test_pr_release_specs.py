from dataclasses import replace

import pytest

from mind2act_eval import public_layouts
from mind2act_eval.contracts import InstanceSpec
from mind2act_eval.scoring import SCORING_VERSION
from mind2act_eval.spec_identity import spec_digest
from mind2act_eval.tasks.PR4 import instances as cloth
from mind2act_eval.tasks.PR5 import instances
from mind2act_eval.tasks.PR6 import instances as dominos


@pytest.fixture
def released_spec():
    """Reconstruct the public PR5 example from its shipped asset and input metadata."""
    identity = ("PR5", "easy", "VAL_PR5_easy_001")
    files = public_layouts.catalogue()[identity]["runtime_files"]
    assets = {name: row["path"] for name, row in files.items()}
    materials = dict(mdl_base="assets/sdk/mdl/core/Base", mdl_core="assets/sdk/mdl/core/mdl",
                     mdl_rtx="assets/sdk/mdl/rtx")
    pins = {name: row["sha256"] for name, row in files.items() if name != "x5"}
    pins["station"] = "37c950d55f8d8c586e51fefb7cfbfe80c71c77c8de3fb25144ef881498d1cc5e"
    pins["authoring_receipt"] = "2231cbd355943f99572bbdb0104df3101cc6669c93f8b6b455b752d95e6ee5a1"
    assets["authoring_receipt"] = f"resources/{pins['authoring_receipt']}/source-authoring.json"
    case = dict(id="easy/train/004", level="easy", split="train", index=4,
                design=instances.CONFIG_VERSION, angle_step_deg=45, tolerance_status="user_confirmed_20261022",
                stamps=[dict(id="A", card_xy=[0., .025], holder_xy=[.02, -.2], arm="Right",
                             box_wh=[.1, .1], target_yaw=-45., yaw_tol=5., press_azimuth_deg=None)])
    return InstanceSpec(
        "PR5", identity[2], "easy", instances.SOURCE_ID, instances.CONFIG_VERSION,
        "PR5-independent-validation-runtime-v1", "v1", seed=4, assets=assets | materials,
        config=dict(source_case=case, source_config_sha256=instances.digest(case), asset_sha256=pins,
                    scoring_version="mind2act-final-scoring-20261105", robot_rest=instances.source_rest(),
                    instruction=instances.instruction("easy"), goal_recipe=instances.goal_recipe("easy"),
                    material_mdl_search_asset_ids=list(materials), layout_split="validation", layout_profile="clean"),
    )


def test_released_pr_spec_and_current_custom_input(released_spec):
    assert public_layouts.verify(released_spec)["split"] == "validation"
    assert instances.validate(released_spec) == released_spec.config["source_case"]
    custom = replace(released_spec, instance_id="custom",
                     config=dict(released_spec.config, scoring_version=SCORING_VERSION))
    assert instances.validate(custom) == custom.config["source_case"]
    for field in ("instruction", "goal_recipe", "scoring_version"):
        with pytest.raises(ValueError):
            instances.validate(replace(custom, config={**custom.config, field: "changed"}))


def test_released_pr_spec_requires_original_identity_and_digest(released_spec, monkeypatch):
    spec = released_spec
    altered = replace(spec, asset_version="replacement")
    row = public_layouts.validate(spec)
    monkeypatch.setitem(row, "spec_sha256", spec_digest(altered))
    for changed in (
        altered, replace(spec, instance_id="VAL_PR5_easy_002"), replace(spec, difficulty="hard"),
        replace(spec, task_id="PR4"), replace(spec, config=dict(spec.config, layout_split="train")),
        replace(spec, config=dict(spec.config, instruction="changed")),
        replace(spec, config=dict(spec.config, scoring_version="mind2act-final-scoring-20261106")),
    ):
        with pytest.raises(ValueError):
            instances.validate(changed)
    assert instances.validate(spec) == spec.config["source_case"]


@pytest.mark.parametrize("task, module, case", [
    ("PR4", cloth, dict(
        level="easy", source_seed=1, initial_points_sha256="a" * 64,
        origin=dict(grid=[81, 81], particles=6561, physical_model="native_surface_FEM_cloth",
                    attachments=[], kinematic_nodes=[], adhesion=0, youngs_modulus_pa=1e7,
                    dynamic_friction=1., body_path="/World/DustCloth", initial_points_sha256="a" * 64))),
    ("PR6", dominos, dict(
        task="CP11", public_task_id="PR8", version=dominos.CONFIG_VERSION, difficulty="easy", seed=1,
        physics_hz=120, control_hz=30, push_budget=8, stall_ticks=360, stable_ticks=60, cue_ticks=600,
        scene_profile="cp-aligned", bell=dict(mechanism="hollow_shell_passive_clapper_v1"),
        objects=dict.fromkeys(["bell", "clapper"] + [f"domino{i}" for i in range(1, 6)]),
        prop_solver=dict(position_iterations=128, velocity_iterations=8),
        route_region=dict(centerline=[[0., 0.], [1., 1.]]))),
])
def test_custom_pr_input_requires_current_version(task, module, case):
    instruction, recipe = module.public_inputs("easy")
    config = dict(source_case=case, robot_rest=module.source_rest(), instruction=instruction,
                  goal_recipe=recipe, scoring_version=SCORING_VERSION)
    config["portable_config_sha256" if task == "PR4" else "source_config_sha256"] = module.digest(case)
    spec = InstanceSpec(task, "custom", "easy", module.SOURCE_ID, module.CONFIG_VERSION,
                        "custom", "v1", seed=1, config=config)
    module.validate(spec)
    with pytest.raises(ValueError, match="layout differs from the released example"):
        module.validate(replace(spec, config=dict(config, scoring_version="mind2act-final-scoring-20261105")))
    for field in ("instruction", "goal_recipe", "scoring_version"):
        with pytest.raises(ValueError):
            module.validate(replace(spec, config={**config, field: "changed"}))
