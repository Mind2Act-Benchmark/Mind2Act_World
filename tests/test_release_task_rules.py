from types import SimpleNamespace

import numpy as np
import pytest

from mind2act_eval import mini_layouts
from mind2act_eval.sim.contacts import ContactLedger
from mind2act_eval.tasks.CP10 import original_inputs
from mind2act_eval.tasks.CP10.protocol import PROTOCOL_ID, RETENTION
from mind2act_eval.tasks.CP10.scene import ArenaScene, OBJECT_ROOT, ROOT, validate_binding
from mind2act_eval.tasks.PR6.mechanism.dominos import Dominos
from mind2act_eval.tasks.S2.source_rules.buttons import Task as DirectionalBoard


def test_cp10_mini_binding_checks_derived_scene(monkeypatch, tmp_path):
    source = dict(task="CP10", difficulty="easy", seed=1)
    spec = SimpleNamespace(
        task_id="CP10", difficulty="easy", seed=1, instance_id="synthetic",
        config=dict(layout_split="mini", source_config=source,
                    collection_protocol=dict(RETENTION), rule_version=PROTOCOL_ID),
    )
    # Replace catalogue admission and arena checks for this synthetic layout.
    admitted = []
    monkeypatch.setattr(mini_layouts, "validate", admitted.append)
    monkeypatch.setattr(original_inputs, "_static_geometry", lambda config: None)
    derived = tmp_path / "derived.usda"
    derived.write_text("#usda 1.0\n")
    assets = SimpleNamespace(resolve={"scene": derived, "station": derived}.__getitem__)

    with pytest.raises(ValueError, match="CP10 mini derived scene requires one static pool"):
        validate_binding(spec, assets)
    assert admitted == [spec]


@pytest.mark.parametrize(("scenario", "expected"), [
    ("double", (0, 1)),
    ("triple", (0, 1, 2)),
    ("cross-net", (0,)),
    ("paddle", (0,)),
    ("robot", (0,)),
])
def test_cp10_transitive_net_support(scenario, expected):
    scene = object.__new__(ArenaScene)
    scene.names = ("ball2", "ball1", "ball0")
    scene.emitted = set(scene.names)
    scene.config = {
        "arena": dict(court_size=(1., 1.), court_center=(0., 0.),
                      collector_length_m=dict(near=.2, far=.2)),
        "objects": {name: dict(size=(.04,) * 3, asset="authored_sphere")
                    for name in scene.names},
    }
    middle_y = -.6 if scenario == "cross-net" else .6
    positions = np.array([[0., .6, .10], [0., middle_y, .06], [0., .6, .02]])
    scene.objects = SimpleNamespace(
        get_world_poses=lambda: (positions, np.tile([1., 0., 0., 0.], (3, 1))),
        get_velocities=lambda: np.zeros((3, 6)),
    )
    scene.indices = dict(Yaw=0, Pitch=1, Slide=2)
    scene.launcher = SimpleNamespace(get_joint_positions=lambda: np.zeros(3),
                                     get_joint_velocities=lambda: np.zeros(3))
    ledger = ContactLedger()
    scene.ctx = SimpleNamespace(sim=SimpleNamespace(contacts=ledger))
    scene.active_contacts = {}

    def support(upper, lower):
        ledger.record(upper, lower, active=True, impulse_ns=1., separation_m=0.,
                      normals_on_collider0=[(0., 0., 1.)])
        scene.active_contacts[tuple(sorted((upper, lower)))] = dict(active=True, physical=True)

    base, middle, top = (OBJECT_ROOT + f"ball{i}" for i in range(3))
    support(base, ROOT + "/Nets/Far/Mesh")
    support(middle, base)
    if scenario != "double":
        support(top, middle)
    if scenario == "paddle":
        support(middle, OBJECT_ROOT + "paddle/Face")
    if scenario == "robot":
        support(middle, "/World/RobotLeft/Asset/link7/Pad")

    rows = scene._measure(1)["bodies"]
    assert tuple(i for i in range(3) if rows[f"ball{i}"]["support_nets"]["far"]) == expected
    assert all(not row["support_nets"]["near"] for row in rows.values())


@pytest.mark.parametrize(("prefix", "idle", "reason"), [
    (0, 360, "push_not_first_domino"),
    (1, 360, "push_not_first_domino"),
    (2, 359, "restart_before_stall_wait"),
    (2, 360, None),
    (2, 361, None),
])
def test_pr6_later_domino_restart(prefix, idle, reason):
    game = Dominos(dict(cue_ticks=0, stall_ticks=360, push_budget=8))
    game.phase = "chain"
    game.chain = ["first", "middle", "last"]
    game.event("physical_domino_setup_ready")
    root = "/World/Task/Objects/"

    def sample(tick, falling=(), moving=(), contacts=()):
        game.sample(dict(tick=tick, bodies={
            name: dict(position=[0., 0., .1], lower=[-.01, -.01, .05], upper=[.01, .01, .15],
                       orientation_wxyz=[.6, .8, 0., 0.] if name in falling else [1., 0., 0., 0.],
                       linear=[.1, 0., 0.] if name in moving else [0., 0., 0.],
                       angular=[0., 0., 0.], contacts=[])
            for name in (*game.chain, "bell", "clapper")
        }, contact_events=[dict(pair=pair, active=True, contact_count=1, min_separation_m=0.)
                           for pair in contacts]))

    def robot_push(name):
        return (root + name + "/Shape", "/World/RobotLeft/Pad")

    sample(0)
    fallen = []
    if prefix:
        fallen.append("first")
        sample(1, falling=fallen, moving=fallen, contacts=[robot_push("first")])
        if prefix == 2:
            fallen.append("middle")
            sample(2, falling=fallen, moving=["middle"],
                   contacts=[(root + "first/Shape", root + "middle/Shape")])
    assert game.fallen == set(fallen)
    tick = game.last_progress + idle
    sample(tick - 1, falling=fallen)
    sample(tick, falling=fallen, moving=["last"], contacts=[robot_push("last")])
    if reason is not None:
        assert game.facts()["reason"] == reason
        assert game.facts()["score"] == 0
        return

    assert "last" in game.activated
    assert game.events[-1] == dict(tick=tick, kind="physical_chain_push", item="last",
                                   pushes=2, restart=True)
    sample(tick + 1, falling=[*fallen, "last"], moving=["last"], contacts=[
        (root + "last/Shape", root + "bell/Shape"),
        (root + "bell/Shape", root + "clapper/Shape"),
    ])
    facts = game.facts()
    assert facts["success"] and facts["clapper_struck"] and facts["score"] == 100


@pytest.mark.parametrize("dead_zone", [.001, .002, .002999])
def test_s2_chord_keeps_unreturned_keys(dead_zone):
    rule = object.__new__(DirectionalBoard)
    directions = dict(up=(0, 1), down=(0, -1), left=(-1, 0), right=(1, 0))
    rule.config = dict(
        cue_ticks=0, board=dict(size=3, origin=[0., 0.], cell_size=.1, blocked=[],
                                start=[1, 1], goal=[2, 2]),
        objects=dict(slider=dict(position=[.15, .15, .05])),
        direction_control=dict(buttons=directions, cell_delta=directions,
                               press_depth_m=.003, release_depth_m=.001, arrival_tolerance_m=.001),
    )
    rule.tick, rule.status, rule.events = 0, "running", []
    rule.bodies = {"slider": SimpleNamespace(center=(.15, .15, .05), lower=(.14, .14, .04),
                                             upper=(.16, .16, .06), contacts=(), supports=(),
                                             quiet=lambda _: True)}
    rule.start()

    def sample(**depths):
        rule.advance({"direction_buttons": {
            key: dict(depth_m=depths.get(key, 0.), robot_contact=key in depths)
            for key in directions
        }})
        rule.tick += 1

    sample(up=.003)
    assert rule.commands == 1
    sample(up=dead_zone, left=.003, right=.003)
    assert rule.return_keys == ("up", "left", "right")
    sample(up=dead_zone, down=.003)
    assert rule.return_keys == ("up",)
    assert rule.commands == 1
    sample(up=.0009)
    assert rule.button_armed
    sample(down=.003)
    assert rule.commands == 2
    assert [event["button"] for event in rule.events if event["kind"] == "stage_command"] == ["up", "down"]
