from importlib import import_module
import sys
from types import SimpleNamespace

import numpy as np
import pxr
import pytest
from pxr import Usd, UsdGeom, UsdPhysics


class PhysxMetadata:
    """Record the PhysX settings on USD prims when only usd-core is available."""

    def __init__(self, prim):
        self.prim = prim

    def CreateDisableGravityAttr(self, value):
        self.prim.SetCustomDataByKey("disableGravity", value)

    def CreateSolverPositionIterationCountAttr(self, value):
        self.prim.SetCustomDataByKey("solverPositionIterationCount", value)

    def CreateSolverVelocityIterationCountAttr(self, value):
        self.prim.SetCustomDataByKey("solverVelocityIterationCount", value)

    def CreateThresholdAttr(self, value):
        self.prim.SetCustomDataByKey("threshold", value)

    def CreateContactOffsetAttr(self, value):
        self.prim.SetCustomDataByKey("contactOffset", value)

    def CreateRestOffsetAttr(self, value):
        self.prim.SetCustomDataByKey("restOffset", value)


@pytest.fixture(params=["Left", "Right"])
def side(request):
    return request.param


@pytest.fixture
def physx_metadata(monkeypatch):
    try:
        from pxr import PhysxSchema
    except ImportError:
        api = SimpleNamespace(Apply=PhysxMetadata)
        monkeypatch.setattr(pxr, "PhysxSchema", SimpleNamespace(
            PhysxRigidBodyAPI=api, PhysxContactReportAPI=api, PhysxCollisionAPI=api,
        ), raising=False)


@pytest.fixture
def board(physx_metadata):
    support = import_module("mind2act_eval.tasks.CP09.mechanism.easy_board_support")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/CP09/Work").AddTranslateOp()
    UsdGeom.Mesh.Define(stage, "/World/CP09/Work/ActualInk")
    UsdGeom.Xform.Define(stage, "/World/CP09/StorageMachine")
    hands = ("Left", "Right")
    joints = np.r_[np.zeros(6), 0.01, 0.01]
    env = SimpleNamespace(
        stage_usd=stage,
        board_surface_z=support.BODY_Z + 0.01,
        w={"ink_meshes": {}, "roots": {}},
        robots={hand: SimpleNamespace(get_joint_positions=joints.copy) for hand in hands},
        kin={hand: SimpleNamespace() for hand in hands},
        contact_pairs={},
        tick=600,
        gripper_opening=dict.fromkeys(hands, 0.01),
        grasp_latches={"eraser": False, "pen": False},
        commands={hand: joints.copy() for hand in hands},
    )
    board = support.BoardSupport(env)
    board.body = SimpleNamespace(
        get_world_pose=lambda: (support.STORAGE_CENTER.copy(), np.array([1, 0, 0, 0])),
    )
    for hand in hands:
        env.kin[hand].fk = lambda _, hand=hand: (board.grip_position(hand), np.eye(3))
    return board


ROOT = "/World/CP09/Board"
PAD = "CP09RubberPad"
COLLISION = "collisions/finger"


def finger(side, link, collider=PAD):
    return f"/World/Robot{side}/Asset/{link}/{collider}"


def bridge(side):
    return f"{ROOT}/Visuals/{side}HandleBridge"


def set_pad_contacts(board, side):
    board.env.contact_pairs = {
        (bridge(side), finger(side, "link7")): (True, 1e-6, 0.0),
        (finger(side, "link8", f"{PAD}/mesh"), bridge(side)): (True, 1e-6, 0.0),
    }


@pytest.mark.parametrize("colliders", [
    pytest.param((PAD, f"{PAD}/mesh"), id="pads"),
    pytest.param((COLLISION, COLLISION), id="native"),
    pytest.param((COLLISION, PAD), id="mixed"),
])
def test_bilateral_handle_contacts(board, side, colliders):
    link7_collider, link8_collider = colliders
    board.env.contact_pairs = {
        (bridge(side), finger(side, "link7", link7_collider)): (True, 1e-6, 0.00005),
        (finger(side, "link8", link8_collider), bridge(side)): (True, 0.0, 0.0),
    }
    assert board.contacts(side) == [True, True]


@pytest.mark.parametrize("invalid_contact", [
    "single-finger", "other-hand", "other-bridge", "handle-mount", "link6",
    "visuals", "pad-prefix", "separation", "impulse", "inactive",
])
def test_rejects_invalid_second_contact(board, side, invalid_contact):
    other = "Right" if side == "Left" else "Left"
    pairs = {
        "other-hand": (bridge(side), finger(other, "link8")),
        "other-bridge": (bridge(other), finger(side, "link8")),
        "handle-mount": (f"{ROOT}/Visuals/{side}NearHandleMount", finger(side, "link8")),
        "link6": (bridge(side), finger(side, "link6")),
        "visuals": (bridge(side), finger(side, "link8", "visuals/finger")),
        "pad-prefix": (bridge(side), finger(side, "link8", f"{PAD}Extra/mesh")),
    }
    readings = {
        "separation": (True, 1e-6, 0.000051),
        "impulse": (True, 1e-8, 0.00001),
        "inactive": (False, 1e-6, 0.0),
    }
    valid_reading = (True, 1e-6, 0.0)
    board.env.contact_pairs = {(bridge(side), finger(side, "link7")): valid_reading}
    if invalid_contact != "single-finger":
        pair = pairs.get(invalid_contact, (bridge(side), finger(side, "link8")))
        board.env.contact_pairs[pair] = readings.get(invalid_contact, valid_reading)
    assert board.contacts(side) == [True, False]


def test_rejects_contacts_beyond_tcp_distance(board, side):
    set_pad_contacts(board, side)
    board.env.kin[side].fk = lambda _: (board.grip_position(side) + [0.036, 0, 0], np.eye(3))
    assert board.contacts(side) == [False, False]


def sample_steps(board, steps):
    for _ in range(steps):
        board.sample()
        board.env.tick += 1


def assert_storage_locked(board, side):
    assert not board.latches[side]
    assert not board.storage_released
    assert board.env.stage_usd.GetPrimAtPath(f"{ROOT}/StorageClip").IsValid()
    assert not board.env.stage_usd.GetPrimAtPath(f"{ROOT}/{side}VerifiedFrameGrasp").IsValid()


def test_storage_release_requires_24_consecutive_bilateral_contacts(board, side):
    set_pad_contacts(board, side)
    sample_steps(board, 23)
    assert board.contact_run[side] == 23
    assert_storage_locked(board, side)

    board.env.contact_pairs.pop((finger(side, "link8", f"{PAD}/mesh"), bridge(side)))
    sample_steps(board, 1)
    assert board.contact_run[side] == 0
    assert_storage_locked(board, side)

    set_pad_contacts(board, side)
    sample_steps(board, 23)
    assert board.contact_run[side] == 23
    assert_storage_locked(board, side)

    sample_steps(board, 1)
    assert board.contact_run[side] == 24
    assert board.latches[side] and board.storage_released
    assert not board.env.stage_usd.GetPrimAtPath(f"{ROOT}/StorageClip").IsValid()
    joint = UsdPhysics.FixedJoint.Get(board.env.stage_usd, f"{ROOT}/{side}VerifiedFrameGrasp")
    assert [str(path) for path in joint.GetBody1Rel().GetTargets()] == [ROOT]
    assert board.retrieval_events[0]["tick"] == board.env.tick - 1


@pytest.mark.parametrize("gate", ["opening", "tool"])
def test_storage_release_rejects_ineligible_grasp(board, side, gate):
    set_pad_contacts(board, side)
    if gate == "opening":
        board.env.gripper_opening[side] = 0.018
    else:
        board.env.grasp_latches["eraser" if side == "Left" else "pen"] = True

    sample_steps(board, 24)
    assert board.contact_run[side] == 0
    assert_storage_locked(board, side)


def test_storage_release_at_tick_600(board, side):
    board.env.tick = 576
    set_pad_contacts(board, side)
    sample_steps(board, 24)
    assert board.contact_run[side] == 24
    assert_storage_locked(board, side)

    sample_steps(board, 1)
    assert board.latches[side] and board.storage_released
    assert board.retrieval_events[0]["tick"] == 600


@pytest.fixture
def gripper(monkeypatch):
    from mind2act_eval.robot import X5Robot

    monkeypatch.setitem(sys.modules, "isaacsim.core.utils.types",
                        SimpleNamespace(ArticulationAction=SimpleNamespace))
    robot = X5Robot()
    joints = {side: np.r_[np.zeros(6), .006, .014] for side in ("Left", "Right")}
    targets = {}
    for side in joints:
        def apply_action(action, side=side):
            targets[side] = action.joint_positions.copy()
            joints[side][6:] = np.maximum(0., targets[side][6:])

        robot._arms[side.lower()] = SimpleNamespace(
            get_joint_positions=lambda side=side: joints[side], apply_action=apply_action)
    return robot, joints, targets


@pytest.mark.parametrize(("kind", "side", "opening"), [
    ("eraser", "Left", (.020, .022)),
    ("pen", "Right", (.008, .009)),
    ("board", "Left", (.009, .008)),
    ("board", "Right", (.008, .009)),
    ("cap", "Left", (.011, .012)),
])
def test_verified_cp09_latch_retains_both_fingers(
        physx_metadata, gripper, tmp_path, kind, side, opening):
    from mind2act_eval.contracts import Action
    from mind2act_eval.tasks.CP09.mechanism.environment import Environment
    from mind2act_eval.tasks.CP09.scene import NativeSensors

    robot, joints, targets = gripper
    robot.bind_task_instance(SimpleNamespace(task_id="CP09"), tmp_path)
    joints[side][6:] = opening
    prefix = "mind2act_eval.tasks.CP09.mechanism."
    tools = import_module(prefix + "medium_tools")
    support = import_module(prefix + "easy_board_support")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/CP09/Work").AddTranslateOp()
    UsdGeom.Mesh.Define(stage, "/World/CP09/Work/ActualInk")
    UsdGeom.Xform.Define(stage, "/World/CP09/StorageMachine")
    pose = SimpleNamespace(get_world_pose=lambda: (np.array([0., .31, .914]), [1., 0., 0., 0.]))
    kin = {hand: SimpleNamespace(fk=lambda _: (np.zeros(3), np.eye(3))) for hand in joints}
    env = Environment(
        dict(stage=stage, case=dict(difficulty="medium", color_count=1),
             target=np.zeros((8, 8), dtype=np.uint8), board_z=.9, ink_meshes={}, roots={}),
        {hand: robot._arms[hand.lower()] for hand in joints}, kin,
        SimpleNamespace(current_time=0.), tools,
    )
    env.tick = 600
    env.tools = dict(eraser=pose, pen=pose)
    env.board_support = support.BoardSupport(env)
    env.board_support.body = pose
    env.caps = tools.PullCaps(env)
    env.caps.bodies[1] = pose
    def noop():
        pass

    env._boards = env.board_support.sample = env.caps.sample = noop
    tool_grasp = kind in ("eraser", "pen")
    if tool_grasp:
        root = env.tool_root(kind)
        UsdGeom.Xform.Define(stage, root)
        env.initial_tool_positions = {tool: np.array([0., .31, .86]) for tool in env.tools}
        kin[side].fk = lambda _: (np.array([0., .31, .914 + env.grip_height[kind]]), np.eye(3))
        env.grasp_contact_ticks[kind] = env.lift_ticks[kind] = 23
        joint = root + "/VerifiedGraspLatch"
    elif kind == "board":
        root = support.ROOT
        env._measure_pickup = noop
        env.board_support.sample = lambda: env.board_support._attach(side)
        joint = root + f"/{side}VerifiedFrameGrasp"
    else:
        root = tools.cap_root(1)
        env._measure_pickup = noop
        UsdPhysics.FilteredPairsAPI.Apply(UsdGeom.Xform.Define(stage, root).GetPrim()).CreateFilteredPairsRel()
        env.grasp_latches["pen"] = True  # A held marker is the cap grasp precondition.
        env.caps.sample = lambda: env.caps._attach(1)
        joint = root + "/VerifiedCapGrasp"

    sensors = NativeSensors(env, stage, None, tools)
    sensors.robot = robot
    collider = root + "/Grip"
    stale_pairs = {(collider, finger(side, "link7")), (finger(side, "link8"), collider)}
    other_side = "Right" if side == "Left" else "Left"
    untouched_pairs = {(collider, finger(other_side, "link7")),
                       (root + "Other/Grip", finger(side, "link7"))}
    env.contact_pairs.update(dict.fromkeys(stale_pairs | untouched_pairs, (True, 1e-6, 0.)))

    def sample_grasps(tick):
        env.tick = tick
        env.gripper_opening.update({hand: float(np.mean(q[6:])) for hand, q in joints.items()})
        sensors._sample_grasps()

    sensors.before_step(600)
    sample_grasps(600)
    assert stage.GetPrimAtPath(joint)
    env.board_support.sample = env.caps.sample = noop
    if tool_grasp:
        assert len(env.pickup_events) == 1
        assert env.pickup_events[0]["lift_m"] > .040
        assert env.lift_ticks[kind] == 24

    def send(value):
        robot.apply(Action((0.,) * 6, (0.,) * 6, value if side == "Left" else 0.,
                           value if side == "Right" else 0.))

    def readback(tick):
        env.previous_finger_commands = {hand: q[6:].copy() for hand, q in env.commands.items()}
        sensors.before_step(tick)

    joints[side][6:] -= .001  # Both measured fingers drift inward.
    send(0.)
    assert targets[side][6:] == pytest.approx(opening)
    assert not robot.gripper_open_requested(side.lower())
    joints[side][6:] += .0001  # Increasing readbacks alone must not release the wide eraser.
    readback(601)
    sample_grasps(601)
    assert stage.GetPrimAtPath(joint)
    latched_lift_ticks = env.lift_ticks[kind] if tool_grasp else None
    released = False
    for tick in range(602, 612):
        readback(tick)
        released |= not stage.GetPrimAtPath(joint)
        send(1.)
        sample_grasps(tick)
        if released:
            assert not stage.GetPrimAtPath(joint), "grasp reattached in the release tick"
            assert stale_pairs.isdisjoint(env.contact_pairs)
            assert untouched_pairs <= env.contact_pairs.keys()
    assert released
    assert np.mean(joints[side][6:]) > .020
    if tool_grasp:
        assert latched_lift_ticks == 24
        assert env.grasp_contact_ticks[kind] == env.lift_ticks[kind] == 0
        assert len(env.pickup_events) == 1
        # A new contact report while fully open must not restart the pickup count.
        env.contact_pairs.update(dict.fromkeys(stale_pairs, (True, 1e-6, 0.)))
        readback(612)
        send(1.)
        sample_grasps(612)
        assert env.grasp_contact_ticks[kind] == env.lift_ticks[kind] == 0
        for pair in stale_pairs:
            del env.contact_pairs[pair]
    for tick in range(613, 623):
        readback(tick)
        send(0.)
        sample_grasps(tick)
        assert not stage.GetPrimAtPath(joint)
    assert joints[side][6:] == pytest.approx((0., 0.))
    sensors.close()


def test_other_task_keeps_legacy_gripper_targets(gripper, tmp_path):
    from mind2act_eval.contracts import Action
    from mind2act_eval.robot import limited_target, normalized_target

    robot, joints, targets = gripper
    robot.bind_task_instance(SimpleNamespace(task_id="CP10"), tmp_path)
    with pytest.raises(RuntimeError, match="bound CP09 task"):
        robot.set_gripper_min_opening("left", (.006, .014))
    left_arm, right_arm = (.1,) * 6, (-.1,) * 6
    expected = {side: (*arm, *limited_target(normalized_target(value)[0], joints[side][6]))
                for side, arm, value in (("Left", left_arm, 1.), ("Right", right_arm, 0.))}
    robot.apply(Action(left_arm, right_arm, 1., 0.))
    for side in joints:
        np.testing.assert_array_equal(targets[side], expected[side])
        assert not robot.gripper_open_requested(side.lower())
