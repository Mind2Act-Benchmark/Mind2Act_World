from importlib import import_module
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
def board(monkeypatch):
    try:
        from pxr import PhysxSchema
    except ImportError:
        api = SimpleNamespace(Apply=PhysxMetadata)
        monkeypatch.setattr(pxr, "PhysxSchema", SimpleNamespace(
            PhysxRigidBodyAPI=api, PhysxContactReportAPI=api, PhysxCollisionAPI=api,
        ), raising=False)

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
