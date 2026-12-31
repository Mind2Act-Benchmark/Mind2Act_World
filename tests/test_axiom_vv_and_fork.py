"""Pure-CPU tests for PIRT/COU V&V dual-track gates and L1/L2 counterfactual forking."""
from __future__ import annotations

import math

import pytest

from mind2act_eval.contracts import SnapshotableSimulator
from mind2act_eval.counterfactual_fork import (
    CheckpointForker,
    PrefixReplayForker,
    verify_composition_axiom,
)
from mind2act_eval.stl import Always, Atom, Eventually, evaluate_stl
from mind2act_eval.vv_guard import (
    COU_PROFILES,
    SEAM_VOCAB,
    CapabilityGate,
    ResultsGate,
    SeamSpec,
    TaskPirtContract,
    check_surgery_results,
    run_capability_gate,
)


# ---------------------------------------------------------------------------
# 1. Canonical SEAM_VOCAB, COU_PROFILES, TaskPirtContract
# ---------------------------------------------------------------------------


def test_canonical_vocab_and_cou_profiles_exact_spellings():
    assert SEAM_VOCAB == (
        "pose_alignment",
        "orientation_tilt",
        "approach_velocity",
        "contact_depth",
        "grasp_closure",
        "release_dwell",
        "lateral_slip",
        "surface_friction",
        "object_mass",
        "contact_stiffness",
        "visual_extrinsic",
        "articulation_joint",
    )
    assert COU_PROFILES["rigid_quasistatic_v1"].allowed == (
        "pose_error",
        "orientation_error",
        "displacement",
        "joint_angle",
        "quasistatic_contact",
        "support_normal",
        "cumulative_impulse",
        "gripper_width",
    )
    assert COU_PROFILES["rigid_quasistatic_v1"].forbidden == (
        "peak_1ms_contact_force",
        "deformable_tearing",
        "fluid_splash",
    )
    assert COU_PROFILES["precision_instrument_v1"].allowed == (
        "measured_reading",
        "slider_position",
        "touch_boolean",
        "dwell_duration",
        "pose_error",
        "gripper_width",
    )
    assert COU_PROFILES["precision_instrument_v1"].forbidden == ("peak_1ms_contact_force",)


def test_pirt_contract_rejects_invalid_seams_and_forbidden_observables():
    good_seam = SeamSpec("pose_alignment", phase="imprint", kind="control")

    with pytest.raises(ValueError, match="unknown PIRT seam"):
        SeamSpec("magic_teleport", phase="imprint", kind="control")

    with pytest.raises(ValueError, match="FORBIDDEN"):
        TaskPirtContract(
            task_id="T1",
            slug="t1",
            cou_profile="rigid_quasistatic_v1",
            seams=(good_seam,),
            observables=("pose_error", "peak_1ms_contact_force"),
        )

    with pytest.raises(ValueError, match="FORBIDDEN"):
        TaskPirtContract(
            task_id="T1",
            slug="t1",
            cou_profile="rigid_quasistatic_v1",
            seams=(good_seam,),
            observables=("deformable_tearing",),
        )

    with pytest.raises(ValueError, match="FORBIDDEN"):
        TaskPirtContract(
            task_id="T2",
            slug="t2",
            cou_profile="precision_instrument_v1",
            seams=(good_seam,),
            observables=("measured_reading", "peak_1ms_contact_force"),
        )

    with pytest.raises(ValueError, match="unknown COU profile"):
        TaskPirtContract(
            task_id="T1",
            slug="t1",
            cou_profile="fluid_v99",
            seams=(good_seam,),
            observables=("pose_error",),
        )


# ---------------------------------------------------------------------------
# 2. NASA-STD-7009B Track A: CapabilityGate (dt vs dt/2)
# ---------------------------------------------------------------------------


def _continuous_approach_rollout(dt: float, seed: int, *, idle: bool = False, dt_bias: float = 0.0):
    """Pure-CPU ODE rollout over T = 1.0s at step size `dt`."""
    n = int(round(1.0 / dt))
    x = 0.0
    target = 0.50
    frames = []
    for k in range(1, n + 1):
        t = k * dt
        if not idle:
            # Closed-form smooth trajectory approaching target=0.50m (plus optional dt-dependent error)
            x = target * (1.0 - math.exp(-5.0 * t)) + dt_bias * (dt / (1.0 / 120.0))
        frames.append(
            {
                "tick": k,
                "t_s": t,
                "position": [x, 0.0, 0.77],
                "error_m": abs(target - x),
            }
        )
    return frames


def test_capability_gate_pass_and_failure_modes():
    formula = Eventually(Atom("reached", lambda f: 0.02 - f["error_m"], scale=0.02))

    # 1. Convergent 120Hz vs 240Hz, idle fails, deterministic -> PASS
    gate = CapabilityGate(rho_drift_tol=0.05)
    res_ok = gate.run(
        formula,
        nominal_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=False),
        idle_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=True),
        seed=42,
    )
    assert res_ok.passed is True
    assert res_ok.units_ok is True
    assert res_ok.idle_failed is True
    assert res_ok.deterministic_ok is True
    assert res_ok.max_rho_drift <= 0.05
    assert set(res_ok.to_fai_dict()) == {
        "passed",
        "dt_120_rho",
        "dt_240_rho",
        "max_rho_drift",
        "units_ok",
        "idle_failed",
    }

    # 2. Large timestep drift between 120Hz and 240Hz -> FAIL
    res_drift = run_capability_gate(
        formula,
        nominal_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, dt_bias=-0.03),
        idle_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=True),
        rho_drift_tol=0.05,
    )
    assert res_drift.passed is False
    assert any("dt_convergence" in r for r in res_drift.reasons)

    # 3. Sign flip between 120Hz (passes) and 240Hz (fails) -> FAIL
    def sign_flip_rollout(dt, seed):
        err = 0.015 if dt > 0.006 else 0.025
        return [{"tick": 1, "position": [0.5, 0.0, 0.77], "error_m": err}]

    res_flip = run_capability_gate(
        formula,
        nominal_rollout=sign_flip_rollout,
        idle_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=True),
        rho_drift_tol=2.0,  # even with huge drift tol, sign flip must fail!
    )
    assert res_flip.passed is False
    assert any("dt_convergence_sign_flip" in r for r in res_flip.reasons)

    # 4. Idle policy passes -> FAIL
    res_idle = run_capability_gate(
        formula,
        nominal_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=False),
        idle_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=False),
    )
    assert res_idle.passed is False
    assert res_idle.idle_failed is False

    # 5. Non-finite / non-SI unit violation (e.g. mm instead of m: position=500) -> FAIL
    res_units = run_capability_gate(
        formula,
        nominal_rollout=lambda dt, seed: [{"tick": 1, "position": [500.0, 0.0, 770.0], "error_m": 0.0}],
        idle_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=True),
    )
    assert res_units.passed is False
    assert res_units.units_ok is False

    # 6. Non-deterministic replay -> FAIL
    calls = [0]

    def nondet_rollout(dt, seed):
        calls[0] += 1
        err = 0.005 if calls[0] != 3 else 0.012
        return [{"tick": 1, "position": [0.5, 0.0, 0.77], "error_m": err}]

    res_nondet = run_capability_gate(
        formula,
        nominal_rollout=nondet_rollout,
        idle_rollout=lambda dt, seed: _continuous_approach_rollout(dt, seed, idle=True),
    )
    assert res_nondet.passed is False
    assert res_nondet.deterministic_ok is False


# ---------------------------------------------------------------------------
# 3. NASA-STD-7009B Track B: ResultsGate (Woodward I3 Fat-Hand Rejection)
# ---------------------------------------------------------------------------


def test_results_gate_rejects_fat_hand_violations():
    gate = ResultsGate(
        max_penetration_m=0.005,
        max_linear_vel_mps=5.0,
        max_angular_vel_radps=25.0,
        max_impulse_ns=50.0,
        cou_profile="rigid_quasistatic_v1",
    )

    clean_trace = [
        {
            "tick": 1,
            "position": [0.1, 0.0, 0.77],
            "penetration_m": 0.001,
            "linear_velocity": [0.2, 0.0, -0.1],
            "angular_velocity": [0.0, 0.0, 0.5],
            "contacts": [{"impulse_ns": [0.0, 0.0, 0.2]}],
        }
    ]
    verdict_ok = gate.check(clean_trace)
    assert verdict_ok.surgery_valid is True
    assert verdict_ok.reasons == ()

    # Deep penetration
    v_pen = gate.check([{"tick": 1, "penetration_m": 0.020}])
    assert v_pen.surgery_valid is False
    assert any("penetration_exceeded" in r for r in v_pen.reasons)

    # Linear & angular velocity spikes
    v_vel = gate.check([{"tick": 1, "linear_velocity": [6.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 30.0]}])
    assert v_vel.surgery_valid is False
    assert any("linear_velocity_spike" in r for r in v_vel.reasons)
    assert any("angular_velocity_spike" in r for r in v_vel.reasons)

    # Impulse spike inside contacts
    v_imp = gate.check([{"tick": 1, "contacts": [{"impulse_ns": [0.0, 0.0, 120.0]}]}])
    assert v_imp.surgery_valid is False
    assert any("impulse_spike" in r for r in v_imp.reasons)

    # NaN / Inf
    v_nan = check_surgery_results([{"tick": 1, "position": [float("nan"), 0.0, 0.77]}])
    assert v_nan.surgery_valid is False
    assert any("nonfinite_value" in r for r in v_nan.reasons)

    # Forbidden COU observable
    v_cou = gate.check([{"tick": 1, "peak_1ms_contact_force": 12.0}])
    assert v_cou.surgery_valid is False
    assert any("forbidden_cou_observable" in r for r in v_cou.reasons)


# ---------------------------------------------------------------------------
# 4. L1 Prefix-Action & L2 Checkpoint Forker + Pearl Composition Axiom
# ---------------------------------------------------------------------------


class _ToySnapshotEnv:
    """Pure-CPU deterministic stateful dynamics with optional leaky warm-start bug."""

    def __init__(self, *, leaky_checkpoint: bool = False):
        self.leaky_checkpoint = leaky_checkpoint
        self.x = 0.0
        self.v = 0.0
        self.hidden_warmstart = 0.0
        self.tick = 0

    def reset(self, seed: int):
        self.x = 0.01 * (seed % 5)
        self.v = 0.0
        self.hidden_warmstart = 0.0
        self.tick = 0
        return {"tick": 0, "x": self.x, "v": self.v}

    def step(self, action, *, seam_overrides=None, witness_overrides=None):
        overrides = seam_overrides or {}
        bias = float(overrides.get("pose_alignment", 0.0))
        self.tick += 1
        self.hidden_warmstart += 0.005 * float(action)
        self.v = 0.9 * self.v + 0.1 * (float(action) + bias) + self.hidden_warmstart
        self.x += self.v * 0.05
        return {"tick": self.tick, "x": self.x, "v": self.v}

    def capture_state(self):
        if self.leaky_checkpoint:
            # Deliberately omit `hidden_warmstart` to simulate a dirty PhysX cache!
            return (self.x, self.v, self.tick)
        return (self.x, self.v, self.hidden_warmstart, self.tick)

    def restore_state(self, snapshot):
        if self.leaky_checkpoint:
            self.x, self.v, self.tick = snapshot
            self.hidden_warmstart = 0.0  # lost solver cache -> Composition violation!
        else:
            self.x, self.v, self.hidden_warmstart, self.tick = snapshot


def test_snapshotable_simulator_protocol():
    class _Sim:
        @property
        def stage(self):
            return None

        def open_stage(self, path):
            pass

        @property
        def world(self):
            return None

        def step(self, *, render: bool):
            pass

        def close(self):
            pass

        def capture_state(self):
            return {"ok": True}

        def restore_state(self, snapshot):
            pass

    assert isinstance(_Sim(), SnapshotableSimulator)


def test_l1_l2_composition_axiom_zero_error_and_auto_fallback():
    actions = [1.0] * 12

    # Clean L2 checkpoint: exact zero composition error!
    clean_env = _ToySnapshotEnv(leaky_checkpoint=False)
    l1 = PrefixReplayForker(clean_env, seed=3, actions=actions, base_overrides={"pose_alignment": -0.4})
    l2 = CheckpointForker(clean_env, seed=3, actions=actions, base_overrides={"pose_alignment": -0.4})

    comp = verify_composition_axiom(l2, fork_tick=5, eps=1e-12)
    assert comp.passed is True
    assert comp.max_drift == 0.0
    assert comp.fallback_used is False

    res_l1 = l1.fork(5, {"pose_alignment": 0.0})
    res_l2 = l2.fork(5, {"pose_alignment": 0.0})
    assert res_l2.backend_mode == "l2_checkpoint"
    assert res_l1.trace == res_l2.trace
    assert res_l2.trace[4] == l1.factual_rollout()[4]  # prefix identical
    assert res_l2.trace[-1]["x"] > l1.factual_rollout()[-1]["x"]  # post-fork intervention took effect

    # Leaky L2 checkpoint: Composition check detects drift and auto-falls back to L1!
    dirty_env = _ToySnapshotEnv(leaky_checkpoint=True)
    dirty_l2 = CheckpointForker(
        dirty_env,
        seed=3,
        actions=actions,
        base_overrides={"pose_alignment": -0.4},
        composition_eps=1e-9,
        auto_verify_composition=True,
    )
    dirty_comp = verify_composition_axiom(dirty_l2, fork_tick=5)
    assert dirty_comp.passed is False
    assert dirty_comp.max_drift > 1e-6
    assert dirty_comp.divergent_tick == 5
    assert dirty_comp.fallback_used is True

    fallback_res = dirty_l2.fork(5, {"pose_alignment": 0.0})
    assert fallback_res.backend_mode == "l1_fallback"
    assert fallback_res.trace == res_l1.trace  # exact L1 counterfactual preserved!
