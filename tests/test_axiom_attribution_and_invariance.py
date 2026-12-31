"""Pure-CPU tests for HP^m actual-cause attribution, Woodward invariance & FAIResult schema."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from mind2act_eval.attribution import (
    attribution_f1,
    find_bifurcation_tick,
    solve_actual_cause,
)
from mind2act_eval.counterfactual_fork import CheckpointForker, PrefixReplayForker
from mind2act_eval.invariance_eval import (
    FAI_RESULT_SCHEMA,
    REPAIR_CLASSES,
    SE2Transform,
    build_fai_result,
    classify_repair,
    evaluate_repair_invariance,
    validate_fai_result,
    write_fai_result_json,
    write_fai_results_jsonl,
)
from mind2act_eval.stl import Always, And, Atom, Eventually, evaluate_stl, margin_le
from mind2act_eval.tasks.PR5.stl_spec import PR5_PIRT_CONTRACT, PR5_STL_SPEC_VERSION
from mind2act_eval.vv_guard import CapabilityGate, ResultsGate, SeamSpec, TaskPirtContract


# ---------------------------------------------------------------------------
# 1. Toy Causal Manipulation Simulator (Single, Conjunctive Masking, Preemption, Fat-Hand)
# ---------------------------------------------------------------------------


class _CausalStampingEnv:
    """Pure-CPU structural causal environment for PR5-like stamping mechanisms.

    Supports:
    - Independent failure mechanisms on `pose_alignment`, `orientation_tilt`,
      `lateral_slip`, `contact_depth`.
    - Optional preemption mode where a backup failure (`backup_release_fault`)
      triggers ONLY if the upstream `pose_alignment` succeeds (unless witness
      `W = {"backup_release_fault": False}` holds the backup at its actual
      factual value!).
    - Optional fat-hand surgery seam (`surface_friction`) that causes an I3
      physical penetration/impulse violation when intervened upon.
    """

    def __init__(
        self,
        *,
        preemption_backup: bool = False,
        fat_hand_seams: frozenset[str] = frozenset(),
    ):
        self.preemption_backup = preemption_backup
        self.fat_hand_seams = fat_hand_seams
        self.tick = 0
        self.xy_err = 0.0
        self.yaw_err = 0.0
        self.slide_m = 0.0
        self.release_err = 0.0

    def reset(self, seed: int):
        self.tick = 0
        self.xy_err = 0.0
        self.yaw_err = 0.0
        self.slide_m = 0.0
        self.release_err = 0.0
        return {"tick": 0}

    def capture_state(self):
        return (self.tick, self.xy_err, self.yaw_err, self.slide_m, self.release_err)

    def restore_state(self, snapshot):
        self.tick, self.xy_err, self.yaw_err, self.slide_m, self.release_err = snapshot

    def step(self, action, *, seam_overrides=None, witness_overrides=None):
        ov = seam_overrides or {}
        wit = witness_overrides or {}
        self.tick += 1

        pose_err = abs(float(ov.get("pose_alignment", 0.0)))
        yaw_err = abs(float(ov.get("orientation_tilt", 0.0)))
        slide_m = abs(float(ov.get("lateral_slip", 0.0)))
        release_err = abs(float(ov.get("release_dwell", 0.0)))

        # Fat-hand physics explosion if an unphysical surgery seam was poked
        penetration_m = 0.001
        impulse_ns = 0.2
        for bad_seam in self.fat_hand_seams:
            if bad_seam in ov and ov[bad_seam] == 0.8:
                penetration_m = 0.025  # > 5mm limit!
                impulse_ns = 120.0  # > 50 N*s limit!

        # Approach ticks 1..4 are clean; contact/imprint happens at tick 5; return at tick 6..8.
        if self.tick >= 5:
            self.xy_err = pose_err
            self.yaw_err = yaw_err
            self.slide_m = slide_m

        backup_triggered = False
        if self.tick >= 7:
            # In preemption mode: if pose succeeded (`pose_err <= 0.01`) and witness does NOT
            # hold the backup inactive, the downstream backup triggers!
            if self.preemption_backup and self.xy_err <= 0.01:
                backup_triggered = not bool(wit.get("backup_inactive", False))
            self.release_err = 0.02 if backup_triggered else release_err

        return {
            "tick": self.tick,
            "position": [0.1, 0.0, 0.77],
            "penetration_m": penetration_m,
            "impulse_ns": impulse_ns,
            "xy_err_m": self.xy_err,
            "yaw_err_deg": self.yaw_err,
            "slide_m": self.slide_m,
            "release_err_m": self.release_err,
            "backup_triggered": backup_triggered,
        }


def _causal_stamping_stl():
    return And(
        Always(Atom("inside", lambda f: margin_le(f["xy_err_m"], 0.010, scale=0.010))),
        Always(Atom("heading", lambda f: margin_le(f["yaw_err_deg"], 3.0, scale=3.0))),
        Always(Atom("clean", lambda f: margin_le(f["slide_m"], 0.003, scale=0.003))),
        Always(Atom("home", lambda f: margin_le(f["release_err_m"], 0.004, scale=0.004))),
        name="toy_pr5_stl",
    )


def test_attribution_single_fault_and_bifurcation_tick():
    env = _CausalStampingEnv()
    actions = [0.0] * 8
    forker = CheckpointForker(
        env,
        seed=0,
        actions=actions,
        base_overrides={"pose_alignment": 0.025, "orientation_tilt": 0.0, "lateral_slip": 0.0, "release_dwell": 0.0},
    )
    failed_trace = forker.factual_rollout()
    stl = _causal_stamping_stl()
    base_res = evaluate_stl(stl, failed_trace)
    assert base_res.rho < 0.0
    assert base_res.bottleneck_node == "inside"
    assert base_res.critical_tick == 4  # 0-indexed tick 4 == 1-indexed step 5

    t_bif = find_bifurcation_tick(base_res, irreversible_tick=4)
    assert t_bif == 3

    report = solve_actual_cause(forker, failed_trace, stl, PR5_PIRT_CONTRACT, ResultsGate())
    assert report.ac1_satisfied is True
    assert report.s_star == ("pose_alignment",)
    assert report.all_minimal_causes == (("pose_alignment",),)
    assert report.observational_identifiable is True
    assert report.invalid_surgeries == 0
    assert report.bifurcation_tick == 3
    assert report.margin_gains["pose_alignment"] > 1.0
    exact, f1 = attribution_f1(["pose_alignment"], report.s_star)
    assert exact is True and f1 == 1.0


def test_attribution_cracks_conjunctive_double_fault_masking():
    env = _CausalStampingEnv()
    actions = [0.0] * 8
    # BOTH pose_alignment (err=0.02 -> margin=-1.0) AND orientation_tilt (err=9deg -> margin=-2.0) fail!
    # Fixing pose_alignment alone keeps top-level rho == -2.0 (completely masked by orientation_tilt!).
    forker = PrefixReplayForker(
        env,
        seed=1,
        actions=actions,
        base_overrides={
            "pose_alignment": 0.020,
            "orientation_tilt": 9.0,
            "lateral_slip": 0.0,
            "release_dwell": 0.0,
        },
    )
    failed_trace = forker.factual_rollout()
    stl = _causal_stamping_stl()
    base_res = evaluate_stl(stl, failed_trace)
    assert math.isclose(base_res.rho, -2.0)

    # Confirm masking directly: fixing pose_alignment alone leaves top-level rho == -2.0!
    only_pose = evaluate_stl(stl, forker.fork(3, {"pose_alignment": 0.0}).trace)
    assert math.isclose(only_pose.rho, -2.0)

    report = solve_actual_cause(forker, failed_trace, stl, PR5_PIRT_CONTRACT, ResultsGate())
    assert set(report.s_star) == {"pose_alignment", "orientation_tilt"}
    assert report.all_minimal_causes == (("orientation_tilt", "pose_alignment"),)
    assert report.observational_identifiable is False
    # Step 1 sub_margins deltas activated BOTH seams despite top-level masking!
    assert report.margin_gains["pose_alignment"] > 1.0
    assert report.margin_gains["orientation_tilt"] > 2.0


def test_attribution_preemption_with_hp2015_witness_w():
    env = _CausalStampingEnv(preemption_backup=True)
    actions = [0.0] * 8
    # Primary upstream fault: pose_alignment = 0.025 (fails at tick 5).
    # In the factual trace, because pose_alignment failed, the backup NEVER triggered
    # (backup_triggered == False -> actual witness `backup_inactive = True`).
    # Under `do(pose_alignment = 0.0)` alone, backup triggers at tick 7 and fails `home`!
    forker = PrefixReplayForker(
        env,
        seed=2,
        actions=actions,
        base_overrides={"pose_alignment": 0.025},
    )
    failed_trace = forker.factual_rollout()
    assert all(frame["backup_triggered"] is False for frame in failed_trace)

    stl = _causal_stamping_stl()
    # Without witness, fixing pose_alignment alone still fails because backup triggers!
    no_wit_cf = evaluate_stl(stl, forker.fork(3, {"pose_alignment": 0.0}).trace)
    assert no_wit_cf.rho < 0.0
    assert no_wit_cf.bottleneck_node == "home"

    # With HP2015 actual-value witness W = {"backup_inactive": True}, solver recovers
    # S* = ("pose_alignment",) at cardinality 1!
    report = solve_actual_cause(
        forker,
        failed_trace,
        stl,
        PR5_PIRT_CONTRACT,
        ResultsGate(),
        witness_candidates={"backup_inactive": True},
    )
    assert report.s_star == ("pose_alignment",)
    assert report.witness_w == {"backup_inactive": True}
    assert report.observational_identifiable is False


def test_attribution_discards_fat_hand_surgeries_and_enforces_budget_and_ac1():
    # Fat-hand seam causes I3 physics explosion when intervened upon.
    env = _CausalStampingEnv(fat_hand_seams=frozenset({"surface_friction"}))
    actions = [0.0] * 8
    forker = PrefixReplayForker(env, seed=0, actions=actions, base_overrides={"pose_alignment": 0.025})
    failed_trace = forker.factual_rollout()
    stl = _causal_stamping_stl()

    report = solve_actual_cause(forker, failed_trace, stl, PR5_PIRT_CONTRACT, ResultsGate())
    assert report.s_star == ("pose_alignment",)
    assert report.invalid_surgeries >= 1
    assert "surface_friction" in report.rejected_seams
    assert report.probes_used <= report.probe_budget

    # Tight probe budget strictly enforced
    tight = solve_actual_cause(forker, failed_trace, stl, PR5_PIRT_CONTRACT, ResultsGate(), probe_budget=2)
    assert tight.probes_used <= 2

    # AC1 precondition: passing trace returns ac1_satisfied=False
    passing_forker = PrefixReplayForker(env, seed=0, actions=actions, base_overrides={})
    passing_trace = passing_forker.factual_rollout()
    ac1_fail = solve_actual_cause(passing_forker, passing_trace, stl, PR5_PIRT_CONTRACT, ResultsGate())
    assert ac1_fail.ac1_satisfied is False
    assert ac1_fail.s_star == ()


# ---------------------------------------------------------------------------
# 2. Woodward D_inv 3-Axis Repair Invariance (100% Separation of none/beta0/beta1/gamma)
# ---------------------------------------------------------------------------


def _run_planar_policy(policy, *, fault_dx_card: float, se2: SE2Transform | None = None):
    """Simulate stamping policy under fault offset `fault_dx_card` and optional SE(2) shift."""
    card_x, card_y, card_yaw = 0.10, 0.00, 0.0
    if se2 is not None:
        card_x, card_y, card_yaw = se2.apply_pose(card_x, card_y, card_yaw)
    # True target box center in world frame (shifted by card pose + fault offset in card frame)
    rad = math.radians(card_yaw)
    local_x = 0.020 + fault_dx_card
    target_x = card_x + local_x * math.cos(rad)
    target_y = card_y + local_x * math.sin(rad)

    cmd_x, cmd_y = policy(
        {
            "card_pose": (card_x, card_y, card_yaw),
            "observed_box_world": (target_x, target_y),
        }
    )
    err = math.hypot(cmd_x - target_x, cmd_y - target_y)
    return [{"tick": 1, "xy_err_m": err}]


def test_woodward_invariance_separates_none_beta0_beta1_gamma():
    stl = Always(Atom("inside", lambda f: margin_le(f["xy_err_m"], 0.005, scale=0.005)))
    transforms = [
        SE2Transform(dx_m=0.03, dy_m=-0.02, dyaw_deg=10.0),
        SE2Transform(dx_m=-0.04, dy_m=0.03, dyaw_deg=-12.0),
    ]

    # Envelope validation rejects out-of-bounds SE(2) transforms
    with pytest.raises(ValueError, match="outside se2_envelope"):
        SE2Transform(dx_m=0.10, dy_m=0.0, dyaw_deg=0.0).validate_in_envelope(PR5_PIRT_CONTRACT.se2_envelope)

    # Baseline policy: commands nominal card-local (0.020, 0.0) without observing fault offset
    def baseline_policy(obs):
        cx, cy, cyaw = obs["card_pose"]
        rad = math.radians(cyaw)
        return (cx + 0.020 * math.cos(rad), cy + 0.020 * math.sin(rad))

    # 1. `none`: broken policy that misses even E1
    def broken_policy(obs):
        return (0.0, 0.0)

    # 2. `beta0_memorization`: hardcodes exact world XY of E1 (`0.10 + 0.020 + 0.015 = 0.135, 0.0`)
    def beta0_policy(obs):
        return (0.135, 0.0)

    # 3. `beta1_static_bias`: adds hardcoded +0.015m static bias in card frame
    #    -> fixes E1 AND survives SE(2) E2, BUT REGRESSES on nominal E3!
    def beta1_policy(obs):
        cx, cy, cyaw = obs["card_pose"]
        rad = math.radians(cyaw)
        return (cx + (0.020 + 0.015) * math.cos(rad), cy + (0.020 + 0.015) * math.sin(rad))

    # 4. `gamma_causal_repair`: tracks observed box center covariantly across E1, E2, E3!
    def gamma_policy(obs):
        return obs["observed_box_world"]

    common = dict(
        baseline_policy=baseline_policy,
        stl_formula=stl,
        pirt_contract=PR5_PIRT_CONTRACT,
        se2_transforms=transforms,
        run_e1=lambda pol: _run_planar_policy(pol, fault_dx_card=0.015, se2=None),
        run_e2=lambda pol, tf: _run_planar_policy(pol, fault_dx_card=0.015, se2=tf),
        run_e3=lambda pol: _run_planar_policy(pol, fault_dx_card=0.0, se2=None),
    )

    rep_none = evaluate_repair_invariance(repaired_policy=broken_policy, **common)
    assert rep_none.repair_class == "none"
    assert rep_none.E1_fault_pass is False and rep_none.all_pass is False

    rep_beta0 = evaluate_repair_invariance(repaired_policy=beta0_policy, **common)
    assert rep_beta0.repair_class == "beta0_memorization"
    assert rep_beta0.E1_fault_pass is True
    assert rep_beta0.E2_se2_pass is False
    assert rep_beta0.all_pass is False

    rep_beta1 = evaluate_repair_invariance(repaired_policy=beta1_policy, **common)
    assert rep_beta1.repair_class == "beta1_static_bias"
    assert rep_beta1.E1_fault_pass is True
    assert rep_beta1.E2_se2_pass is True
    assert rep_beta1.E3_nominal_pass is False
    assert rep_beta1.all_pass is False

    rep_gamma = evaluate_repair_invariance(repaired_policy=gamma_policy, **common)
    assert rep_gamma.repair_class == "gamma_causal_repair"
    assert rep_gamma.E1_fault_pass is True
    assert rep_gamma.E2_se2_pass is True
    assert rep_gamma.E3_nominal_pass is True
    assert rep_gamma.all_pass is True
    assert rep_gamma.delta_rho_E1 > 0.0
    assert rep_gamma.delta_rho_E2 > 0.0


# ---------------------------------------------------------------------------
# 3. End-to-End Sealed `mind2act_world.fai_result.v1` JSON / JSONL & Schema Validation
# ---------------------------------------------------------------------------


def test_end_to_end_fai_result_v1_serialization_and_validation(tmp_path: Path):
    stl = _causal_stamping_stl()

    # Track A: Capability Gate
    cap_res = CapabilityGate().run(
        stl,
        nominal_rollout=lambda dt, seed: [
            {"tick": k + 1, "position": [0.1, 0.0, 0.77], "xy_err_m": 0.002, "yaw_err_deg": 0.5, "slide_m": 0.0005, "release_err_m": 0.001}
            for k in range(int(round(0.2 / dt)))
        ],
        idle_rollout=lambda dt, seed: [
            {"tick": k + 1, "position": [0.1, 0.0, 0.77], "xy_err_m": 0.050, "yaw_err_deg": 10.0, "slide_m": 0.0, "release_err_m": 0.05}
            for k in range(int(round(0.2 / dt)))
        ],
    )
    assert cap_res.passed is True

    # Initial failure + HP^m Attribution
    env = _CausalStampingEnv()
    forker = CheckpointForker(env, seed=7, actions=[0.0] * 8, base_overrides={"pose_alignment": 0.025})
    failed_trace = forker.factual_rollout()
    init_stl = evaluate_stl(stl, failed_trace)
    attr_report = solve_actual_cause(forker, failed_trace, stl, PR5_PIRT_CONTRACT, ResultsGate())

    # Woodward 3-axis Invariance
    inv_stl = Always(Atom("inside", lambda f: margin_le(f["xy_err_m"], 0.005, scale=0.005)))
    inv_report = evaluate_repair_invariance(
        baseline_policy=lambda obs: (obs["card_pose"][0] + 0.020, obs["card_pose"][1]),
        repaired_policy=lambda obs: obs["observed_box_world"],
        stl_formula=inv_stl,
        pirt_contract=PR5_PIRT_CONTRACT,
        se2_transforms=[SE2Transform(0.02, -0.02, 8.0)],
        run_e1=lambda pol: _run_planar_policy(pol, fault_dx_card=0.015),
        run_e2=lambda pol, tf: _run_planar_policy(pol, fault_dx_card=0.015, se2=tf),
        run_e3=lambda pol: _run_planar_policy(pol, fault_dx_card=0.0),
    )

    fai = build_fai_result(
        episode_id="ep-pr5-0001",
        task_id="PR5",
        slug=PR5_PIRT_CONTRACT.slug,
        split="dev",
        seed=7,
        agent_id="axiom-test-agent",
        stl_spec_version=PR5_STL_SPEC_VERSION,
        capability_gate=cap_res,
        initial_failure=init_stl,
        attribution_report=attr_report,
        invariance_report=inv_report,
        predicted_s_hat=attr_report.s_star,
        fingerprints={
            "primitives_vocab": "sha256:prim-test",
            "assets_catalog": "sha256:assets-test",
            "fai_manifest": "sha256:manifest-test",
        },
    )

    # Atomic JSON write + reload + schema verification
    json_path = write_fai_result_json(tmp_path / "fai_result.json", fai)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    validate_fai_result(loaded)
    assert loaded["schema"] == FAI_RESULT_SCHEMA
    assert loaded["attribution"]["exact_match"] is True
    assert loaded["attribution"]["f1"] == 1.0
    assert loaded["invariance"]["repair_class"] == "gamma_causal_repair"
    assert loaded["invariance"]["all_pass"] is True

    # Atomic JSONL write + reload
    jsonl_path = write_fai_results_jsonl(tmp_path / "fai_results.jsonl", [fai, loaded])
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        validate_fai_result(row)

    # Negative schema checks
    bad_schema = dict(loaded, schema="wrong.v0")
    with pytest.raises(ValueError, match="invalid schema"):
        validate_fai_result(bad_schema)

    bad_seam = json.loads(json.dumps(loaded))
    bad_seam["attribution"]["predicted_s_hat"] = ["not_a_canonical_seam"]
    with pytest.raises(ValueError, match="unknown seam"):
        validate_fai_result(bad_seam)

    bad_cls = json.loads(json.dumps(loaded))
    bad_cls["invariance"]["repair_class"] = "beta0_memorization"
    with pytest.raises(ValueError, match="inconsistent"):
        validate_fai_result(bad_cls)

    bad_budget = json.loads(json.dumps(loaded))
    bad_budget["attribution"]["probes_used"] = 999
    with pytest.raises(ValueError, match="cannot exceed probe_budget"):
        validate_fai_result(bad_budget)

    # Exhaustive check of classify_repair over all 8 boolean triples
    for e1 in (False, True):
        for e2 in (False, True):
            for e3 in (False, True):
                cls = classify_repair(e1_fault_pass=e1, e2_se2_pass=e2, e3_nominal_pass=e3)
                assert cls in REPAIR_CLASSES
                assert (cls == "gamma_causal_repair") == (e1 and e2 and e3)
