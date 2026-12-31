"""Pure-CPU tests for Donze & Maler STL semantics and PR5/PR1 Soundness parity."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from mind2act_eval.contracts import NativeEvidence
from mind2act_eval.stl import (
    Always,
    And,
    Atom,
    Eventually,
    Not,
    Or,
    Until,
    evaluate_stl,
    margin_band,
    margin_bool,
    margin_ge,
    margin_le,
    margin_lt,
    verify_stl_soundness,
)
from mind2act_eval.tasks.PR1.evidence import Recorder as PR1Recorder
from mind2act_eval.tasks.PR1.scorer import HOLD_SECONDS, TOLERANCES, score as score_pr1
from mind2act_eval.tasks.PR1.stl_spec import (
    PR1_PIRT_CONTRACT,
    build_pr1_stl,
    evaluate_pr1_stl,
    pr1_trace_from_evidence,
    pr1_trace_from_series,
)
from mind2act_eval.tasks.PR5.evidence import Recorder as PR5Recorder, STAMP
from mind2act_eval.tasks.PR5.instances import CONFIG_VERSION as PR5_CONFIG_VERSION
from mind2act_eval.tasks.PR5.scorer import score as score_pr5
from mind2act_eval.tasks.PR5.stl_spec import (
    PR5_PIRT_CONTRACT,
    build_pr5_stl,
    evaluate_pr5_stl,
    pr5_trace_from_evidence,
)
from mind2act_eval.tasks._precision.stability import released_hold, window_ticks
from mind2act_eval.vv_guard import COU_PROFILES, SEAM_VOCAB_SET


# ---------------------------------------------------------------------------
# 1. Core STL AST & Donze & Maler (2010) Quantitative Semantics
# ---------------------------------------------------------------------------


def test_stl_boolean_and_temporal_semantics_and_demorgan():
    trace = [
        {"x": 0.4, "safe": 1.0, "stage": 0},
        {"x": 0.2, "safe": 0.8, "stage": 0},
        {"x": -0.3, "safe": 0.5, "stage": 1},
        {"x": 0.6, "safe": 0.9, "stage": 1},
    ]
    a_x = Atom("x_pos", lambda f: f["x"], scale=2.0)
    a_safe = Atom("safe", lambda f: f["safe"])

    res_and = evaluate_stl(And(a_x, a_safe), trace, t=0)
    assert math.isclose(res_and.rho, 0.2)  # min(0.4/2.0, 1.0)
    assert res_and.bottleneck_node == "x_pos"
    assert res_and.critical_tick == 0
    assert res_and.satisfied is True
    assert math.isclose(res_and.sub_margins["x_pos"], 0.2)
    assert math.isclose(res_and.sub_margins["safe"], 1.0)

    res_or = evaluate_stl(Or(a_x, a_safe), trace, t=2)
    assert math.isclose(res_or.rho, 0.5)
    assert res_or.bottleneck_node == "safe"
    assert res_or.critical_tick == 2

    # De Morgan duality: Not(Always(p)) == Eventually(Not(p))
    lhs = evaluate_stl(Not(Always(a_x)), trace)
    rhs = evaluate_stl(Eventually(Not(a_x)), trace)
    assert math.isclose(lhs.rho, rhs.rho, abs_tol=1e-12)
    assert lhs.critical_tick == rhs.critical_tick == 2
    assert len(lhs.per_tick_rho) == len(trace)

    # Bounded Always vs Eventually dwell hold: must reject 1-tick trailing blip.
    blip_trace = [{"v": -0.5}] * 9 + [{"v": 2.0}]
    dwell = Eventually(Always(Atom("in_tol", lambda f: f["v"]), start=0, end=3))
    res_blip = evaluate_stl(dwell, blip_trace)
    assert res_blip.rho < 0.0
    assert res_blip.satisfied is False

    good_dwell_trace = [{"v": -0.5}, {"v": 0.4}, {"v": 0.3}, {"v": 0.5}, {"v": 0.2}, {"v": -0.1}]
    res_good = evaluate_stl(dwell, good_dwell_trace)
    assert math.isclose(res_good.rho, 0.2)
    assert res_good.satisfied is True
    assert res_good.critical_tick == 4

    # Until: stage 0 holds until stage 1 becomes true.
    stage0 = Atom("s0", lambda f: 1.0 if f["stage"] == 0 else -1.0)
    stage1 = Atom("s1", lambda f: 1.0 if f["stage"] == 1 else -1.0)
    res_until = evaluate_stl(Until(stage0, stage1, start=0, end=3), trace)
    assert res_until.rho > 0.0
    assert res_until.satisfied is True

    # Until fails if stage 0 breaks before stage 1 holds.
    broken = [{"stage": 0}, {"stage": -1}, {"stage": 1}]
    res_until_fail = evaluate_stl(Until(stage0, stage1), broken)
    assert res_until_fail.rho < 0.0
    assert res_until_fail.bottleneck_node == "s0"
    assert res_until_fail.critical_tick == 1


def test_stl_margin_helpers_and_soundness_checker():
    assert margin_le(5.0, 5.0, scale=5.0, inclusive=True) > 0.0
    assert margin_lt(5.0, 5.0, scale=5.0) < 0.0
    assert margin_ge(0.0, 0.0, inclusive=True) > 0.0
    assert margin_band(1.0, 0.0, 2.0) > 0.0
    assert margin_band(2.01, 0.0, 2.0) < 0.0
    assert margin_bool(True) > 0.0 and margin_bool(False) < 0.0

    formula = Always(Atom("ok", lambda f: f["m"]))
    traces = [[{"m": 0.5}, {"m": 0.2}], [{"m": 0.5}, {"m": -0.1}]]
    good_report = verify_stl_soundness(formula, traces, [True, False])
    assert good_report.sound is True
    assert good_report.matches == 2
    assert good_report.false_positives == 0
    assert good_report.false_negatives == 0

    bad_report = verify_stl_soundness(formula, traces, [False, True])
    assert bad_report.sound is False
    assert bad_report.false_positives == 1
    assert bad_report.false_negatives == 1


# ---------------------------------------------------------------------------
# 2. PR5 Soundness Parity on Real NativeEvidence / raw-trace.jsonl
# ---------------------------------------------------------------------------


def _quat_from_yaw_tilt(yaw_deg: float, tilt_deg: float = 0.0) -> list[float]:
    """Build unit quaternion [w, x, y, z] = Rz(yaw) * Rx(tilt)."""
    hy = math.radians(yaw_deg) / 2.0
    ht = math.radians(tilt_deg) / 2.0
    cz, sz = math.cos(hy), math.sin(hy)
    cx, sx = math.cos(ht), math.sin(ht)
    # qz * qx
    return [cz * cx, cz * sx, sz * sx, sz * cx]


def _pr5_source_case(difficulty: str = "easy", *, target_yaw: float = 30.0) -> dict:
    box_w, yaw_tol = {"easy": (0.100, 5.0), "medium": (0.080, 2.0), "hard": (0.074, 1.0)}[difficulty]
    return {
        "level": difficulty,
        "design": PR5_CONFIG_VERSION,
        "split": "eval",
        "index": 7,
        "stamps": [
            {
                "id": "A",
                "card_xy": [0.10, 0.00],
                "holder_xy": [-0.12, 0.00],
                "box_wh": [box_w, box_w],
                "target_yaw": target_yaw,
                "yaw_tol": yaw_tol,
            }
        ],
    }


def _record_pr5_episode(
    tmp_path: Path,
    name: str,
    *,
    difficulty: str = "easy",
    target_yaw: float = 30.0,
    imprints: list[dict] | None = None,
    return_home: bool = True,
    home_xy_offset: tuple[float, float] = (0.0, 0.0),
    home_z_offset: float = 0.0,
    home_tilt_deg: float = 0.0,
    home_yaw_deg: float = 0.0,
    supported_by_holder: bool = True,
    fall_off: bool = False,
) -> NativeEvidence:
    case = _pr5_source_case(difficulty, target_yaw=target_yaw)
    stamp = case["stamps"][0]
    card_x, card_y = stamp["card_xy"]
    holder_x, holder_y = stamp["holder_xy"]
    support_z = 0.768
    plate_top = support_z + 0.004
    tcps = {"Left": [0.0, 0.2, 1.0], "Right": [0.0, -0.2, 1.0]}

    rec = PR5Recorder(
        "PR5",
        f"PR5_{difficulty}_{name}",
        case,
        support_z=support_z,
        trace_path=tmp_path / f"{name}.jsonl",
    )
    tick = 0
    try:
        # 5 approach ticks above holder
        for _ in range(5):
            tick += 1
            rec.record(tick, [holder_x, holder_y, plate_top + 0.05], _quat_from_yaw_tilt(0.0), tcps, [])

        # Execute configured imprint segments
        if imprints is None:
            imprints = [{"dx": 0.020, "dy": 0.0, "yaw": target_yaw, "ticks": 15, "force_n": 10.0}]

        for seg in imprints:
            seg_ticks = seg.get("ticks", 15)
            force_n = seg.get("force_n", 10.0)
            tilt_deg = seg.get("tilt_deg", 0.0)
            slide_total = seg.get("slide_m", 0.0)
            twist_total = seg.get("twist_deg", 0.0)
            dx0 = seg.get("dx", 0.020)
            dy0 = seg.get("dy", 0.0)
            yaw0 = seg.get("yaw", target_yaw)
            for j in range(seg_ticks):
                tick += 1
                frac = j / max(1, seg_ticks - 1)
                px = card_x + dx0 + slide_total * frac
                py = card_y + dy0
                yaw = yaw0 + twist_total * frac
                # Make tick 0 the peak force so peak pose stays at (dx0, dy0, yaw0)
                f_this = force_n + (0.5 if j == 0 else 0.0)
                contacts = []
                if f_this > 0.0:
                    contacts.append(
                        {
                            "pair": sorted([STAMP + "/Face", "/World/Task/CardA"]),
                            "impulse_ns": [0.0, 0.0, f_this / 120.0],
                        }
                    )
                rec.record(tick, [px, py, 0.777], _quat_from_yaw_tilt(yaw, tilt_deg), tcps, contacts)
            # Lift off card for 5 ticks to close segment
            for _ in range(5):
                tick += 1
                rec.record(tick, [card_x + dx0, card_y + dy0, 0.85], _quat_from_yaw_tilt(yaw0), tcps, [])

        # Terminal placement / return or fall
        for _ in range(5):
            tick += 1
            if fall_off:
                rec.record(tick, [0.25, 0.25, support_z - 0.50], _quat_from_yaw_tilt(0.0, 45.0), tcps, [])
            elif return_home:
                pos = [holder_x + home_xy_offset[0], holder_y + home_xy_offset[1], plate_top + home_z_offset]
                q = _quat_from_yaw_tilt(home_yaw_deg, home_tilt_deg)
                contacts = []
                if supported_by_holder:
                    contacts.append(
                        {
                            "pair": sorted([STAMP, "/World/Task/HolderA"]),
                            "impulse_ns": [0.0, 0.0, 0.01],
                            "support_normal_z": 1.0,
                        }
                    )
                rec.record(tick, pos, q, tcps, contacts)
            else:
                rec.record(tick, [card_x, card_y, 0.85], _quat_from_yaw_tilt(target_yaw), tcps, [])

        return rec.evidence(tick)
    finally:
        rec.close()


def test_pr5_stl_soundness_100_percent_parity(tmp_path: Path):
    # Contract sanity: canonical seams and COU observables only
    assert set(PR5_PIRT_CONTRACT.seam_names).issubset(SEAM_VOCAB_SET)
    assert set(PR5_PIRT_CONTRACT.observables).issubset(COU_PROFILES["rigid_quasistatic_v1"].allowed)

    cases = [
        ("pass_easy", dict(difficulty="easy")),
        ("pass_medium", dict(difficulty="medium", target_yaw=-45.0)),
        ("pass_hard", dict(difficulty="hard", target_yaw=0.0)),
        ("pass_boundary_yaw", dict(difficulty="easy", target_yaw=30.0, imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 35.0, "ticks": 15}])),
        ("pass_boundary_slide", dict(difficulty="easy", imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15, "slide_m": 0.003}])),
        ("fail_no_imprint", dict(imprints=[])),
        ("fail_light_touch_short", dict(imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 8}])),
        ("fail_high_tilt", dict(imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15, "tilt_deg": 12.0}])),
        ("fail_smeared_slide", dict(imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15, "slide_m": 0.005}])),
        ("fail_smeared_twist", dict(imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15, "twist_deg": 7.0}])),
        ("fail_double_imprint", dict(imprints=[
            {"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15},
            {"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15},
        ])),
        ("fail_out_of_box", dict(imprints=[{"dx": 0.065, "dy": 0.0, "yaw": 30.0, "ticks": 15}])),
        ("fail_bad_heading", dict(difficulty="medium", target_yaw=30.0, imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 34.0, "ticks": 15}])),
        ("fail_not_returned", dict(return_home=False)),
        ("fail_home_xy_off", dict(home_xy_offset=(0.006, 0.0))),
        ("fail_home_z_off", dict(home_z_offset=0.004)),
        ("fail_home_tilt", dict(home_tilt_deg=4.5)),
        ("fail_home_yaw", dict(home_yaw_deg=4.5)),
        ("fail_unsupported_holder", dict(supported_by_holder=False)),
        ("fail_fell_off", dict(fall_off=True)),
    ]

    traces = []
    outcomes = []
    formula = build_pr5_stl()
    for name, kwargs in cases:
        ev = _record_pr5_episode(tmp_path, name, **kwargs)
        sc = score_pr5(ev)
        stl_res = evaluate_pr5_stl(ev, strict=True)
        bool_ok = sc.value == 100.0
        assert (stl_res.rho > 0.0) is bool_ok, f"PR5 parity mismatch on {name}: rho={stl_res.rho}, score={sc.value}"
        traces.append(pr5_trace_from_evidence(ev, strict=True))
        outcomes.append(bool_ok)

    report = verify_stl_soundness(formula, traces, outcomes)
    assert report.sound is True
    assert report.total == len(cases)
    assert report.false_positives == 0
    assert report.false_negatives == 0

    # Verify targeted bottleneck localization on specific failure modes
    ev_smear = _record_pr5_episode(tmp_path, "check_smear", imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15, "slide_m": 0.006}])
    assert evaluate_pr5_stl(ev_smear).bottleneck_node == "clean_slide"
    ev_double = _record_pr5_episode(tmp_path, "check_double", imprints=[
        {"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15},
        {"dx": 0.020, "dy": 0.0, "yaw": 30.0, "ticks": 15},
    ])
    assert evaluate_pr5_stl(ev_double).bottleneck_node == "no_double_imprint"
    ev_heading = _record_pr5_episode(tmp_path, "check_heading", difficulty="hard", target_yaw=0.0, imprints=[{"dx": 0.020, "dy": 0.0, "yaw": 2.5, "ticks": 15}])
    assert evaluate_pr5_stl(ev_heading).bottleneck_node == "heading"
    ev_unsup = _record_pr5_episode(tmp_path, "check_unsup", supported_by_holder=False)
    assert evaluate_pr5_stl(ev_unsup).bottleneck_node == "supported_by_holder"


# ---------------------------------------------------------------------------
# 3. PR1 Soundness Parity on Real NativeEvidence (Scorer & Released-Hold)
# ---------------------------------------------------------------------------


def _record_pr1_evidence(
    values: list[float],
    touching: list[bool],
    *,
    target: float = 20.0,
    difficulty: str = "easy",
    tick_hz: int = 120,
) -> NativeEvidence:
    idx_box = [0]
    rec = PR1Recorder(
        read_value=lambda: values[idx_box[0]],
        read_touch=lambda: touching[idx_box[0]],
        task_id="PR1",
        instance_id=f"PR1_{difficulty}_0001",
        target_value=target,
        tick_hz=tick_hz,
        window=window_ticks(tick_hz, HOLD_SECONDS),
    )
    for k in range(len(values)):
        idx_box[0] = k
        rec.record(k + 1)
    ev = rec.evidence(len(values))
    return NativeEvidence(ev.task_id, ev.instance_id, ev.tick, dict(ev.values, difficulty=difficulty))


def test_pr1_stl_soundness_100_percent_parity():
    assert set(PR1_PIRT_CONTRACT.seam_names).issubset(SEAM_VOCAB_SET)
    assert set(PR1_PIRT_CONTRACT.observables).issubset(COU_PROFILES["precision_instrument_v1"].allowed)

    n = window_ticks(120, HOLD_SECONDS)  # 61 samples
    cases = [
        # Passing clean hold across difficulties
        ("pass_easy", [20.0] * (n + 5), [False] * (n + 5), "easy"),
        ("pass_medium", [20.10] * (n + 5), [False] * (n + 5), "medium"),
        ("pass_hard_boundary", [20.12] * (n + 5), [False] * (n + 5), "hard"),
        # Failing: drifting out of tolerance
        ("fail_drift_end", [20.0] * n + [20.5], [False] * (n + 1), "easy"),
        ("fail_drift_mid_and_end", [20.0] * 30 + [20.0 + 0.02 * i for i in range(40)], [False] * 70, "medium"),
        ("fail_hard_overshoot", [20.125] * (n + 5), [False] * (n + 5), "hard"),
        # Touching cases: test both touching-in-tol and touching-out-of-tol
        ("touch_at_t0_in_tol", [20.0] * (n + 5), [False] * (n + 4) + [True], "easy"),
        ("touch_mid_window_in_tol", [20.0] * (n + 5), [False] * 20 + [True] + [False] * (n - 16), "easy"),
        ("touch_all_out_of_tol", [25.0] * (n + 5), [True] * (n + 5), "easy"),
        # Short episode (< 0.5s) in tolerance
        ("short_episode_in_tol", [20.0] * 20, [False] * 20, "easy"),
    ]

    traces = []
    scorer_outcomes = []
    hold_outcomes = []
    for name, vals, touch, diff in cases:
        ev = _record_pr1_evidence(vals, touch, target=20.0, difficulty=diff)
        sc = score_pr1(ev)
        stl_scorer = evaluate_pr1_stl(ev, require_released_hold=False)
        stl_hold = evaluate_pr1_stl(ev, require_released_hold=True)
        hold_ok, _ = released_hold(ev.values["values"], ev.values["touching"], 20.0, TOLERANCES[diff], 120, HOLD_SECONDS)

        assert (stl_scorer.rho > 0.0) is (sc.value == 100.0), f"PR1 scorer parity mismatch on {name}"
        assert (stl_hold.rho > 0.0) is hold_ok, f"PR1 released_hold parity mismatch on {name}"

        traces.append(pr1_trace_from_evidence(ev))
        scorer_outcomes.append(sc.value == 100.0)
        hold_outcomes.append(hold_ok)

    scorer_report = verify_stl_soundness(build_pr1_stl(require_released_hold=False), traces, scorer_outcomes)
    assert scorer_report.sound is True
    assert scorer_report.false_positives == 0 and scorer_report.false_negatives == 0

    hold_report = verify_stl_soundness(build_pr1_stl(require_released_hold=True), traces, hold_outcomes)
    assert hold_report.sound is True
    assert hold_report.false_positives == 0 and hold_report.false_negatives == 0

    # Verify 120Hz vs 240Hz invariance on PR1 released-hold STL
    t120 = pr1_trace_from_series([20.05] * 80, [False] * 80, target_value=20.0, difficulty="easy", tick_hz=120)
    t240 = pr1_trace_from_series([20.05] * 160, [False] * 160, target_value=20.0, difficulty="easy", tick_hz=240)
    r120 = evaluate_stl(build_pr1_stl(require_released_hold=True), t120)
    r240 = evaluate_stl(build_pr1_stl(require_released_hold=True), t240)
    assert math.isclose(r120.rho, r240.rho, abs_tol=1e-9)
    assert r120.satisfied is True and r240.satisfied is True


def test_pr5_and_pr1_real_stl_pass_capability_gate_120hz_vs_240hz():
    from mind2act_eval.tasks.PR5.stl_spec import pr5_trace_from_raw_frames
    from mind2act_eval.vv_guard import CapabilityGate

    case = _pr5_source_case("easy", target_yaw=30.0)
    stamp = case["stamps"][0]
    card_x, card_y = stamp["card_xy"]
    holder_x, holder_y = stamp["holder_xy"]
    plate_top = 0.772
    tcps = {"Left": [0.0, 0.2, 1.0], "Right": [0.0, -0.2, 1.0]}

    def pr5_rollout(dt: float, seed: int, *, idle: bool = False):
        hz = int(round(1.0 / dt))
        frames = []
        total = int(round(0.40 * hz))
        for tick in range(1, total + 1):
            t_s = tick / float(hz)
            if idle:
                frames.append(
                    {
                        "tick": tick,
                        "position": [holder_x, holder_y, plate_top],
                        "orientation_wxyz": _quat_from_yaw_tilt(0.0),
                        "tcps": tcps,
                        "contacts": [
                            {
                                "pair": sorted([STAMP, "/World/Task/HolderA"]),
                                "impulse_ns": [0.0, 0.0, 0.01],
                                "support_normal_z": 1.0,
                            }
                        ],
                    }
                )
            elif 0.10 <= t_s <= 0.25:
                frames.append(
                    {
                        "tick": tick,
                        "position": [card_x + 0.020, card_y, 0.777],
                        "orientation_wxyz": _quat_from_yaw_tilt(30.0),
                        "tcps": tcps,
                        "contacts": [
                            {
                                "pair": sorted([STAMP + "/Face", "/World/Task/CardA"]),
                                "impulse_ns": [0.0, 0.0, 10.0 / float(hz)],
                            }
                        ],
                    }
                )
            else:
                contacts = []
                if t_s > 0.30:
                    contacts.append(
                        {
                            "pair": sorted([STAMP, "/World/Task/HolderA"]),
                            "impulse_ns": [0.0, 0.0, 0.01],
                            "support_normal_z": 1.0,
                        }
                    )
                frames.append(
                    {
                        "tick": tick,
                        "position": [holder_x, holder_y, plate_top],
                        "orientation_wxyz": _quat_from_yaw_tilt(0.0),
                        "tcps": tcps,
                        "contacts": contacts,
                    }
                )
        return pr5_trace_from_raw_frames(frames, case, support_z_m=0.768, physics_hz=hz)

    pr5_gate = CapabilityGate(rho_drift_tol=0.05).run(
        build_pr5_stl(),
        nominal_rollout=lambda dt, seed: pr5_rollout(dt, seed, idle=False),
        idle_rollout=lambda dt, seed: pr5_rollout(dt, seed, idle=True),
        seed=0,
    )
    assert pr5_gate.passed is True
    assert pr5_gate.max_rho_drift <= 1e-9
    assert pr5_gate.idle_failed is True

    def pr1_rollout(dt: float, seed: int, *, idle: bool = False):
        hz = int(round(1.0 / dt))
        n = int(round(0.8 * hz))
        vals = [10.0] * n if idle else [20.04] * n
        touch = [False] * n
        return pr1_trace_from_series(vals, touch, target_value=20.0, difficulty="easy", tick_hz=hz)

    pr1_gate = CapabilityGate(rho_drift_tol=0.05).run(
        build_pr1_stl(require_released_hold=True),
        nominal_rollout=lambda dt, seed: pr1_rollout(dt, seed, idle=False),
        idle_rollout=lambda dt, seed: pr1_rollout(dt, seed, idle=True),
        seed=0,
    )
    assert pr1_gate.passed is True
    assert pr1_gate.max_rho_drift <= 1e-9
    assert pr1_gate.idle_failed is True
