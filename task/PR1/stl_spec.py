"""PR1 companion STL robustness specification and TaskPirtContract.

Offline-usable directly on real PR1 `NativeEvidence` (`values[]` / `touching[]`).
Provides:
- Default scorer-parity STL (`require_released_hold=False`) with exact 100%
  Soundness parity against `mind2act_eval.tasks.PR1.scorer.score` (final T0
  resistance within difficulty tolerance).
- Full released-hold dwell STL (`require_released_hold=True`) with exact 100%
  Soundness parity against `mind2act_eval.tasks._precision.stability.released_hold`
  (continuous resistance in tolerance AND untouched for `hold_seconds`).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from mind2act_eval.contracts import NativeEvidence
from mind2act_eval.stl import (
    Always,
    And,
    Atom,
    Not,
    Or,
    RobustnessResult,
    STLFormula,
    evaluate_stl,
    margin_bool,
    margin_le,
)
from mind2act_eval.tasks._precision.stability import KEYS
from mind2act_eval.vv_guard import SeamSpec, TaskPirtContract

from .scorer import HOLD_SECONDS, TOLERANCES, difficulty as pr1_difficulty

PR1_STL_SPEC_VERSION = "pr1.stl.v1"
_SENTINEL = 1e9

PR1_PIRT_CONTRACT = TaskPirtContract(
    task_id="PR1",
    slug="PR1",
    cou_profile="precision_instrument_v1",
    seams=(
        SeamSpec(
            seam="pose_alignment",
            phase="grasp",
            kind="control",
            importance="high",
            nominal_value=0.0,
            nominal_range=(-0.002, 0.002),
            perturb_range=(-0.03, 0.03),
            unit="m",
            description="Gripper alignment with rheostat slider carriage",
        ),
        SeamSpec(
            seam="grasp_closure",
            phase="grasp",
            kind="control",
            importance="high",
            nominal_value=0.0,
            nominal_range=(0.0, 0.05),
            perturb_range=(0.0, 0.5),
            unit="norm",
            description="Gripper closure engagement with slider carriage",
        ),
        SeamSpec(
            seam="approach_velocity",
            phase="adjust",
            kind="control",
            importance="medium",
            nominal_value=0.05,
            nominal_range=(0.01, 0.1),
            perturb_range=(0.01, 0.5),
            unit="m/s",
            description="Slider adjustment speed affecting overshoot and settling",
        ),
        SeamSpec(
            seam="release_dwell",
            phase="release",
            kind="control",
            importance="high",
            nominal_value=0.5,
            nominal_range=(0.5, 1.0),
            perturb_range=(0.0, 1.0),
            unit="s",
            description="Clean disengagement and untouched hold dwell at target resistance",
        ),
        SeamSpec(
            seam="surface_friction",
            phase="adjust",
            kind="env",
            importance="medium",
            nominal_value=0.9,
            nominal_range=(0.7, 1.1),
            perturb_range=(0.1, 1.5),
            unit="mu",
            description="Slider-rail friction governing carriage drift on release",
        ),
        SeamSpec(
            seam="articulation_joint",
            phase="adjust",
            kind="env",
            importance="high",
            nominal_value=0.0,
            nominal_range=(-0.001, 0.001),
            perturb_range=(-0.05, 0.05),
            unit="m",
            description="Prismatic slider rail zero/damping bias",
        ),
    ),
    observables=(
        "measured_reading",
        "slider_position",
        "touch_boolean",
        "dwell_duration",
        "pose_error",
        "gripper_width",
    ),
    se2_envelope={
        "dx_m": (-0.05, 0.05),
        "dy_m": (-0.05, 0.05),
        "dyaw_deg": (-10.0, 10.0),
        "coupled_entities": ("/World/Task/Rheostat", "/World/Task/Rheostat/Carriage"),
    },
    stl_spec_version=PR1_STL_SPEC_VERSION,
    max_probe_budget=14,
)


def _required_hold_samples(tick_hz: int, hold_seconds: float) -> int:
    """Minimum trailing samples whose span `(k - 1) / tick_hz >= hold_seconds - 1e-12`."""
    if type(tick_hz) is not int or tick_hz <= 0:
        raise ValueError("tick_hz must be a positive integer")
    if not math.isfinite(hold_seconds) or hold_seconds < 0.0:
        raise ValueError("hold_seconds must be finite and non-negative")
    if hold_seconds <= 1e-12:
        return 1
    return max(1, math.ceil((hold_seconds - 1e-12) * tick_hz) + 1)


def pr1_trace_from_series(
    values: Sequence[float],
    touching: Sequence[bool],
    *,
    target_value: float,
    difficulty: str = "easy",
    tick_hz: int = 120,
    first_tick: int = 1,
    hold_seconds: float = HOLD_SECONDS,
    consecutive: bool = True,
) -> tuple[dict[str, Any], ...]:
    """Build per-tick PR1 STL trace frames from raw resistance and touch series."""
    if difficulty not in TOLERANCES:
        raise ValueError(f"unknown PR1 difficulty: {difficulty!r}")
    if not values or len(values) != len(touching):
        raise ValueError("PR1 values and touching must be non-empty and equal length")
    target = float(target_value)
    if not math.isfinite(target):
        raise ValueError("nonfinite PR1 target_value")
    tolerance = TOLERANCES[difficulty]
    n = len(values)
    n_req = _required_hold_samples(tick_hz, hold_seconds)
    has_full_window = n >= n_req

    out: list[dict[str, Any]] = []
    run_start: int | None = None
    for idx, (raw_val, raw_touch) in enumerate(zip(values, touching)):
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"nonfinite PR1 resistance reading at index {idx}")
        touched = bool(raw_touch)
        err = abs(val - target)
        if err <= tolerance + 1e-12 and not touched:
            run_start = idx if run_start is None else run_start
            dwell_s = (idx - run_start) / float(tick_hz)
        else:
            run_start = None
            dwell_s = 0.0
        out.append(
            {
                "tick": first_tick + idx,
                "t_s": (first_tick + idx) / float(tick_hz),
                "measured_reading": val,
                "target_value": target,
                "resistance_error_ohm": err,
                "tolerance_ohm": tolerance,
                "touching": touched,
                "dwell_duration_s": dwell_s,
                "hold_seconds": float(hold_seconds),
                "consecutive": bool(consecutive),
                "is_terminal": idx == n - 1,
                "in_hold_window": idx >= n - n_req,
                "has_full_hold_window": has_full_window,
            }
        )
    return tuple(out)


def pr1_trace_from_evidence(
    evidence: NativeEvidence,
    *,
    hold_seconds: float = HOLD_SECONDS,
) -> tuple[dict[str, Any], ...]:
    """Convert real PR1 `NativeEvidence` into an enriched per-tick STL trace."""
    if not isinstance(evidence, NativeEvidence) or evidence.task_id != "PR1":
        raise ValueError("not PR1 evidence")
    v = evidence.values
    if set(v) - {"difficulty"} != KEYS or not v["values"]:
        raise ValueError("missing final resistance evidence")
    if v["first_tick"] + len(v["values"]) - 1 != evidence.tick:
        raise ValueError("final resistance sample is not T0")
    level = pr1_difficulty(evidence)
    return pr1_trace_from_series(
        v["values"],
        v["touching"],
        target_value=v["target_value"],
        difficulty=level,
        tick_hz=v["tick_hz"],
        first_tick=v["first_tick"],
        hold_seconds=hold_seconds,
        consecutive=bool(v["consecutive"]),
    )


def build_pr1_stl(*, require_released_hold: bool = False) -> STLFormula:
    """Build trace-length-independent PR1 STL formula.

    - `require_released_hold=False` (default): exact Soundness parity with
      `task/PR1/scorer.py` (`abs(values[-1] - target) <= tolerance + 1e-12`).
    - `require_released_hold=True`: exact Soundness parity with
      `task/_precision/stability.released_hold` (continuous in-tolerance AND
      untouched across the trailing `hold_seconds` dwell window).
    """
    if not require_released_hold:
        return Always(
            Or(
                Atom(
                    "_before_terminal",
                    lambda f: _SENTINEL if not f["is_terminal"] else -_SENTINEL,
                    hidden=True,
                ),
                Atom(
                    "final_resistance_in_tol",
                    lambda f: margin_le(
                        f["resistance_error_ohm"],
                        f["tolerance_ohm"] + 1e-12,
                        scale=f["tolerance_ohm"],
                        inclusive=True,
                    ),
                ),
            ),
            name="pr1_terminal_resistance",
        )

    window_coverage = Always(
        Or(
            Atom(
                "_before_terminal",
                lambda f: _SENTINEL if not f["is_terminal"] else -_SENTINEL,
                hidden=True,
            ),
            Atom(
                "hold_window_length",
                lambda f: margin_bool(f["has_full_hold_window"], magnitude=1.0),
            ),
        ),
        name="pr1_window_coverage",
    )
    released_dwell = Always(
        Or(
            Atom(
                "_before_hold_window",
                lambda f: _SENTINEL if not f["in_hold_window"] else -_SENTINEL,
                hidden=True,
            ),
            And(
                Atom(
                    "resistance_in_tol",
                    lambda f: margin_le(
                        f["resistance_error_ohm"],
                        f["tolerance_ohm"] + 1e-12,
                        scale=f["tolerance_ohm"],
                        inclusive=True,
                    ),
                ),
                Not(
                    Atom("touching", lambda f: margin_bool(f["touching"], magnitude=1.0)),
                    name="released",
                ),
                name="in_tol_and_released",
            ),
        ),
        name="pr1_released_hold_dwell",
    )
    return And(window_coverage, released_dwell, name="pr1_released_hold")


def evaluate_pr1_stl(
    evidence: NativeEvidence,
    *,
    require_released_hold: bool = False,
    hold_seconds: float = HOLD_SECONDS,
) -> RobustnessResult:
    """Evaluate PR1 STL directly on a real PR1 `NativeEvidence` bundle."""
    trace = pr1_trace_from_evidence(evidence, hold_seconds=hold_seconds)
    return evaluate_stl(build_pr1_stl(require_released_hold=require_released_hold), trace)


__all__ = [
    "PR1_STL_SPEC_VERSION",
    "PR1_PIRT_CONTRACT",
    "pr1_trace_from_series",
    "pr1_trace_from_evidence",
    "build_pr1_stl",
    "evaluate_pr1_stl",
]
