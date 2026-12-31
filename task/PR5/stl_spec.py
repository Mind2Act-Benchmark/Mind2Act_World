"""PR5 companion STL robustness specification and TaskPirtContract.

Offline-usable directly on real PR5 `NativeEvidence` / `raw-trace.jsonl` frames
with 100% Soundness parity against `mind2act_eval.tasks.PR5.scorer.score`.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mind2act_eval.contracts import NativeEvidence, to_json
from mind2act_eval.stl import (
    Always,
    And,
    Atom,
    Eventually,
    Or,
    RobustnessResult,
    STLFormula,
    evaluate_stl,
    margin_ge,
    margin_gt,
    margin_le,
    margin_lt,
)
from mind2act_eval.vv_guard import SeamSpec, TaskPirtContract

from .evidence import STAMP, rotation, under, vector
from .instances import validate_case
from .mechanism.grading import HOME_TILT_DEG, HOME_XY_TOL, HOME_YAW_DEG, HOME_Z_TOL
from .mechanism.imprint import Frame, ImprintTracker, _ang, duration_at_least

PR5_STL_SPEC_VERSION = "pr5.stl.v1"
PR5_FACE_SIDE_M = 0.050
PR5_BOX_OFFSET = (0.020, 0.0)
PR5_FALL_OFFSET_M = 0.40
_SENTINEL = 1e9

PR5_PIRT_CONTRACT = TaskPirtContract(
    task_id="PR5",
    slug="PR5",
    cou_profile="rigid_quasistatic_v1",
    seams=(
        SeamSpec(
            seam="pose_alignment",
            phase="imprint",
            kind="control",
            importance="high",
            nominal_value=0.0,
            nominal_range=(-0.002, 0.002),
            perturb_range=(-0.04, 0.04),
            unit="m",
            description="Stamp XY alignment relative to target box center on card",
        ),
        SeamSpec(
            seam="orientation_tilt",
            phase="imprint",
            kind="control",
            importance="high",
            nominal_value=0.0,
            nominal_range=(-1.0, 1.0),
            perturb_range=(-15.0, 15.0),
            unit="deg",
            description="Stamp heading yaw and face tilt relative to card normal",
        ),
        SeamSpec(
            seam="contact_depth",
            phase="imprint",
            kind="control",
            importance="high",
            nominal_value=0.0,
            nominal_range=(-0.001, 0.001),
            perturb_range=(-0.01, 0.01),
            unit="m",
            description="Press depth controlling normal impulse and imprint formation",
        ),
        SeamSpec(
            seam="lateral_slip",
            phase="imprint",
            kind="control",
            importance="high",
            nominal_value=0.0,
            nominal_range=(0.0, 0.001),
            perturb_range=(0.0, 0.012),
            unit="m",
            description="Lateral slide or twist during active contact segment",
        ),
        SeamSpec(
            seam="surface_friction",
            phase="imprint",
            kind="env",
            importance="medium",
            nominal_value=0.8,
            nominal_range=(0.6, 1.0),
            perturb_range=(0.1, 1.2),
            unit="mu",
            description="Stamp-card and stamp-holder contact friction",
        ),
        SeamSpec(
            seam="release_dwell",
            phase="return",
            kind="control",
            importance="high",
            nominal_value=0.0,
            nominal_range=(0.0, 0.002),
            perturb_range=(0.0, 0.05),
            unit="m",
            description="Stamp return pose and clean release onto holder",
        ),
    ),
    observables=(
        "pose_error",
        "orientation_error",
        "displacement",
        "quasistatic_contact",
        "support_normal",
        "cumulative_impulse",
    ),
    se2_envelope={
        "dx_m": (-0.05, 0.05),
        "dy_m": (-0.05, 0.05),
        "dyaw_deg": (-15.0, 15.0),
        "coupled_entities": (STAMP, "/World/Task/CardA", "/World/Task/HolderA"),
    },
    stl_spec_version=PR5_STL_SPEC_VERSION,
    max_probe_budget=16,
)


def _corners_inside_margin(
    x: float,
    y: float,
    yaw_deg: float,
    box_center: tuple[float, float],
    box_wh: tuple[float, float],
    face_side: float = PR5_FACE_SIDE_M,
) -> float:
    """Exact signed clearance of all 4 rotated stamp-face corners inside target box."""
    rad = math.radians(yaw_deg)
    cos_r, sin_r = math.cos(rad), math.sin(rad)
    half = face_side / 2.0
    hx, hy = box_wh[0] / 2.0, box_wh[1] / 2.0
    scale = min(hx, hy)
    worst = float("inf")
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        px = x + half * (sx * cos_r - sy * sin_r)
        py = y + half * (sx * sin_r + sy * cos_r)
        mx = margin_le(abs(px - box_center[0]), hx, scale=scale, inclusive=True)
        my = margin_le(abs(py - box_center[1]), hy, scale=scale, inclusive=True)
        worst = min(worst, mx, my)
    return worst


class _DetailedStreamingImprints:
    """Exact mirror of `StreamingImprints` retaining continuous slide/twist metrics."""

    def __init__(self) -> None:
        self.limits = ImprintTracker()
        self.first: Frame | None = None
        self.last: Frame | None = None
        self.peak: Frame | None = None
        self.slide: float = 0.0
        self.twist: float = 0.0
        self.count: int = 0
        self.first_mark: dict[str, Any] | None = None
        self.best_attempt_dur_s: float = 0.0
        self.max_force_n: float = 0.0

    def _current_mark_dict(self) -> dict[str, Any] | None:
        if self.first is None or self.last is None or self.peak is None:
            return None
        if not duration_at_least(self.first.t, self.last.t, self.limits.t_min):
            return None
        return {
            "x": self.peak.x,
            "y": self.peak.y,
            "yaw_deg": self.peak.yaw_deg,
            "duration_s": self.last.t - self.first.t,
            "slide_m": self.slide,
            "twist_deg": self.twist,
            "smeared": bool(
                self.slide > self.limits.smear_m or self.twist > self.limits.smear_yaw_deg
            ),
        }

    def update(self, frame: Frame) -> None:
        if frame.force_n > self.max_force_n:
            self.max_force_n = frame.force_n
        if frame.force_n >= self.limits.f_min and frame.tilt_deg <= self.limits.tilt_max_deg:
            if self.first is None:
                self.first = self.peak = frame
                self.slide = 0.0
                self.twist = 0.0
            elif self.peak is not None and frame.force_n > self.peak.force_n:
                self.peak = frame
            self.last = frame
            dur = self.last.t - self.first.t
            if dur > self.best_attempt_dur_s:
                self.best_attempt_dur_s = dur
            self.slide = max(self.slide, math.hypot(frame.x - self.first.x, frame.y - self.first.y))
            self.twist = max(self.twist, _ang(frame.yaw_deg, self.first.yaw_deg))
            return
        mark = self._current_mark_dict()
        self.first = self.last = self.peak = None
        if mark is not None:
            self.count += 1
            if self.first_mark is None:
                self.first_mark = mark

    def preview(self) -> tuple[int, dict[str, Any] | None]:
        open_mark = self._current_mark_dict()
        total = self.count + int(open_mark is not None)
        first = self.first_mark if self.first_mark is not None else open_mark
        return total, first


def pr5_trace_from_raw_frames(
    frames: Sequence[Mapping[str, Any]],
    source_case: Mapping[str, Any],
    *,
    support_z_m: float = 0.768,
    physics_hz: int = 120,
) -> tuple[dict[str, Any], ...]:
    """Build enriched per-tick STL trace frames from raw PR5 frame dicts."""
    if not frames:
        raise ValueError("PR5 trace requires at least one post-physics frame")
    if type(physics_hz) is not int or physics_hz <= 0:
        raise ValueError("physics_hz must be a positive integer")
    case = to_json(source_case)
    validate_case(case, case["level"])
    stamp = case["stamps"][0]
    card_xy = (float(stamp["card_xy"][0]), float(stamp["card_xy"][1]))
    holder_xy = np.asarray(stamp["holder_xy"], dtype=float)
    box_wh = (float(stamp["box_wh"][0]), float(stamp["box_wh"][1]))
    target_yaw = float(stamp["target_yaw"])
    yaw_tol = float(stamp["yaw_tol"])
    plate_top = float(support_z_m) + 0.004
    fall_z = float(support_z_m) - PR5_FALL_OFFSET_M

    tracker = _DetailedStreamingImprints()
    limits = tracker.limits
    total_frames = len(frames)
    out: list[dict[str, Any]] = []

    for idx, raw in enumerate(frames):
        tick = raw["tick"]
        if type(tick) is not int or tick != idx + 1:
            raise ValueError("PR5 requires consecutive 1-indexed post-physics ticks")
        p = vector(raw["position"], 3)
        q = vector(raw["orientation_wxyz"], 4)
        rot = rotation(q)
        if set(raw["tcps"]) != {"Left", "Right"}:
            raise ValueError("PR5 requires measured TCP poses for both arms")
        for side in ("Left", "Right"):
            vector(raw["tcps"][side], 3)

        card_impulse = np.zeros(3)
        seen_pairs: set[tuple[str, str]] = set()
        holder_normals: list[float] = []
        max_contact_impulse = 0.0
        for event in raw["contacts"]:
            pair = tuple(event["pair"])
            if (
                len(pair) != 2
                or pair != tuple(sorted(pair))
                or pair in seen_pairs
                or not all(isinstance(path, str) and path.startswith("/World/") for path in pair)
            ):
                raise ValueError("invalid or duplicate PR5 collider pair")
            seen_pairs.add(pair)
            imp = vector(event["impulse_ns"], 3)
            imp_norm = float(np.linalg.norm(imp))
            if imp_norm > max_contact_impulse:
                max_contact_impulse = imp_norm
            if any(under(path, STAMP + "/Face") for path in pair) and any(
                under(path, "/World/Task/CardA") for path in pair
            ):
                card_impulse += imp
            if any(under(path, STAMP) for path in pair) and any(
                under(path, "/World/Task/HolderA") for path in pair
            ):
                if "support_normal_z" not in event:
                    if idx == total_frames - 1:
                        raise ValueError("missing owned PR5 holder support normal")
                else:
                    nz = float(event["support_normal_z"])
                    if not math.isfinite(nz):
                        raise ValueError("nonfinite PR5 support normal")
                    holder_normals.append(nz)

        yaw_deg = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
        tilt_deg = math.degrees(math.acos(float(np.clip(rot[2, 2], -1.0, 1.0))))
        force_n = abs(float(card_impulse[2])) * float(physics_hz)
        tracker.update(
            Frame(
                t=tick / float(physics_hz),
                force_n=force_n,
                x=float(p[0] - card_xy[0]),
                y=float(p[1] - card_xy[1]),
                yaw_deg=yaw_deg,
                tilt_deg=tilt_deg,
            )
        )

        preview_count, first_mark = tracker.preview()
        is_terminal = idx == total_frames - 1
        mark0_active = (tracker.count >= 1) or is_terminal

        if preview_count >= 1 and first_mark is not None:
            imprint_formed_margin = 1.0 + max(
                0.0, (first_mark["duration_s"] - limits.t_min) / limits.t_min
            )
        elif tracker.max_force_n >= limits.f_min:
            imprint_formed_margin = min(
                -1e-6, (tracker.best_attempt_dur_s - limits.t_min) / limits.t_min
            )
        else:
            imprint_formed_margin = -1.0 + 0.5 * min(1.0, tracker.max_force_n / limits.f_min)

        no_double_margin = 1.0 if preview_count <= 1 else (1.0 - float(preview_count))

        if first_mark is not None:
            inside_margin = _corners_inside_margin(
                first_mark["x"],
                first_mark["y"],
                first_mark["yaw_deg"],
                PR5_BOX_OFFSET,
                box_wh,
                PR5_FACE_SIDE_M,
            )
            clean_slide_margin = margin_le(
                first_mark["slide_m"], limits.smear_m, scale=limits.smear_m, inclusive=True
            )
            clean_twist_margin = margin_le(
                first_mark["twist_deg"],
                limits.smear_yaw_deg,
                scale=limits.smear_yaw_deg,
                inclusive=True,
            )
            heading_err = _ang(first_mark["yaw_deg"], target_yaw)
            heading_margin = margin_le(heading_err, yaw_tol, scale=yaw_tol, inclusive=True)
        else:
            inside_margin = -1.0
            clean_slide_margin = -1.0
            clean_twist_margin = -1.0
            heading_margin = -1.0

        xy_err = float(np.linalg.norm(p[:2] - holder_xy))
        z_err = float(abs(p[2] - plate_top))
        yaw_home_err = abs((yaw_deg + 180.0) % 360.0 - 180.0)
        max_holder_nz = max(holder_normals) if holder_normals else -1.0

        out.append(
            {
                "tick": tick,
                "t_s": tick / float(physics_hz),
                "is_terminal": is_terminal,
                "mark0_active": mark0_active,
                "position": p.tolist(),
                "max_impulse_ns": max_contact_impulse,
                "imprint_count": preview_count,
                "no_fall_margin": margin_ge(float(p[2]), fall_z, scale=PR5_FALL_OFFSET_M, inclusive=True),
                "imprint_formed_margin": imprint_formed_margin,
                "no_double_imprint_margin": no_double_margin,
                "inside_box_margin": inside_margin,
                "clean_slide_margin": clean_slide_margin,
                "clean_twist_margin": clean_twist_margin,
                "heading_margin": heading_margin,
                "home_xy_margin": margin_lt(xy_err, HOME_XY_TOL, scale=HOME_XY_TOL),
                "home_z_margin": margin_lt(z_err, HOME_Z_TOL, scale=HOME_Z_TOL),
                "home_tilt_margin": margin_lt(tilt_deg, HOME_TILT_DEG, scale=HOME_TILT_DEG),
                "home_yaw_margin": margin_lt(yaw_home_err, HOME_YAW_DEG, scale=HOME_YAW_DEG),
                "supported_by_holder_margin": margin_gt(max_holder_nz, 0.0, scale=1.0),
            }
        )
    return tuple(out)


def pr5_trace_from_evidence(
    evidence: NativeEvidence,
    *,
    strict: bool = False,
    physics_hz: int = 120,
) -> tuple[dict[str, Any], ...]:
    """Load and validate real PR5 `NativeEvidence` (`raw-trace.jsonl`) into an STL trace."""
    if (
        not isinstance(evidence, NativeEvidence)
        or evidence.task_id != "PR5"
        or type(evidence.tick) is not int
        or evidence.tick < 1
    ):
        raise ValueError("missing PR5 native evidence")
    values = evidence.values
    if set(values) != {"source_case", "support_z_m", "raw_trace"}:
        raise ValueError("PR5 evidence schema/coverage mismatch")
    validate_case(values["source_case"], values["source_case"]["level"])
    if values["support_z_m"] != 0.768:
        raise ValueError("PR5 evidence support height differs from selected source")
    trace_info = values["raw_trace"]
    if (
        set(trace_info) != {"path", "sha256", "bytes", "frames"}
        or type(trace_info["frames"]) is not int
        or trace_info["frames"] != evidence.tick
        or type(trace_info["bytes"]) is not int
        or trace_info["bytes"] <= 0
        or not isinstance(trace_info["sha256"], str)
        or len(trace_info["sha256"]) != 64
    ):
        raise ValueError("PR5 raw trace receipt mismatch")
    path = Path(trace_info["path"])
    if not path.is_absolute() or path.stat().st_size != trace_info["bytes"]:
        raise ValueError("PR5 raw trace length mismatch")

    frames: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            frame = json.loads(line)
            if set(frame) != {"tick", "position", "orientation_wxyz", "tcps", "contacts"}:
                raise ValueError("PR5 STL trace accepts only native measurements")
            frames.append(frame)
    if len(frames) != evidence.tick or (strict and digest.hexdigest() != trace_info["sha256"]):
        raise ValueError("PR5 raw trace hash/coverage mismatch")
    return pr5_trace_from_raw_frames(
        frames,
        values["source_case"],
        support_z_m=values["support_z_m"],
        physics_hz=physics_hz,
    )


def build_pr5_stl() -> STLFormula:
    """Build trace-length-independent PR5 STL formula covering all 7 obligations:
    `single` (`imprint_formed` & `no_double_imprint`), `inside`, `clean`
    (`clean_slide` & `clean_twist`), `heading`, `home` (`home_xy`, `home_z`,
    `home_tilt`, `home_yaw`), `supported_by_holder`, and `no_fall`.
    """
    no_fall = Always(
        Atom("no_fall", lambda f: f["no_fall_margin"]),
        name="always_no_fall",
    )
    single = And(
        Eventually(
            Atom("imprint_formed", lambda f: f["imprint_formed_margin"]),
            name="eventually_imprint_formed",
        ),
        Always(
            Atom("no_double_imprint", lambda f: f["no_double_imprint_margin"]),
            name="always_no_double_imprint",
        ),
        name="single",
    )
    mark_quality = Always(
        Or(
            Atom("_before_mark0", lambda f: _SENTINEL if not f["mark0_active"] else -_SENTINEL, hidden=True),
            And(
                Atom("inside", lambda f: f["inside_box_margin"]),
                And(
                    Atom("clean_slide", lambda f: f["clean_slide_margin"]),
                    Atom("clean_twist", lambda f: f["clean_twist_margin"]),
                    name="clean",
                ),
                Atom("heading", lambda f: f["heading_margin"]),
                name="imprint_quality",
            ),
        ),
        name="always_imprint_quality",
    )
    terminal_home = Always(
        Or(
            Atom("_before_terminal", lambda f: _SENTINEL if not f["is_terminal"] else -_SENTINEL, hidden=True),
            And(
                And(
                    Atom("home_xy", lambda f: f["home_xy_margin"]),
                    Atom("home_z", lambda f: f["home_z_margin"]),
                    Atom("home_tilt", lambda f: f["home_tilt_margin"]),
                    Atom("home_yaw", lambda f: f["home_yaw_margin"]),
                    name="home",
                ),
                Atom("supported_by_holder", lambda f: f["supported_by_holder_margin"]),
                name="terminal_return",
            ),
        ),
        name="always_terminal_return",
    )
    return And(no_fall, single, mark_quality, terminal_home, name="pr5_task_stl")


def evaluate_pr5_stl(
    evidence: NativeEvidence,
    *,
    strict: bool = False,
    physics_hz: int = 120,
) -> RobustnessResult:
    """Evaluate PR5 STL directly on a real PR5 `NativeEvidence` bundle."""
    trace = pr5_trace_from_evidence(evidence, strict=strict, physics_hz=physics_hz)
    return evaluate_stl(build_pr5_stl(), trace)


__all__ = [
    "PR5_STL_SPEC_VERSION",
    "PR5_PIRT_CONTRACT",
    "pr5_trace_from_raw_frames",
    "pr5_trace_from_evidence",
    "build_pr5_stl",
    "evaluate_pr5_stl",
]
