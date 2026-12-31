"""PIRT + ASME V&V 40 Context of Use (COU) + NASA-STD-7009B Dual-Track Gate.

Track A (CapabilityGate): verifies timestep convergence (`dt` vs `dt/2`),
idle fail-to-pass, metric unit/finiteness hygiene, and deterministic replay
before a task/scene contract is frozen.

Track B (ResultsGate): checks every counterfactual `do()` rollout for
Woodward I3 "fat-hand" violations (interpenetration, non-physical velocity
or impulse spikes, NaN/Inf, or out-of-COU observables).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot, isfinite, sqrt
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from .contracts import freeze
from .stl import STLFormula, evaluate_stl

SEAM_VOCAB: tuple[str, ...] = (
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

SEAM_VOCAB_SET: frozenset[str] = frozenset(SEAM_VOCAB)


@dataclass(frozen=True)
class CouProfile:
    """ASME V&V 40 Context of Use observable contract."""

    name: str
    allowed: tuple[str, ...]
    forbidden: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.allowed:
            raise ValueError("CouProfile requires name and allowed observables")
        overlap = set(self.allowed) & set(self.forbidden)
        if overlap:
            raise ValueError(f"COU observables cannot be both allowed and forbidden: {sorted(overlap)}")

    @property
    def allowed_observables(self) -> tuple[str, ...]:
        return self.allowed

    @property
    def forbidden_observables(self) -> tuple[str, ...]:
        return self.forbidden

    def __getitem__(self, key: str) -> Any:
        if key in ("allowed", "allowed_observables"):
            return self.allowed
        if key in ("forbidden", "forbidden_observables"):
            return self.forbidden
        if key == "name":
            return self.name
        raise KeyError(key)

    def validate_observable(self, observable: str) -> None:
        if observable in self.forbidden:
            raise ValueError(
                f"observable {observable!r} is FORBIDDEN under COU profile {self.name!r}"
            )
        if observable not in self.allowed:
            raise ValueError(
                f"observable {observable!r} is not in allowed observables for COU profile {self.name!r}"
            )


COU_PROFILES: Mapping[str, CouProfile] = MappingProxyType(
    {
        "rigid_quasistatic_v1": CouProfile(
            name="rigid_quasistatic_v1",
            allowed=(
                "pose_error",
                "orientation_error",
                "displacement",
                "joint_angle",
                "quasistatic_contact",
                "support_normal",
                "cumulative_impulse",
                "gripper_width",
            ),
            forbidden=(
                "peak_1ms_contact_force",
                "deformable_tearing",
                "fluid_splash",
            ),
        ),
        "precision_instrument_v1": CouProfile(
            name="precision_instrument_v1",
            allowed=(
                "measured_reading",
                "slider_position",
                "touch_boolean",
                "dwell_duration",
                "pose_error",
                "gripper_width",
            ),
            forbidden=("peak_1ms_contact_force",),
        ),
    }
)


def validate_seam_name(seam: str) -> str:
    """Validate that `seam` belongs to the canonical 12-entry `SEAM_VOCAB`."""
    if not isinstance(seam, str) or seam not in SEAM_VOCAB_SET:
        raise ValueError(f"unknown PIRT seam {seam!r}; must be in canonical SEAM_VOCAB")
    return seam


def validate_cou_profile(profile_name: str) -> CouProfile:
    """Validate and return a canonical `CouProfile`."""
    if not isinstance(profile_name, str) or profile_name not in COU_PROFILES:
        raise ValueError(
            f"unknown COU profile {profile_name!r}; expected one of {tuple(COU_PROFILES)}"
        )
    return COU_PROFILES[profile_name]


def _validate_range(bounds: tuple[float, float], label: str) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{label} must be a 2-tuple (low, high)")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (isfinite(lo) and isfinite(hi)) or lo > hi:
        raise ValueError(f"{label} must be finite and ordered, got {(lo, hi)!r}")
    return (lo, hi)


@dataclass(frozen=True)
class SeamSpec:
    """One PIRT-identified physical or control intervention seam."""

    seam: str
    phase: str
    kind: str
    importance: str = "high"
    nominal_value: Any = 0.0
    nominal_range: tuple[float, float] = (0.0, 0.0)
    perturb_range: tuple[float, float] = (0.0, 0.0)
    unit: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        validate_seam_name(self.seam)
        if not isinstance(self.phase, str) or not self.phase.strip():
            raise ValueError("SeamSpec.phase must be non-empty")
        if self.kind not in ("env", "control"):
            raise ValueError(f"SeamSpec.kind must be 'env' or 'control', got {self.kind!r}")
        if self.importance not in ("high", "medium", "low"):
            raise ValueError(
                f"SeamSpec.importance must be 'high', 'medium', or 'low', got {self.importance!r}"
            )
        object.__setattr__(self, "nominal_range", _validate_range(self.nominal_range, "nominal_range"))
        object.__setattr__(self, "perturb_range", _validate_range(self.perturb_range, "perturb_range"))
        object.__setattr__(self, "nominal_value", freeze(self.nominal_value))


@dataclass(frozen=True)
class TaskPirtContract:
    """Task-level PIRT + ASME V&V 40 COU contract."""

    task_id: str
    slug: str
    cou_profile: str
    seams: tuple[SeamSpec, ...]
    observables: tuple[str, ...]
    se2_envelope: Mapping[str, Any] = field(
        default_factory=lambda: {
            "dx_m": (-0.05, 0.05),
            "dy_m": (-0.05, 0.05),
            "dyaw_deg": (-15.0, 15.0),
            "coupled_entities": (),
        }
    )
    stl_spec_version: str = "stl.v1"
    max_probe_budget: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("TaskPirtContract.task_id must be non-empty")
        if not isinstance(self.slug, str) or not self.slug.strip():
            raise ValueError("TaskPirtContract.slug must be non-empty")
        profile = validate_cou_profile(self.cou_profile)
        seams_tuple = tuple(self.seams)
        if not seams_tuple:
            raise ValueError("TaskPirtContract requires at least one SeamSpec")
        seen: set[str] = set()
        for spec in seams_tuple:
            if not isinstance(spec, SeamSpec):
                raise TypeError("seams must contain SeamSpec instances")
            if spec.seam in seen:
                raise ValueError(f"duplicate seam in TaskPirtContract: {spec.seam!r}")
            seen.add(spec.seam)
        object.__setattr__(self, "seams", seams_tuple)

        obs_tuple = tuple(self.observables)
        if not obs_tuple:
            raise ValueError("TaskPirtContract requires at least one declared observable")
        for obs in obs_tuple:
            profile.validate_observable(obs)
        object.__setattr__(self, "observables", obs_tuple)

        if type(self.max_probe_budget) is not int or self.max_probe_budget <= 0:
            raise ValueError("max_probe_budget must be a positive integer")
        for axis in ("dx_m", "dy_m", "dyaw_deg"):
            if axis not in self.se2_envelope:
                raise ValueError(f"se2_envelope missing required axis {axis!r}")
            bound = self.se2_envelope[axis]
            if isinstance(bound, (int, float)):
                if not isfinite(float(bound)) or float(bound) < 0.0:
                    raise ValueError(f"se2_envelope[{axis!r}] scalar bound must be finite and >= 0")
            else:
                _validate_range(bound, f"se2_envelope.{axis}")
        object.__setattr__(self, "se2_envelope", freeze(self.se2_envelope))

    @property
    def profile(self) -> CouProfile:
        return COU_PROFILES[self.cou_profile]

    @property
    def seam_names(self) -> tuple[str, ...]:
        return tuple(s.seam for s in self.seams)

    def get_seam(self, name: str) -> SeamSpec:
        for spec in self.seams:
            if spec.seam == name:
                return spec
        raise KeyError(f"seam {name!r} not declared in TaskPirtContract({self.task_id})")

    def validate_observable(self, observable: str) -> None:
        self.profile.validate_observable(observable)


def _walk_finite(value: Any, path: str = "frame") -> tuple[bool, str | None]:
    if value is None or isinstance(value, (bool, str, int)):
        return True, None
    if isinstance(value, float):
        if not isfinite(value):
            return False, f"nonfinite_float:{path}"
        return True, None
    if isinstance(value, Mapping):
        for k, v in value.items():
            ok, reason = _walk_finite(v, f"{path}.{k}")
            if not ok:
                return False, reason
        return True, None
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            ok, reason = _walk_finite(item, f"{path}[{i}]")
            if not ok:
                return False, reason
        return True, None
    # Support numpy scalars or numeric objects safely without importing numpy.
    if hasattr(value, "__float__"):
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return True, None
        if not isfinite(fval):
            return False, f"nonfinite_numeric:{path}"
        return True, None
    return True, None


def _norm(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return abs(float(value))
    if isinstance(value, (list, tuple)):
        nums = [float(x) for x in value]
        if len(nums) == 2:
            return hypot(nums[0], nums[1])
        return sqrt(sum(x * x for x in nums))
    if hasattr(value, "__iter__") and not isinstance(value, (str, bytes, Mapping)):
        nums = [float(x) for x in value]
        return sqrt(sum(x * x for x in nums))
    return abs(float(value))


def _default_units_check(trace: Sequence[Any], *, max_position_m: float = 10.0) -> tuple[bool, str | None]:
    if not trace:
        return False, "empty_trace"
    for idx, frame in enumerate(trace):
        ok, reason = _walk_finite(frame, f"tick[{idx}]")
        if not ok:
            return False, reason
        if isinstance(frame, Mapping):
            for key in ("position", "pos_m", "tcp_pos_m"):
                if key in frame and frame[key] is not None:
                    if _norm(frame[key]) > max_position_m:
                        return False, f"units_out_of_meter_bounds:{key}@{idx}"
    return True, None


@dataclass(frozen=True)
class CapabilityGateResult:
    """NASA-STD-7009B Track A Capability Gate verification result."""

    passed: bool
    dt_120_rho: float
    dt_240_rho: float
    max_rho_drift: float
    units_ok: bool
    idle_failed: bool
    idle_rho: float
    deterministic_ok: bool
    determinism_drift: float
    reasons: tuple[str, ...] = ()

    def to_fai_dict(self) -> dict[str, Any]:
        """Serialize the canonical `capability_gate` block for `mind2act_world.fai_result.v1`."""
        return {
            "passed": self.passed,
            "dt_120_rho": self.dt_120_rho,
            "dt_240_rho": self.dt_240_rho,
            "max_rho_drift": self.max_rho_drift,
            "units_ok": self.units_ok,
            "idle_failed": self.idle_failed,
        }


@dataclass(frozen=True)
class CapabilityGate:
    """Track A verifier: timestep convergence, idle fail-to-pass, units, determinism."""

    dt_coarse: float = 1.0 / 120.0
    dt_fine: float = 1.0 / 240.0
    rho_drift_tol: float = 0.05
    determinism_tol: float = 1e-9
    max_position_m: float = 10.0

    def __post_init__(self) -> None:
        for name in ("dt_coarse", "dt_fine", "max_position_m"):
            val = float(getattr(self, name))
            if not isfinite(val) or val <= 0.0:
                raise ValueError(f"CapabilityGate.{name} must be positive and finite")
        for name in ("rho_drift_tol", "determinism_tol"):
            val = float(getattr(self, name))
            if not isfinite(val) or val < 0.0:
                raise ValueError(f"CapabilityGate.{name} must be non-negative and finite")

    def run(
        self,
        stl_formula: STLFormula,
        *,
        nominal_rollout: Callable[[float, int], Sequence[Any]],
        idle_rollout: Callable[[float, int], Sequence[Any]],
        seed: int = 0,
        units_checker: Callable[[Sequence[Any]], bool] | None = None,
    ) -> CapabilityGateResult:
        return run_capability_gate(
            stl_formula,
            nominal_rollout=nominal_rollout,
            idle_rollout=idle_rollout,
            seed=seed,
            dt_coarse=self.dt_coarse,
            dt_fine=self.dt_fine,
            rho_drift_tol=self.rho_drift_tol,
            determinism_tol=self.determinism_tol,
            max_position_m=self.max_position_m,
            units_checker=units_checker,
        )


def run_capability_gate(
    stl_formula: STLFormula,
    *,
    nominal_rollout: Callable[[float, int], Sequence[Any]],
    idle_rollout: Callable[[float, int], Sequence[Any]],
    seed: int = 0,
    dt_coarse: float = 1.0 / 120.0,
    dt_fine: float = 1.0 / 240.0,
    rho_drift_tol: float = 0.05,
    determinism_tol: float = 1e-9,
    max_position_m: float = 10.0,
    units_checker: Callable[[Sequence[Any]], bool] | None = None,
) -> CapabilityGateResult:
    """Execute NASA-STD-7009B Track A Capability Gate checks."""
    reasons: list[str] = []

    trace_120 = nominal_rollout(dt_coarse, seed)
    trace_240 = nominal_rollout(dt_fine, seed)
    trace_120_repeat = nominal_rollout(dt_coarse, seed)
    trace_idle = idle_rollout(dt_coarse, seed)

    units_ok = True
    for label, tr in (
        ("dt_120", trace_120),
        ("dt_240", trace_240),
        ("dt_120_repeat", trace_120_repeat),
        ("idle", trace_idle),
    ):
        ok, why = _default_units_check(tr, max_position_m=max_position_m)
        if not ok:
            units_ok = False
            reasons.append(f"units_failed:{label}:{why}")
        elif units_checker is not None and not bool(units_checker(tr)):
            units_ok = False
            reasons.append(f"units_checker_failed:{label}")

    if not units_ok:
        return CapabilityGateResult(
            passed=False,
            dt_120_rho=-1.0,
            dt_240_rho=-1.0,
            max_rho_drift=0.0,
            units_ok=False,
            idle_failed=False,
            idle_rho=0.0,
            deterministic_ok=False,
            determinism_drift=0.0,
            reasons=tuple(reasons),
        )

    res_120 = evaluate_stl(stl_formula, trace_120)
    res_240 = evaluate_stl(stl_formula, trace_240)
    res_repeat = evaluate_stl(stl_formula, trace_120_repeat)
    res_idle = evaluate_stl(stl_formula, trace_idle)

    max_rho_drift = abs(res_120.rho - res_240.rho)
    same_sign = (res_120.rho > 0.0) == (res_240.rho > 0.0)
    convergence_ok = max_rho_drift <= rho_drift_tol and same_sign
    if max_rho_drift > rho_drift_tol:
        reasons.append(f"dt_convergence_drift_exceeded:{max_rho_drift:.6g}>{rho_drift_tol:.6g}")
    if not same_sign:
        reasons.append(f"dt_convergence_sign_flip:dt120={res_120.rho:.6g},dt240={res_240.rho:.6g}")

    idle_failed = bool(res_idle.rho < 0.0)
    if not idle_failed:
        reasons.append(f"idle_policy_did_not_fail:idle_rho={res_idle.rho:.6g}")

    det_drift = abs(res_120.rho - res_repeat.rho)
    deterministic_ok = det_drift <= determinism_tol and res_120.satisfied == res_repeat.satisfied
    if not deterministic_ok:
        reasons.append(f"nondeterministic_replay:drift={det_drift:.6g}>{determinism_tol:.6g}")

    passed = bool(convergence_ok and idle_failed and units_ok and deterministic_ok)
    return CapabilityGateResult(
        passed=passed,
        dt_120_rho=res_120.rho,
        dt_240_rho=res_240.rho,
        max_rho_drift=max_rho_drift,
        units_ok=units_ok,
        idle_failed=idle_failed,
        idle_rho=res_idle.rho,
        deterministic_ok=deterministic_ok,
        determinism_drift=det_drift,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class ResultsGateVerdict:
    """NASA-STD-7009B Track B Results Gate verdict for one counterfactual rollout."""

    surgery_valid: bool
    reasons: tuple[str, ...]
    max_observed_penetration_m: float
    max_observed_linear_vel_mps: float
    max_observed_angular_vel_radps: float
    max_observed_impulse_ns: float
    first_violation_tick: int | None = None


@dataclass(frozen=True)
class ResultsGate:
    """Track B verifier: rejects Woodward I3 fat-hand counterfactual rollouts."""

    max_penetration_m: float = 0.005
    max_linear_vel_mps: float = 5.0
    max_angular_vel_radps: float = 25.0
    max_impulse_ns: float = 50.0
    max_position_m: float = 10.0
    cou_profile: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_penetration_m",
            "max_linear_vel_mps",
            "max_angular_vel_radps",
            "max_impulse_ns",
            "max_position_m",
        ):
            val = float(getattr(self, name))
            if not isfinite(val) or val <= 0.0:
                raise ValueError(f"ResultsGate.{name} must be positive and finite")
        if self.cou_profile is not None:
            validate_cou_profile(self.cou_profile)

    def check(self, trace: Sequence[Any]) -> ResultsGateVerdict:
        return check_surgery_results(
            trace,
            max_penetration_m=self.max_penetration_m,
            max_linear_vel_mps=self.max_linear_vel_mps,
            max_angular_vel_radps=self.max_angular_vel_radps,
            max_impulse_ns=self.max_impulse_ns,
            max_position_m=self.max_position_m,
            cou_profile=self.cou_profile,
        )


def check_surgery_results(
    trace: Sequence[Any],
    *,
    max_penetration_m: float = 0.005,
    max_linear_vel_mps: float = 5.0,
    max_angular_vel_radps: float = 25.0,
    max_impulse_ns: float = 50.0,
    max_position_m: float = 10.0,
    cou_profile: str | None = None,
) -> ResultsGateVerdict:
    """Validate a single counterfactual `do()` rollout for Woodward I3 physical integrity."""
    forbidden_obs = COU_PROFILES[cou_profile].forbidden if cou_profile is not None else ()
    if not trace:
        return ResultsGateVerdict(
            surgery_valid=False,
            reasons=("empty_trace",),
            max_observed_penetration_m=0.0,
            max_observed_linear_vel_mps=0.0,
            max_observed_angular_vel_radps=0.0,
            max_observed_impulse_ns=0.0,
            first_violation_tick=0,
        )

    reasons: list[str] = []
    first_bad_tick: int | None = None
    max_pen = 0.0
    max_lin = 0.0
    max_ang = 0.0
    max_imp = 0.0

    def _flag(tick: int, msg: str) -> None:
        nonlocal first_bad_tick
        if first_bad_tick is None:
            first_bad_tick = tick
        if msg not in reasons:
            reasons.append(msg)

    for idx, frame in enumerate(trace):
        ok, why = _walk_finite(frame, f"tick[{idx}]")
        if not ok:
            _flag(idx, f"nonfinite_value:{why}")
            continue
        if not isinstance(frame, Mapping):
            continue

        for bad_obs in forbidden_obs:
            if bad_obs in frame:
                _flag(idx, f"forbidden_cou_observable:{bad_obs}")

        if frame.get("fat_hand_violation") is True:
            _flag(idx, "explicit_fat_hand_violation")

        for key in ("penetration_m", "max_penetration_m", "contact_penetration_m"):
            if key in frame and frame[key] is not None:
                val = _norm(frame[key])
                if val > max_pen:
                    max_pen = val
                if val > max_penetration_m:
                    _flag(idx, f"penetration_exceeded:{val:.6g}>{max_penetration_m:.6g}")

        for key in ("linear_velocity", "linear_vel_mps", "vel_mps"):
            if key in frame and frame[key] is not None:
                val = _norm(frame[key])
                if val > max_lin:
                    max_lin = val
                if val > max_linear_vel_mps:
                    _flag(idx, f"linear_velocity_spike:{val:.6g}>{max_linear_vel_mps:.6g}")

        for key in ("angular_velocity", "angular_vel_radps", "omega_radps"):
            if key in frame and frame[key] is not None:
                val = _norm(frame[key])
                if val > max_ang:
                    max_ang = val
                if val > max_angular_vel_radps:
                    _flag(idx, f"angular_velocity_spike:{val:.6g}>{max_angular_vel_radps:.6g}")

        for key in ("impulse_ns", "max_impulse_ns", "contact_impulse_ns"):
            if key in frame and frame[key] is not None:
                val = _norm(frame[key])
                if val > max_imp:
                    max_imp = val
                if val > max_impulse_ns:
                    _flag(idx, f"impulse_spike:{val:.6g}>{max_impulse_ns:.6g}")

        if "contacts" in frame and isinstance(frame["contacts"], Sequence):
            for contact in frame["contacts"]:
                if isinstance(contact, Mapping) and "impulse_ns" in contact:
                    val = _norm(contact["impulse_ns"])
                    if val > max_imp:
                        max_imp = val
                    if val > max_impulse_ns:
                        _flag(idx, f"impulse_spike:{val:.6g}>{max_impulse_ns:.6g}")

        for key in ("position", "pos_m"):
            if key in frame and frame[key] is not None:
                val = _norm(frame[key])
                if val > max_position_m:
                    _flag(idx, f"position_explosion:{val:.6g}>{max_position_m:.6g}")

    return ResultsGateVerdict(
        surgery_valid=(len(reasons) == 0),
        reasons=tuple(reasons),
        max_observed_penetration_m=max_pen,
        max_observed_linear_vel_mps=max_lin,
        max_observed_angular_vel_radps=max_ang,
        max_observed_impulse_ns=max_imp,
        first_violation_tick=first_bad_tick,
    )


__all__ = [
    "SEAM_VOCAB",
    "SEAM_VOCAB_SET",
    "CouProfile",
    "COU_PROFILES",
    "validate_seam_name",
    "validate_cou_profile",
    "SeamSpec",
    "TaskPirtContract",
    "CapabilityGateResult",
    "CapabilityGate",
    "run_capability_gate",
    "ResultsGateVerdict",
    "ResultsGate",
    "check_surgery_results",
]
