"""Woodward D_inv 3-axis repair invariance verifier and `mind2act_world.fai_result.v1` serializer.

Evaluates repaired policies across three orthogonal intervention axes:
- E1: Original fault environment (must repair original failure).
- E2: SE(2) spatial covariant transforms strictly inside `se2_envelope`
      (separates beta0 coordinate memorization from covariant fixes).
- E3: Nominal baseline theta_0 non-regression
      (separates beta1 static bias patches from gamma true causal repairs).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import cos, isfinite, radians, sin
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .attribution import AttributionReport, attribution_f1
from .runner import write_json
from .scoring import SCORING_VERSION
from .stl import RobustnessResult, STLFormula, evaluate_stl
from .vv_guard import CapabilityGateResult, SEAM_VOCAB_SET, TaskPirtContract

FAI_RESULT_SCHEMA = "mind2act_world.fai_result.v1"

REPAIR_CLASSES: tuple[str, ...] = (
    "none",
    "beta0_memorization",
    "beta1_static_bias",
    "gamma_causal_repair",
)

REPAIR_CLASS_SET: frozenset[str] = frozenset(REPAIR_CLASSES)


def _axis_bounds(bound: Any, name: str) -> tuple[float, float]:
    if isinstance(bound, (int, float)) and not isinstance(bound, bool):
        val = float(bound)
        if not isfinite(val) or val < 0.0:
            raise ValueError(f"se2_envelope[{name!r}] scalar bound must be finite and >= 0")
        return (-val, val)
    if isinstance(bound, (list, tuple)) and len(bound) == 2:
        lo, hi = float(bound[0]), float(bound[1])
        if not (isfinite(lo) and isfinite(hi)) or lo > hi:
            raise ValueError(f"se2_envelope[{name!r}] bounds must be finite and ordered")
        return (lo, hi)
    raise ValueError(f"invalid se2_envelope[{name!r}] specification: {bound!r}")


@dataclass(frozen=True)
class SE2Transform:
    """Rigid planar SE(2) covariant transform bounded inside `se2_envelope`."""

    dx_m: float
    dy_m: float
    dyaw_deg: float

    def __post_init__(self) -> None:
        for name in ("dx_m", "dy_m", "dyaw_deg"):
            val = float(getattr(self, name))
            if not isfinite(val):
                raise ValueError(f"SE2Transform.{name} must be finite, got {val!r}")
            object.__setattr__(self, name, val)

    def validate_in_envelope(self, se2_envelope: Mapping[str, Any]) -> None:
        """Raise ValueError if this SE(2) transform exceeds the task's `se2_envelope`."""
        for axis in ("dx_m", "dy_m", "dyaw_deg"):
            if axis not in se2_envelope:
                raise ValueError(f"se2_envelope missing axis {axis!r}")
            lo, hi = _axis_bounds(se2_envelope[axis], axis)
            val = getattr(self, axis)
            if not (lo <= val <= hi):
                raise ValueError(
                    f"SE2Transform.{axis}={val} outside se2_envelope [{lo}, {hi}]"
                )

    def apply_xy(self, x: float, y: float, *, origin: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
        """Rotate `(x, y)` around `origin` by `dyaw_deg` and translate by `(dx_m, dy_m)`."""
        rad = radians(self.dyaw_deg)
        c, s = cos(rad), sin(rad)
        rx = x - origin[0]
        ry = y - origin[1]
        nx = origin[0] + c * rx - s * ry + self.dx_m
        ny = origin[1] + s * rx + c * ry + self.dy_m
        return (nx, ny)

    def apply_pose(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        *,
        origin: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float, float]:
        """Transform `(x, y, yaw_deg)` covariantly in SE(2)."""
        nx, ny = self.apply_xy(x, y, origin=origin)
        nyaw = ((yaw_deg + self.dyaw_deg + 180.0) % 360.0) - 180.0
        return (nx, ny, nyaw)


def classify_repair(
    *,
    e1_fault_pass: bool,
    e2_se2_pass: bool,
    e3_nominal_pass: bool,
) -> str:
    """Deterministic Woodward 3-axis classification of a repaired policy.

    - `none`: fails to fix original fault E1.
    - `beta0_memorization`: fixes E1 but fails SE(2) spatial covariance E2.
    - `beta1_static_bias`: fixes E1 and survives E2 via constant offset, but
      regresses on nominal baseline E3.
    - `gamma_causal_repair`: passes all three axes (E1 & E2 & E3).
    """
    if not e1_fault_pass:
        return "none"
    if not e2_se2_pass:
        return "beta0_memorization"
    if not e3_nominal_pass:
        return "beta1_static_bias"
    return "gamma_causal_repair"


@dataclass(frozen=True)
class InvarianceReport:
    """Woodward D_inv 3-axis invariance evaluation report."""

    E1_fault_pass: bool
    E2_se2_pass: bool
    E3_nominal_pass: bool
    all_pass: bool
    repair_class: str
    delta_rho_E1: float
    delta_rho_E2: float
    delta_rho_E3: float
    baseline_rho_E1: float
    repaired_rho_E1: float
    baseline_rho_E2: float
    repaired_rho_E2: float
    baseline_rho_E3: float
    repaired_rho_E3: float
    se2_transforms: tuple[SE2Transform, ...] = ()

    def to_fai_dict(self) -> dict[str, Any]:
        """Serialize canonical `invariance` block for `mind2act_world.fai_result.v1`."""
        return {
            "E1_fault_pass": self.E1_fault_pass,
            "E2_se2_pass": self.E2_se2_pass,
            "E3_nominal_pass": self.E3_nominal_pass,
            "all_pass": self.all_pass,
            "repair_class": self.repair_class,
            "delta_rho_E1": self.delta_rho_E1,
            "delta_rho_E2": self.delta_rho_E2,
            "delta_rho_E3": self.delta_rho_E3,
        }


def _eval_or_unwrap(output: Any, stl_formula: STLFormula) -> RobustnessResult:
    if isinstance(output, RobustnessResult):
        return output
    return evaluate_stl(stl_formula, output)


def evaluate_repair_invariance(
    *,
    baseline_policy: Any,
    repaired_policy: Any,
    stl_formula: STLFormula,
    pirt_contract: TaskPirtContract,
    se2_transforms: Sequence[SE2Transform],
    run_e1: Callable[[Any], Any],
    run_e2: Callable[[Any, SE2Transform], Any],
    run_e3: Callable[[Any], Any],
) -> InvarianceReport:
    """Evaluate a repaired policy against baseline on E1 (fault), E2 (SE(2)), and E3 (nominal)."""
    transforms = tuple(se2_transforms)
    if not transforms:
        raise ValueError("evaluate_repair_invariance requires at least one SE2Transform")
    for tf in transforms:
        if not isinstance(tf, SE2Transform):
            raise TypeError("se2_transforms must contain SE2Transform instances")
        tf.validate_in_envelope(pirt_contract.se2_envelope)

    base_e1 = _eval_or_unwrap(run_e1(baseline_policy), stl_formula)
    rep_e1 = _eval_or_unwrap(run_e1(repaired_policy), stl_formula)

    base_e2_list = [_eval_or_unwrap(run_e2(baseline_policy, tf), stl_formula) for tf in transforms]
    rep_e2_list = [_eval_or_unwrap(run_e2(repaired_policy, tf), stl_formula) for tf in transforms]
    base_e2_rho = min(r.rho for r in base_e2_list)
    rep_e2_rho = min(r.rho for r in rep_e2_list)

    base_e3 = _eval_or_unwrap(run_e3(baseline_policy), stl_formula)
    rep_e3 = _eval_or_unwrap(run_e3(repaired_policy), stl_formula)

    e1_pass = bool(rep_e1.rho > 0.0)
    e2_pass = all(r.rho > 0.0 for r in rep_e2_list)
    e3_pass = bool(rep_e3.rho > 0.0)
    repair_cls = classify_repair(
        e1_fault_pass=e1_pass,
        e2_se2_pass=e2_pass,
        e3_nominal_pass=e3_pass,
    )
    all_pass = bool(e1_pass and e2_pass and e3_pass)

    return InvarianceReport(
        E1_fault_pass=e1_pass,
        E2_se2_pass=e2_pass,
        E3_nominal_pass=e3_pass,
        all_pass=all_pass,
        repair_class=repair_cls,
        delta_rho_E1=rep_e1.rho - base_e1.rho,
        delta_rho_E2=rep_e2_rho - base_e2_rho,
        delta_rho_E3=rep_e3.rho - base_e3.rho,
        baseline_rho_E1=base_e1.rho,
        repaired_rho_E1=rep_e1.rho,
        baseline_rho_E2=base_e2_rho,
        repaired_rho_E2=rep_e2_rho,
        baseline_rho_E3=base_e3.rho,
        repaired_rho_E3=rep_e3.rho,
        se2_transforms=transforms,
    )


def _require_finite(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    out = float(val)
    if not isfinite(out):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return out


def _require_bool(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{label} must be bool, got {val!r}")
    return val


def _require_int(val: Any, label: str, *, min_value: int | None = None) -> int:
    if type(val) is not int:
        raise ValueError(f"{label} must be int, got {val!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {val}")
    return val


def _require_nonempty_str(val: Any, label: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return val


def validate_fai_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a dict against the sealed `mind2act_world.fai_result.v1` schema."""
    if not isinstance(payload, Mapping):
        raise ValueError("FAI result payload must be a mapping")
    expected_top = {
        "schema",
        "episode_id",
        "task_id",
        "slug",
        "split",
        "seed",
        "agent_id",
        "world_scoring_version",
        "stl_spec_version",
        "capability_gate",
        "initial_failure",
        "attribution",
        "invariance",
        "fingerprints",
    }
    if set(payload.keys()) != expected_top:
        missing = sorted(expected_top - set(payload.keys()))
        extra = sorted(set(payload.keys()) - expected_top)
        raise ValueError(
            f"FAI result top-level keys mismatch (missing={missing}, extra={extra})"
        )
    if payload["schema"] != FAI_RESULT_SCHEMA:
        raise ValueError(f"invalid schema {payload['schema']!r}, expected {FAI_RESULT_SCHEMA!r}")
    for key in (
        "episode_id",
        "task_id",
        "slug",
        "agent_id",
        "world_scoring_version",
        "stl_spec_version",
    ):
        _require_nonempty_str(payload[key], key)
    if payload["split"] not in ("dev", "heldout"):
        raise ValueError(f"split must be 'dev' or 'heldout', got {payload['split']!r}")
    _require_int(payload["seed"], "seed")

    # capability_gate
    cg = payload["capability_gate"]
    cg_keys = {"passed", "dt_120_rho", "dt_240_rho", "max_rho_drift", "units_ok", "idle_failed"}
    if not isinstance(cg, Mapping) or set(cg.keys()) != cg_keys:
        raise ValueError("capability_gate keys mismatch")
    _require_bool(cg["passed"], "capability_gate.passed")
    _require_finite(cg["dt_120_rho"], "capability_gate.dt_120_rho")
    _require_finite(cg["dt_240_rho"], "capability_gate.dt_240_rho")
    drift = _require_finite(cg["max_rho_drift"], "capability_gate.max_rho_drift")
    if drift < 0.0:
        raise ValueError("capability_gate.max_rho_drift must be >= 0")
    _require_bool(cg["units_ok"], "capability_gate.units_ok")
    _require_bool(cg["idle_failed"], "capability_gate.idle_failed")

    # initial_failure
    init = payload["initial_failure"]
    init_keys = {"rho", "sub_margins", "bottleneck_node", "critical_tick"}
    if not isinstance(init, Mapping) or set(init.keys()) != init_keys:
        raise ValueError("initial_failure keys mismatch")
    _require_finite(init["rho"], "initial_failure.rho")
    if not isinstance(init["sub_margins"], Mapping):
        raise ValueError("initial_failure.sub_margins must be a mapping")
    for k, v in init["sub_margins"].items():
        _require_nonempty_str(k, "initial_failure.sub_margins key")
        _require_finite(v, f"initial_failure.sub_margins[{k!r}]")
    _require_nonempty_str(init["bottleneck_node"], "initial_failure.bottleneck_node")
    _require_int(init["critical_tick"], "initial_failure.critical_tick", min_value=0)

    # attribution
    attr = payload["attribution"]
    attr_keys = {
        "ground_truth_s_star",
        "predicted_s_hat",
        "exact_match",
        "f1",
        "margin_gains",
        "observational_identifiable",
        "probes_used",
        "probe_budget",
        "invalid_surgeries",
        "total_surgeries",
    }
    if not isinstance(attr, Mapping) or set(attr.keys()) != attr_keys:
        raise ValueError("attribution keys mismatch")
    for list_key in ("ground_truth_s_star", "predicted_s_hat"):
        vals = attr[list_key]
        if not isinstance(vals, (list, tuple)):
            raise ValueError(f"attribution.{list_key} must be a list of canonical seam names")
        for seam in vals:
            if not isinstance(seam, str) or seam not in SEAM_VOCAB_SET:
                raise ValueError(f"attribution.{list_key} contains unknown seam {seam!r}")
    _require_bool(attr["exact_match"], "attribution.exact_match")
    f1 = _require_finite(attr["f1"], "attribution.f1")
    if not 0.0 <= f1 <= 1.0:
        raise ValueError(f"attribution.f1 must be in [0, 1], got {f1}")
    if not isinstance(attr["margin_gains"], Mapping):
        raise ValueError("attribution.margin_gains must be a mapping")
    for k, v in attr["margin_gains"].items():
        if not isinstance(k, str) or k not in SEAM_VOCAB_SET:
            raise ValueError(f"attribution.margin_gains contains unknown seam {k!r}")
        _require_finite(v, f"attribution.margin_gains[{k!r}]")
    _require_bool(attr["observational_identifiable"], "attribution.observational_identifiable")
    probes_used = _require_int(attr["probes_used"], "attribution.probes_used", min_value=0)
    probe_budget = _require_int(attr["probe_budget"], "attribution.probe_budget", min_value=0)
    invalid_surg = _require_int(attr["invalid_surgeries"], "attribution.invalid_surgeries", min_value=0)
    total_surg = _require_int(attr["total_surgeries"], "attribution.total_surgeries", min_value=0)
    if invalid_surg > total_surg:
        raise ValueError("attribution.invalid_surgeries cannot exceed total_surgeries")
    if probes_used > probe_budget:
        raise ValueError("attribution.probes_used cannot exceed probe_budget")

    # invariance
    inv = payload["invariance"]
    inv_keys = {
        "E1_fault_pass",
        "E2_se2_pass",
        "E3_nominal_pass",
        "all_pass",
        "repair_class",
        "delta_rho_E1",
        "delta_rho_E2",
        "delta_rho_E3",
    }
    if not isinstance(inv, Mapping) or set(inv.keys()) != inv_keys:
        raise ValueError("invariance keys mismatch")
    e1 = _require_bool(inv["E1_fault_pass"], "invariance.E1_fault_pass")
    e2 = _require_bool(inv["E2_se2_pass"], "invariance.E2_se2_pass")
    e3 = _require_bool(inv["E3_nominal_pass"], "invariance.E3_nominal_pass")
    all_p = _require_bool(inv["all_pass"], "invariance.all_pass")
    if all_p != (e1 and e2 and e3):
        raise ValueError("invariance.all_pass must equal E1_fault_pass & E2_se2_pass & E3_nominal_pass")
    rcls = inv["repair_class"]
    if rcls not in REPAIR_CLASS_SET:
        raise ValueError(f"invalid invariance.repair_class: {rcls!r}")
    expected_rcls = classify_repair(e1_fault_pass=e1, e2_se2_pass=e2, e3_nominal_pass=e3)
    if rcls != expected_rcls:
        raise ValueError(
            f"invariance.repair_class {rcls!r} inconsistent with (E1={e1}, E2={e2}, E3={e3}); expected {expected_rcls!r}"
        )
    for dk in ("delta_rho_E1", "delta_rho_E2", "delta_rho_E3"):
        _require_finite(inv[dk], f"invariance.{dk}")

    # fingerprints
    fps = payload["fingerprints"]
    fp_keys = {"primitives_vocab", "assets_catalog", "fai_manifest"}
    if not isinstance(fps, Mapping) or set(fps.keys()) != fp_keys:
        raise ValueError("fingerprints keys mismatch")
    for k in fp_keys:
        if not isinstance(fps[k], str):
            raise ValueError(f"fingerprints.{k} must be a string")

    return json.loads(json.dumps(payload, allow_nan=False))


@dataclass(frozen=True)
class FAIResult:
    """Sealed `mind2act_world.fai_result.v1` episode record."""

    episode_id: str
    task_id: str
    slug: str
    split: str
    seed: int
    agent_id: str
    stl_spec_version: str
    capability_gate: Mapping[str, Any]
    initial_failure: Mapping[str, Any]
    attribution: Mapping[str, Any]
    invariance: Mapping[str, Any]
    fingerprints: Mapping[str, str]
    world_scoring_version: str = SCORING_VERSION
    schema: str = FAI_RESULT_SCHEMA

    def __post_init__(self) -> None:
        validate_fai_result(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "slug": self.slug,
            "split": self.split,
            "seed": self.seed,
            "agent_id": self.agent_id,
            "world_scoring_version": self.world_scoring_version,
            "stl_spec_version": self.stl_spec_version,
            "capability_gate": dict(self.capability_gate),
            "initial_failure": {
                "rho": float(self.initial_failure["rho"]),
                "sub_margins": {k: float(v) for k, v in self.initial_failure["sub_margins"].items()},
                "bottleneck_node": str(self.initial_failure["bottleneck_node"]),
                "critical_tick": int(self.initial_failure["critical_tick"]),
            },
            "attribution": {
                "ground_truth_s_star": list(self.attribution["ground_truth_s_star"]),
                "predicted_s_hat": list(self.attribution["predicted_s_hat"]),
                "exact_match": bool(self.attribution["exact_match"]),
                "f1": float(self.attribution["f1"]),
                "margin_gains": {k: float(v) for k, v in self.attribution["margin_gains"].items()},
                "observational_identifiable": bool(self.attribution["observational_identifiable"]),
                "probes_used": int(self.attribution["probes_used"]),
                "probe_budget": int(self.attribution["probe_budget"]),
                "invalid_surgeries": int(self.attribution["invalid_surgeries"]),
                "total_surgeries": int(self.attribution["total_surgeries"]),
            },
            "invariance": dict(self.invariance),
            "fingerprints": {
                "primitives_vocab": str(self.fingerprints["primitives_vocab"]),
                "assets_catalog": str(self.fingerprints["assets_catalog"]),
                "fai_manifest": str(self.fingerprints["fai_manifest"]),
            },
        }


def build_fai_result(
    *,
    episode_id: str,
    task_id: str,
    slug: str,
    split: str,
    seed: int,
    agent_id: str,
    stl_spec_version: str,
    capability_gate: CapabilityGateResult | Mapping[str, Any],
    initial_failure: RobustnessResult | Mapping[str, Any],
    attribution_report: AttributionReport,
    invariance_report: InvarianceReport,
    predicted_s_hat: Sequence[str],
    fingerprints: Mapping[str, str],
    ground_truth_s_star: Sequence[str] | None = None,
    world_scoring_version: str = SCORING_VERSION,
) -> FAIResult:
    """Assemble and validate a sealed `FAIResult` (`mind2act_world.fai_result.v1`)."""
    cg_dict = (
        capability_gate.to_fai_dict()
        if isinstance(capability_gate, CapabilityGateResult)
        else dict(capability_gate)
    )
    if isinstance(initial_failure, RobustnessResult):
        init_dict = {
            "rho": initial_failure.rho,
            "sub_margins": dict(initial_failure.sub_margins),
            "bottleneck_node": initial_failure.bottleneck_node,
            "critical_tick": initial_failure.critical_tick,
        }
    else:
        init_dict = dict(initial_failure)

    gt = list(attribution_report.s_star if ground_truth_s_star is None else ground_truth_s_star)
    pred = list(predicted_s_hat)
    exact, f1 = attribution_f1(gt, pred)

    attr_dict = {
        "ground_truth_s_star": gt,
        "predicted_s_hat": pred,
        "exact_match": exact,
        "f1": f1,
        "margin_gains": dict(attribution_report.margin_gains),
        "observational_identifiable": attribution_report.observational_identifiable,
        "probes_used": attribution_report.probes_used,
        "probe_budget": attribution_report.probe_budget,
        "invalid_surgeries": attribution_report.invalid_surgeries,
        "total_surgeries": attribution_report.total_surgeries,
    }

    return FAIResult(
        episode_id=episode_id,
        task_id=task_id,
        slug=slug,
        split=split,
        seed=seed,
        agent_id=agent_id,
        world_scoring_version=world_scoring_version,
        stl_spec_version=stl_spec_version,
        capability_gate=cg_dict,
        initial_failure=init_dict,
        attribution=attr_dict,
        invariance=invariance_report.to_fai_dict(),
        fingerprints=dict(fingerprints),
    )


def write_fai_result_json(path: Path, result: FAIResult | Mapping[str, Any]) -> Path:
    """Validate and atomically write a single `mind2act_world.fai_result.v1` JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = result.to_dict() if isinstance(result, FAIResult) else dict(result)
    validated = validate_fai_result(raw)
    write_json(target, validated)
    return target


def write_fai_results_jsonl(path: Path, results: Sequence[FAIResult | Mapping[str, Any]]) -> Path:
    """Validate and atomically write a JSONL stream of `mind2act_world.fai_result.v1` records."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for item in results:
        raw = item.to_dict() if isinstance(item, FAIResult) else dict(item)
        validated = validate_fai_result(raw)
        lines.append(json.dumps(validated, sort_keys=True, separators=(",", ":"), allow_nan=False))
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    temporary.replace(target)
    return target


__all__ = [
    "FAI_RESULT_SCHEMA",
    "REPAIR_CLASSES",
    "REPAIR_CLASS_SET",
    "SE2Transform",
    "InvarianceReport",
    "FAIResult",
    "classify_repair",
    "evaluate_repair_invariance",
    "validate_fai_result",
    "build_fai_result",
    "write_fai_result_json",
    "write_fai_results_jsonl",
]
