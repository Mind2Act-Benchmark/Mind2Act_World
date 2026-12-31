"""Donze & Maler (2010) quantitative Signal Temporal Logic (STL) robustness semantics.

Pure-CPU, finite-trace discrete-time STL evaluator with full sub-margin
attribution and Soundness parity verification (`rho > 0 <=> bool_success`).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Mapping, Sequence

_BOUNDARY_EPS = 1e-12


def _ensure_finite(value: float, label: str) -> float:
    out = float(value)
    if not isfinite(out):
        raise ValueError(f"nonfinite STL value in {label}: {value!r}")
    return out


def _ensure_positive_scale(scale: float) -> float:
    out = float(scale)
    if not isfinite(out) or out <= 0.0:
        raise ValueError(f"STL scale must be positive and finite, got {scale!r}")
    return out


def margin_le(value: float, upper: float, *, scale: float = 1.0, inclusive: bool = True) -> float:
    """Signed margin for `value <= upper` (or strict `<` when inclusive=False).

    Strictly positive iff the comparison holds, preserving exact IEEE-754 parity
    even when `value == upper`.
    """
    v = _ensure_finite(value, "margin_le.value")
    u = _ensure_finite(upper, "margin_le.upper")
    s = _ensure_positive_scale(scale)
    if v == u:
        return _BOUNDARY_EPS if inclusive else -_BOUNDARY_EPS
    return (u - v) / s


def margin_lt(value: float, upper: float, *, scale: float = 1.0) -> float:
    """Signed margin for strict `value < upper` (`> 0` iff `value < upper`)."""
    return margin_le(value, upper, scale=scale, inclusive=False)


def margin_ge(value: float, lower: float, *, scale: float = 1.0, inclusive: bool = True) -> float:
    """Signed margin for `value >= lower` (or strict `>` when inclusive=False)."""
    v = _ensure_finite(value, "margin_ge.value")
    lo = _ensure_finite(lower, "margin_ge.lower")
    s = _ensure_positive_scale(scale)
    if v == lo:
        return _BOUNDARY_EPS if inclusive else -_BOUNDARY_EPS
    return (v - lo) / s


def margin_gt(value: float, lower: float, *, scale: float = 1.0) -> float:
    """Signed margin for strict `value > lower` (`> 0` iff `value > lower`)."""
    return margin_ge(value, lower, scale=scale, inclusive=False)


def margin_band(
    value: float,
    lower: float,
    upper: float,
    *,
    scale: float | None = None,
    inclusive: bool = True,
) -> float:
    """Signed margin for `lower <= value <= upper`."""
    v = _ensure_finite(value, "margin_band.value")
    lo = _ensure_finite(lower, "margin_band.lower")
    hi = _ensure_finite(upper, "margin_band.upper")
    if lo > hi:
        raise ValueError(f"ordered band bounds required, got ({lo}, {hi})")
    s = _ensure_positive_scale(scale if scale is not None else max((hi - lo) / 2.0, 1e-12))
    return min(
        margin_ge(v, lo, scale=s, inclusive=inclusive),
        margin_le(v, hi, scale=s, inclusive=inclusive),
    )


def margin_bool(flag: bool, *, magnitude: float = 1.0) -> float:
    """Signed margin for a boolean predicate (`+magnitude` if True else `-magnitude`)."""
    m = _ensure_positive_scale(magnitude)
    return m if bool(flag) else -m


class STLFormula:
    """Base class for all STL abstract syntax tree nodes."""

    name: str | None


@dataclass(frozen=True)
class Atom(STLFormula):
    """Atomic predicate evaluating a real-valued signed signal on each frame."""

    name: str
    fn: Callable[[Any], float]
    scale: float = 1.0
    hidden: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Atom requires a non-empty name")
        if not callable(self.fn):
            raise TypeError("Atom.fn must be callable")
        _ensure_positive_scale(self.scale)


@dataclass(frozen=True)
class Not(STLFormula):
    """Quantitative negation: rho(Not(phi), t) = -rho(phi, t)."""

    child: STLFormula
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.child, STLFormula):
            raise TypeError("Not.child must be an STLFormula")


@dataclass(frozen=True)
class And(STLFormula):
    """Quantitative conjunction: min over children."""

    children: tuple[STLFormula, ...]
    name: str | None = None

    def __init__(self, *children: STLFormula, name: str | None = None) -> None:
        if not children:
            raise ValueError("And requires at least one child formula")
        if any(not isinstance(child, STLFormula) for child in children):
            raise TypeError("all And children must be STLFormula instances")
        object.__setattr__(self, "children", tuple(children))
        object.__setattr__(self, "name", name)


@dataclass(frozen=True)
class Or(STLFormula):
    """Quantitative disjunction: max over children."""

    children: tuple[STLFormula, ...]
    name: str | None = None

    def __init__(self, *children: STLFormula, name: str | None = None) -> None:
        if not children:
            raise ValueError("Or requires at least one child formula")
        if any(not isinstance(child, STLFormula) for child in children):
            raise TypeError("all Or children must be STLFormula instances")
        object.__setattr__(self, "children", tuple(children))
        object.__setattr__(self, "name", name)


@dataclass(frozen=True)
class Always(STLFormula):
    """Quantitative Globally operator: inf_{t' in [t+start, t+end]} rho(child, t')."""

    child: STLFormula
    start: int = 0
    end: int | None = None
    name: str | None = None
    require_full_horizon: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.child, STLFormula):
            raise TypeError("Always.child must be an STLFormula")
        if type(self.start) is not int or self.start < 0:
            raise ValueError("Always.start must be a non-negative integer")
        if self.end is not None and (type(self.end) is not int or self.end < self.start):
            raise ValueError("Always.end must be None or an integer >= start")


@dataclass(frozen=True)
class Eventually(STLFormula):
    """Quantitative Finally operator: sup_{t' in [t+start, t+end]} rho(child, t')."""

    child: STLFormula
    start: int = 0
    end: int | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.child, STLFormula):
            raise TypeError("Eventually.child must be an STLFormula")
        if type(self.start) is not int or self.start < 0:
            raise ValueError("Eventually.start must be a non-negative integer")
        if self.end is not None and (type(self.end) is not int or self.end < self.start):
            raise ValueError("Eventually.end must be None or an integer >= start")


@dataclass(frozen=True)
class Until(STLFormula):
    """Quantitative discrete-time Until operator: left U_[start, end] right."""

    left: STLFormula
    right: STLFormula
    start: int = 0
    end: int | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.left, STLFormula) or not isinstance(self.right, STLFormula):
            raise TypeError("Until operands must be STLFormula instances")
        if type(self.start) is not int or self.start < 0:
            raise ValueError("Until.start must be a non-negative integer")
        if self.end is not None and (type(self.end) is not int or self.end < self.start):
            raise ValueError("Until.end must be None or an integer >= start")


@dataclass(frozen=True)
class RobustnessResult:
    """Quantitative STL evaluation result with bottleneck diagnostics."""

    rho: float
    sub_margins: dict[str, float]
    bottleneck_node: str
    critical_tick: int
    satisfied: bool
    per_tick_rho: tuple[float, ...]


@dataclass(frozen=True)
class SoundnessReport:
    """Result of checking strict STL soundness (`rho > 0 <=> bool_success`)."""

    sound: bool
    total: int
    matches: int
    false_positives: int
    false_negatives: int
    mismatches: tuple[dict[str, Any], ...]
    results: tuple[RobustnessResult, ...]


@dataclass(frozen=True)
class _EvalTrace:
    """Internal per-tick evaluation table for a single STL node."""

    node: STLFormula
    rhos: tuple[float, ...]
    bottlenecks: tuple[str, ...]
    critical_ticks: tuple[int, ...]
    valid_horizon: tuple[bool, ...]
    children: tuple[_EvalTrace, ...] = ()
    witness_ticks: tuple[int | None, ...] = ()
    left_witness_ticks: tuple[int | None, ...] = ()


def _formula_label(formula: STLFormula) -> str:
    if formula.name:
        return formula.name
    if isinstance(formula, Atom):
        return formula.name
    if isinstance(formula, Not):
        return f"not({_formula_label(formula.child)})"
    if isinstance(formula, And):
        return "and(" + ",".join(_formula_label(c) for c in formula.children) + ")"
    if isinstance(formula, Or):
        return "or(" + ",".join(_formula_label(c) for c in formula.children) + ")"
    if isinstance(formula, Always):
        return f"G({_formula_label(formula.child)})"
    if isinstance(formula, Eventually):
        return f"F({_formula_label(formula.child)})"
    if isinstance(formula, Until):
        return f"U({_formula_label(formula.left)},{_formula_label(formula.right)})"
    return type(formula).__name__


def _eval_node(node: STLFormula, trace: Sequence[Any]) -> _EvalTrace:
    n = len(trace)

    if isinstance(node, Atom):
        rhos: list[float] = []
        for idx, frame in enumerate(trace):
            raw = _ensure_finite(node.fn(frame), f"Atom({node.name})@{idx}")
            rhos.append(raw / node.scale)
        return _EvalTrace(
            node=node,
            rhos=tuple(rhos),
            bottlenecks=(node.name,) * n,
            critical_ticks=tuple(range(n)),
            valid_horizon=(True,) * n,
        )

    if isinstance(node, Not):
        child = _eval_node(node.child, trace)
        rhos = tuple(-v for v in child.rhos)
        if node.name:
            bottlenecks = (node.name,) * n
        else:
            bottlenecks = tuple(f"not({b})" for b in child.bottlenecks)
        return _EvalTrace(
            node=node,
            rhos=rhos,
            bottlenecks=bottlenecks,
            critical_ticks=child.critical_ticks,
            valid_horizon=child.valid_horizon,
            children=(child,),
        )

    if isinstance(node, And):
        child_traces = tuple(_eval_node(c, trace) for c in node.children)
        rhos_list: list[float] = []
        bns: list[str] = []
        cticks: list[int] = []
        valids: list[bool] = []
        for k in range(n):
            # Incomplete horizon on any conjunct invalidates the conjunction at tick k.
            all_valid = all(ct.valid_horizon[k] for ct in child_traces)
            best_idx = 0
            best_val = child_traces[0].rhos[k]
            for idx in range(1, len(child_traces)):
                cand = child_traces[idx].rhos[k]
                # Prefer an invalid horizon over a valid one if invalid makes it fail,
                # otherwise standard strict minimum.
                if (not child_traces[idx].valid_horizon[k] and child_traces[best_idx].valid_horizon[k]) or (
                    child_traces[idx].valid_horizon[k] == child_traces[best_idx].valid_horizon[k]
                    and cand < best_val
                ):
                    best_idx = idx
                    best_val = cand
            rhos_list.append(best_val)
            bns.append(child_traces[best_idx].bottlenecks[k])
            cticks.append(child_traces[best_idx].critical_ticks[k])
            valids.append(all_valid)
        return _EvalTrace(
            node=node,
            rhos=tuple(rhos_list),
            bottlenecks=tuple(bns),
            critical_ticks=tuple(cticks),
            valid_horizon=tuple(valids),
            children=child_traces,
        )

    if isinstance(node, Or):
        child_traces = tuple(_eval_node(c, trace) for c in node.children)
        rhos_list = []
        bns = []
        cticks = []
        valids = []
        for k in range(n):
            any_valid = any(ct.valid_horizon[k] for ct in child_traces)
            best_idx = 0
            for idx in range(1, len(child_traces)):
                cur_valid = child_traces[best_idx].valid_horizon[k]
                cand_valid = child_traces[idx].valid_horizon[k]
                if (cand_valid and not cur_valid) or (
                    cand_valid == cur_valid and child_traces[idx].rhos[k] > child_traces[best_idx].rhos[k]
                ):
                    best_idx = idx
            rhos_list.append(child_traces[best_idx].rhos[k])
            bns.append(child_traces[best_idx].bottlenecks[k])
            cticks.append(child_traces[best_idx].critical_ticks[k])
            valids.append(any_valid)
        return _EvalTrace(
            node=node,
            rhos=tuple(rhos_list),
            bottlenecks=tuple(bns),
            critical_ticks=tuple(cticks),
            valid_horizon=tuple(valids),
            children=child_traces,
        )

    if isinstance(node, Always):
        child = _eval_node(node.child, trace)
        rhos_list = []
        bns = []
        cticks = []
        valids = []
        witnesses: list[int | None] = []
        for k in range(n):
            lo = k + node.start
            requested_hi = (n - 1) if node.end is None else (k + node.end)
            if lo >= n:
                deficit = float(requested_hi - (n - 1)) if node.end is not None else float(lo - (n - 1))
                rhos_list.append(-max(1.0, deficit))
                bns.append(_formula_label(node))
                cticks.append(n - 1)
                valids.append(False)
                witnesses.append(None)
                continue
            if node.end is not None and node.require_full_horizon and requested_hi >= n:
                # Incomplete bounded dwell horizon: cannot satisfy Always_[start, end].
                hi_avail = n - 1
                min_avail = min(child.rhos[j] for j in range(lo, hi_avail + 1))
                deficit_ratio = (requested_hi - (n - 1)) / float(node.end - node.start + 1)
                rhos_list.append(min(min_avail, -max(deficit_ratio, _BOUNDARY_EPS)))
                bns.append(_formula_label(node))
                cticks.append(hi_avail)
                valids.append(False)
                witnesses.append(hi_avail)
                continue
            hi = min(n - 1, requested_hi)
            best_j = lo
            best_val = child.rhos[lo]
            all_valid = child.valid_horizon[lo]
            for j in range(lo + 1, hi + 1):
                if not child.valid_horizon[j]:
                    all_valid = False
                if child.rhos[j] < best_val:
                    best_val = child.rhos[j]
                    best_j = j
            rhos_list.append(best_val)
            bns.append(child.bottlenecks[best_j])
            cticks.append(child.critical_ticks[best_j])
            valids.append(all_valid)
            witnesses.append(best_j)
        return _EvalTrace(
            node=node,
            rhos=tuple(rhos_list),
            bottlenecks=tuple(bns),
            critical_ticks=tuple(cticks),
            valid_horizon=tuple(valids),
            children=(child,),
            witness_ticks=tuple(witnesses),
        )

    if isinstance(node, Eventually):
        child = _eval_node(node.child, trace)
        rhos_list = []
        bns = []
        cticks = []
        valids = []
        witnesses = []
        for k in range(n):
            lo = k + node.start
            hi = (n - 1) if node.end is None else min(n - 1, k + node.end)
            if lo >= n:
                rhos_list.append(-float(lo - (n - 1)))
                bns.append(_formula_label(node))
                cticks.append(n - 1)
                valids.append(False)
                witnesses.append(None)
                continue
            valid_indices = [j for j in range(lo, hi + 1) if child.valid_horizon[j]]
            search_indices = valid_indices if valid_indices else list(range(lo, hi + 1))
            best_j = search_indices[0]
            best_val = child.rhos[best_j]
            for j in search_indices[1:]:
                if child.rhos[j] > best_val:
                    best_val = child.rhos[j]
                    best_j = j
            rhos_list.append(best_val)
            bns.append(child.bottlenecks[best_j])
            cticks.append(child.critical_ticks[best_j])
            valids.append(bool(valid_indices))
            witnesses.append(best_j)
        return _EvalTrace(
            node=node,
            rhos=tuple(rhos_list),
            bottlenecks=tuple(bns),
            critical_ticks=tuple(cticks),
            valid_horizon=tuple(valids),
            children=(child,),
            witness_ticks=tuple(witnesses),
        )

    if isinstance(node, Until):
        left = _eval_node(node.left, trace)
        right = _eval_node(node.right, trace)
        rhos_list = []
        bns = []
        cticks = []
        valids = []
        right_witnesses: list[int | None] = []
        left_witnesses: list[int | None] = []
        for k in range(n):
            lo = k + node.start
            hi = (n - 1) if node.end is None else min(n - 1, k + node.end)
            if lo >= n:
                rhos_list.append(-float(lo - (n - 1)))
                bns.append(_formula_label(node))
                cticks.append(n - 1)
                valids.append(False)
                right_witnesses.append(None)
                left_witnesses.append(None)
                continue
            # Precompute running minimum of left over [k, j - 1]
            best_val = -float("inf")
            best_bn = _formula_label(node)
            best_ct = lo
            best_rw: int | None = lo
            best_lw: int | None = None
            best_r_val = -float("inf")
            any_valid = False

            prefix_left_min = float("inf")
            prefix_left_j: int | None = None
            prefix_left_valid = True
            for j in range(k, lo):
                if not left.valid_horizon[j]:
                    prefix_left_valid = False
                if left.rhos[j] < prefix_left_min:
                    prefix_left_min = left.rhos[j]
                    prefix_left_j = j

            for j in range(lo, hi + 1):
                r_val = right.rhos[j]
                cand_valid = prefix_left_valid and right.valid_horizon[j]
                if prefix_left_j is not None and prefix_left_min < r_val:
                    cand_val = prefix_left_min
                    cand_bn = left.bottlenecks[prefix_left_j]
                    cand_ct = left.critical_ticks[prefix_left_j]
                else:
                    cand_val = r_val
                    cand_bn = right.bottlenecks[j]
                    cand_ct = right.critical_ticks[j]

                better = (
                    (cand_valid and not any_valid)
                    or (cand_valid == any_valid and cand_val > best_val)
                    or (cand_valid == any_valid and cand_val == best_val and r_val > best_r_val)
                )
                if better:
                    best_val = cand_val
                    best_bn = cand_bn
                    best_ct = cand_ct
                    best_rw = j
                    best_lw = prefix_left_j
                    best_r_val = r_val
                    any_valid = cand_valid

                # Extend prefix [k, j] for the next right-witness j + 1
                if not left.valid_horizon[j]:
                    prefix_left_valid = False
                if left.rhos[j] < prefix_left_min:
                    prefix_left_min = left.rhos[j]
                    prefix_left_j = j

            rhos_list.append(best_val)
            bns.append(best_bn)
            cticks.append(best_ct)
            valids.append(any_valid)
            right_witnesses.append(best_rw)
            left_witnesses.append(best_lw)

        return _EvalTrace(
            node=node,
            rhos=tuple(rhos_list),
            bottlenecks=tuple(bns),
            critical_ticks=tuple(cticks),
            valid_horizon=tuple(valids),
            children=(left, right),
            witness_ticks=tuple(right_witnesses),
            left_witness_ticks=tuple(left_witnesses),
        )

    raise TypeError(f"unsupported STL node type: {type(node).__name__}")


def _collect_sub_margins(
    eval_trace: _EvalTrace,
    tick: int,
    sign: float,
    out: dict[str, float],
) -> None:
    """Populate task-aligned sub_margins (higher = better, >0 = satisfied)."""
    node = eval_trace.node
    val = sign * eval_trace.rhos[tick]

    def _record(key: str, value: float) -> None:
        if key in out:
            out[key] = min(out[key], value)
        else:
            out[key] = value

    if isinstance(node, Atom):
        if node.hidden:
            return
        key = node.name if sign > 0 else f"not({node.name})"
        _record(key, val)
        return

    if isinstance(node, Not):
        if node.name:
            key = node.name if sign > 0 else f"not({node.name})"
            _record(key, val)
            # If the Not node itself is explicitly named and its child is a single Atom,
            # avoid double-reporting a confusingly inverted child name.
            if isinstance(node.child, Atom):
                return
        _collect_sub_margins(eval_trace.children[0], tick, -sign, out)
        return

    if node.name:
        key = node.name if sign > 0 else f"not({node.name})"
        _record(key, val)

    if isinstance(node, And):
        for child in eval_trace.children:
            _collect_sub_margins(child, tick, sign, out)
        return

    if isinstance(node, Or):
        # Record all non-hidden branches; if a branch is a hidden guard atom, skip it.
        non_hidden = [
            child
            for child in eval_trace.children
            if not (isinstance(child.node, Atom) and child.node.hidden)
        ]
        for child in non_hidden:
            _collect_sub_margins(child, tick, sign, out)
        return

    if isinstance(node, (Always, Eventually)):
        wt = eval_trace.witness_ticks[tick]
        if wt is not None:
            _collect_sub_margins(eval_trace.children[0], wt, sign, out)
        return

    if isinstance(node, Until):
        left, right = eval_trace.children
        lw = eval_trace.left_witness_ticks[tick]
        rw = eval_trace.witness_ticks[tick]
        if lw is not None:
            _collect_sub_margins(left, lw, sign, out)
        if rw is not None:
            _collect_sub_margins(right, rw, sign, out)


def evaluate_stl(formula: STLFormula, trace: Sequence[Any], t: int = 0) -> RobustnessResult:
    """Evaluate an STL formula over `trace` starting at discrete tick `t`."""
    if not isinstance(formula, STLFormula):
        raise TypeError("formula must be an STLFormula")
    if len(trace) == 0:
        raise ValueError("STL evaluation requires a non-empty trace")
    if type(t) is not int or not 0 <= t < len(trace):
        raise ValueError(f"evaluation tick t={t!r} out of range [0, {len(trace) - 1}]")

    evaluated = _eval_node(formula, trace)
    sub_margins: dict[str, float] = {}
    _collect_sub_margins(evaluated, t, 1.0, sub_margins)
    rho = evaluated.rhos[t]
    return RobustnessResult(
        rho=rho,
        sub_margins=sub_margins,
        bottleneck_node=evaluated.bottlenecks[t],
        critical_tick=evaluated.critical_ticks[t],
        satisfied=bool(rho > 0.0),
        per_tick_rho=evaluated.rhos,
    )


def verify_stl_soundness(
    formula: STLFormula,
    traces: Sequence[Sequence[Any]],
    boolean_outcomes: Sequence[bool],
    *,
    t: int = 0,
) -> SoundnessReport:
    """Verify strict STL soundness (`rho > 0 <=> bool_success`) across traces."""
    if len(traces) != len(boolean_outcomes):
        raise ValueError(
            f"traces ({len(traces)}) and boolean_outcomes ({len(boolean_outcomes)}) length mismatch"
        )
    results: list[RobustnessResult] = []
    mismatches: list[dict[str, Any]] = []
    fp = 0
    fn = 0
    for idx, (trace, expected) in enumerate(zip(traces, boolean_outcomes)):
        if type(expected) is not bool:
            raise TypeError(f"boolean_outcomes[{idx}] must be bool, got {type(expected).__name__}")
        res = evaluate_stl(formula, trace, t=t)
        results.append(res)
        predicted = res.rho > 0.0
        if predicted and not expected:
            fp += 1
            mismatches.append(
                {
                    "index": idx,
                    "kind": "false_positive",
                    "rho": res.rho,
                    "expected": expected,
                    "bottleneck_node": res.bottleneck_node,
                    "critical_tick": res.critical_tick,
                }
            )
        elif not predicted and expected:
            fn += 1
            mismatches.append(
                {
                    "index": idx,
                    "kind": "false_negative",
                    "rho": res.rho,
                    "expected": expected,
                    "bottleneck_node": res.bottleneck_node,
                    "critical_tick": res.critical_tick,
                }
            )
    total = len(traces)
    return SoundnessReport(
        sound=(fp == 0 and fn == 0),
        total=total,
        matches=total - fp - fn,
        false_positives=fp,
        false_negatives=fn,
        mismatches=tuple(mismatches),
        results=tuple(results),
    )


__all__ = [
    "STLFormula",
    "Atom",
    "Not",
    "And",
    "Or",
    "Always",
    "Eventually",
    "Until",
    "RobustnessResult",
    "SoundnessReport",
    "margin_le",
    "margin_lt",
    "margin_ge",
    "margin_gt",
    "margin_band",
    "margin_bool",
    "evaluate_stl",
    "verify_stl_soundness",
]
