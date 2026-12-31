"""Halpern-Pearl (HP^m, 2015) AC1-AC3 minimal actual-cause attribution solver.

Combines:
- Clean pre-failure bifurcation tick selection (`find_bifurcation_tick`).
- Step 1: O(m) single-seam `do(c_i = nominal)` scan with Track B `ResultsGate`
  filtering and STL `sub_margins` delta detection to crack conjunctive
  double-fault masking.
- Step 2: Increasing subset cardinality search (`k = 1, 2, ...`) over active
  candidates verifying AC1 (factual failure), AC2 (counterfactual flip to
  `rho > 0`, optionally holding actual-value witness `W = w*` for preempted /
  downstream backup faults), and AC3 (subset minimality).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import Any, Mapping, Sequence

from .counterfactual_fork import CounterfactualForker
from .stl import (
    Always,
    And,
    Atom,
    Eventually,
    Not,
    Or,
    RobustnessResult,
    STLFormula,
    Until,
    evaluate_stl,
)
from .vv_guard import ResultsGate, TaskPirtContract


@dataclass(frozen=True)
class AttributionReport:
    """Minimal actual-cause attribution report under HP^m AC1-AC3."""

    s_star: tuple[str, ...]
    all_minimal_causes: tuple[tuple[str, ...], ...]
    margin_gains: dict[str, float]
    observational_identifiable: bool
    invalid_surgeries: int
    total_surgeries: int
    witness_w: dict[str, Any]
    bifurcation_tick: int
    probes_used: int = 0
    probe_budget: int = 0
    ac1_satisfied: bool = True
    active_candidates: tuple[str, ...] = ()
    rejected_seams: dict[str, tuple[str, ...]] = field(default_factory=dict)


def find_bifurcation_tick(
    stl_result: RobustnessResult,
    irreversible_tick: int | None = None,
    *,
    pre_margin_ticks: int = 1,
) -> int:
    """Select a clean pre-failure counterfactual fork tick `t_bif`.

    Anchors at `min(stl_result.critical_tick, irreversible_tick)` (when an
    irreversible failure tick is known) and steps back by `pre_margin_ticks`,
    clamped to `[0, T - 1]`.
    """
    if type(pre_margin_ticks) is not int or pre_margin_ticks < 0:
        raise ValueError("pre_margin_ticks must be a non-negative integer")
    n = len(stl_result.per_tick_rho)
    if n <= 0:
        raise ValueError("stl_result has empty per_tick_rho")
    anchor = max(0, min(stl_result.critical_tick, n - 1))
    if irreversible_tick is not None:
        if type(irreversible_tick) is not int or irreversible_tick < 0:
            raise ValueError("irreversible_tick must be None or a non-negative integer")
        anchor = min(anchor, min(irreversible_tick, n - 1))
    return max(0, anchor - pre_margin_ticks)


def attribution_f1(
    ground_truth_s_star: Sequence[str],
    predicted_s_hat: Sequence[str],
) -> tuple[bool, float]:
    """Compute exact-match boolean and set-level F1 between S* and S_hat."""
    gt = set(ground_truth_s_star)
    pred = set(predicted_s_hat)
    exact = gt == pred
    if not gt and not pred:
        return True, 1.0
    if not gt or not pred:
        return False, 0.0
    tp = len(gt & pred)
    f1 = 2.0 * tp / float(len(gt) + len(pred))
    return exact, f1


def _leaf_sub_margin_keys(formula: STLFormula, sign: float = 1.0) -> set[str]:
    if isinstance(formula, Atom):
        if formula.hidden:
            return set()
        return {formula.name if sign > 0 else f"not({formula.name})"}
    if isinstance(formula, Not):
        if formula.name and isinstance(formula.child, Atom):
            return {formula.name if sign > 0 else f"not({formula.name})"}
        return _leaf_sub_margin_keys(formula.child, -sign)
    if isinstance(formula, (And, Or)):
        out: set[str] = set()
        for c in formula.children:
            out |= _leaf_sub_margin_keys(c, sign)
        return out
    if isinstance(formula, (Always, Eventually)):
        return _leaf_sub_margin_keys(formula.child, sign)
    if isinstance(formula, Until):
        return _leaf_sub_margin_keys(formula.left, sign) | _leaf_sub_margin_keys(formula.right, sign)
    return set()


def _compute_margin_gain(base_stl: RobustnessResult, cf_stl: RobustnessResult) -> float:
    top_delta = cf_stl.rho - base_stl.rho
    failing_keys = [k for k, v in base_stl.sub_margins.items() if v <= 0.0]
    keys = failing_keys if failing_keys else list(base_stl.sub_margins.keys())
    sub_deltas = [
        cf_stl.sub_margins[k] - base_stl.sub_margins[k]
        for k in keys
        if k in cf_stl.sub_margins
    ]
    best_sub = max(sub_deltas) if sub_deltas else 0.0
    return max(top_delta, best_sub)


def solve_actual_cause(
    forker: CounterfactualForker,
    failed_trace: Sequence[Any],
    stl_formula: STLFormula,
    pirt_contract: TaskPirtContract,
    results_gate: ResultsGate | None = None,
    *,
    nominal_overrides: Mapping[str, Any] | None = None,
    irreversible_tick: int | None = None,
    fork_tick: int | None = None,
    margin_delta: float = 1e-6,
    witness_candidates: Mapping[str, Any] | None = None,
    probe_budget: int | None = None,
    max_cause_size: int | None = None,
    horizon: int | None = None,
) -> AttributionReport:
    """Solve for minimal actual causes S* satisfying Halpern-Pearl HP^m AC1-AC3."""
    gate = results_gate if results_gate is not None else ResultsGate(cou_profile=pirt_contract.cou_profile)
    budget = pirt_contract.max_probe_budget if probe_budget is None else probe_budget
    if type(budget) is not int or budget <= 0:
        raise ValueError("probe_budget must be a positive integer")

    base_stl = evaluate_stl(stl_formula, failed_trace)
    t_bif = (
        fork_tick
        if fork_tick is not None
        else find_bifurcation_tick(base_stl, irreversible_tick=irreversible_tick)
    )
    if type(t_bif) is not int or t_bif < 0:
        raise ValueError("fork_tick must be a non-negative integer")

    # AC1: factual failure precondition (`rho <= 0`).
    if base_stl.rho > 0.0:
        return AttributionReport(
            s_star=(),
            all_minimal_causes=(),
            margin_gains={},
            observational_identifiable=True,
            invalid_surgeries=0,
            total_surgeries=0,
            witness_w={},
            bifurcation_tick=t_bif,
            probes_used=0,
            probe_budget=budget,
            ac1_satisfied=False,
            active_candidates=(),
            rejected_seams={},
        )

    nominal: dict[str, Any] = {spec.seam: spec.nominal_value for spec in pirt_contract.seams}
    if nominal_overrides is not None:
        for seam, val in nominal_overrides.items():
            if seam not in nominal:
                raise ValueError(
                    f"nominal_overrides references seam {seam!r} not in TaskPirtContract({pirt_contract.task_id})"
                )
            nominal[seam] = val

    witness_pool = dict(witness_candidates or {})
    seam_order = list(pirt_contract.seam_names)
    eval_horizon = len(failed_trace) if horizon is None else horizon

    total_surgeries = 0
    invalid_surgeries = 0
    margin_gains: dict[str, float] = {}
    rejected_seams: dict[str, tuple[str, ...]] = {}
    single_rho: dict[str, float] = {}
    active: list[str] = []

    def _run_surgery(
        seam_set: tuple[str, ...],
        witness_w: Mapping[str, Any],
    ) -> tuple[bool, RobustnessResult | None]:
        nonlocal total_surgeries, invalid_surgeries
        overrides = {seam: nominal[seam] for seam in seam_set}
        fork_res = forker.fork(
            t_bif,
            overrides,
            witness_overrides=witness_w,
            horizon=eval_horizon,
        )
        total_surgeries += 1
        verdict = gate.check(fork_res.trace)
        if not verdict.surgery_valid:
            invalid_surgeries += 1
            if len(seam_set) == 1 and not witness_w:
                rejected_seams[seam_set[0]] = verdict.reasons
            return False, None
        return True, evaluate_stl(stl_formula, fork_res.trace)

    # Step 1: O(m) single-seam scan with ResultsGate filtering & sub-margin deltas.
    for seam in seam_order:
        if total_surgeries >= budget:
            break
        valid, cf_stl = _run_surgery((seam,), {})
        if not valid or cf_stl is None:
            margin_gains[seam] = 0.0
            continue
        gain = _compute_margin_gain(base_stl, cf_stl)
        margin_gains[seam] = gain
        single_rho[seam] = cf_stl.rho
        if cf_stl.rho > 0.0 or gain > margin_delta:
            active.append(seam)

    # Deterministic priority order: higher margin gain first, then PIRT declaration order.
    order_index = {name: i for i, name in enumerate(seam_order)}
    active.sort(key=lambda s: (-margin_gains.get(s, 0.0), order_index[s]))

    # Step 2: Increasing subset cardinality k = 1, 2, ... verifying AC2 + AC3.
    minimal_causes: list[tuple[str, ...]] = []
    cause_witnesses: dict[tuple[str, ...], dict[str, Any]] = {}

    def _is_superset_of_minimal(candidate_set: set[str]) -> bool:
        return any(set(mc).issubset(candidate_set) for mc in minimal_causes)

    max_k = len(active) if max_cause_size is None else min(max_cause_size, len(active))
    for k in range(1, max_k + 1):
        # 2a) Empty-witness counterfactual check `do(S = nominal)`
        for comb in itertools.combinations(active, k):
            comb_sorted = tuple(sorted(comb))
            if _is_superset_of_minimal(set(comb_sorted)):
                continue
            if k == 1 and comb[0] in single_rho:
                if single_rho[comb[0]] > 0.0:
                    minimal_causes.append(comb_sorted)
                    cause_witnesses[comb_sorted] = {}
                continue
            if total_surgeries >= budget:
                break
            valid, cf_stl = _run_surgery(comb_sorted, {})
            if valid and cf_stl is not None and cf_stl.rho > 0.0:
                minimal_causes.append(comb_sorted)
                cause_witnesses[comb_sorted] = {}

        # 2b) Witness-held counterfactual check `do(S = nominal, W = w*)` (HP2015 preemption)
        if witness_pool:
            for comb in itertools.combinations(active, k):
                comb_sorted = tuple(sorted(comb))
                if comb_sorted in cause_witnesses or _is_superset_of_minimal(set(comb_sorted)):
                    continue
                disjoint_w = [wk for wk in witness_pool if wk not in comb_sorted]
                found_witness = False
                for w_size in range(1, len(disjoint_w) + 1):
                    for w_comb in itertools.combinations(disjoint_w, w_size):
                        if total_surgeries >= budget:
                            break
                        w_dict = {wk: witness_pool[wk] for wk in w_comb}
                        valid, cf_stl = _run_surgery(comb_sorted, w_dict)
                        if valid and cf_stl is not None and cf_stl.rho > 0.0:
                            minimal_causes.append(comb_sorted)
                            cause_witnesses[comb_sorted] = w_dict
                            found_witness = True
                            break
                    if found_witness or total_surgeries >= budget:
                        break

    # Safeguard: if preemption completely hid a seam's single-seam margin gain without
    # witness W, scan remaining valid seams with W = w* within remaining probe budget.
    if not minimal_causes and witness_pool and total_surgeries < budget:
        remaining = [s for s in seam_order if s not in active and s not in rejected_seams]
        for seam in remaining:
            disjoint_w = [wk for wk in witness_pool if wk != seam]
            for w_size in range(1, len(disjoint_w) + 1):
                found = False
                for w_comb in itertools.combinations(disjoint_w, w_size):
                    if total_surgeries >= budget:
                        break
                    w_dict = {wk: witness_pool[wk] for wk in w_comb}
                    valid, cf_stl = _run_surgery((seam,), w_dict)
                    if valid and cf_stl is not None and cf_stl.rho > 0.0:
                        gain = _compute_margin_gain(base_stl, cf_stl)
                        margin_gains[seam] = max(margin_gains.get(seam, 0.0), gain)
                        minimal_causes.append((seam,))
                        cause_witnesses[(seam,)] = w_dict
                        active.append(seam)
                        found = True
                        break
                if found or total_surgeries >= budget:
                    break

    # Canonical deterministic ordering of minimal causes:
    # smallest cardinality -> empty witness preferred -> largest total gain -> lexicographic.
    minimal_causes.sort(
        key=lambda mc: (
            len(mc),
            len(cause_witnesses.get(mc, {})),
            -sum(margin_gains.get(s, 0.0) for s in mc),
            mc,
        )
    )
    chosen_s_star = minimal_causes[0] if minimal_causes else ()
    chosen_witness = dict(cause_witnesses.get(chosen_s_star, {}))

    leaf_keys = _leaf_sub_margin_keys(stl_formula)
    observed_leaf_keys = [k for k in leaf_keys if k in base_stl.sub_margins]
    failing_sub_count = sum(
        1 for k in (observed_leaf_keys or list(base_stl.sub_margins)) if base_stl.sub_margins[k] <= 0.0
    )
    observational_identifiable = bool(
        len(chosen_s_star) == 1
        and len(minimal_causes) == 1
        and not chosen_witness
        and len(active) == 1
        and failing_sub_count <= 1
    )

    return AttributionReport(
        s_star=chosen_s_star,
        all_minimal_causes=tuple(minimal_causes),
        margin_gains=margin_gains,
        observational_identifiable=observational_identifiable,
        invalid_surgeries=invalid_surgeries,
        total_surgeries=total_surgeries,
        witness_w=chosen_witness,
        bifurcation_tick=t_bif,
        probes_used=total_surgeries,
        probe_budget=budget,
        ac1_satisfied=True,
        active_candidates=tuple(active),
        rejected_seams=rejected_seams,
    )


__all__ = [
    "AttributionReport",
    "find_bifurcation_tick",
    "attribution_f1",
    "solve_actual_cause",
]
