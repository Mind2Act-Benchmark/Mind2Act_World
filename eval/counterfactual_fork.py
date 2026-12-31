"""Engine-agnostic L1 prefix-action and L2 state-checkpoint counterfactual forking.

Supports:
- L1 PrefixReplayForker: replays deterministic action prefix `[0..t_bif)` from
  fixed `seed`, applies `do(seam_overrides)` at `t_bif`, and continues rollout.
- L2 CheckpointForker: captures/restores simulator + scene recorder state at
  `t_bif`, verified by Pearl's Composition Axiom (`Y_x(u) = Y(u)` under no-op
  `do({})`) with automatic fallback to L1 if drift exceeds `eps`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from math import isfinite
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from .contracts import freeze


@runtime_checkable
class CounterfactualEnv(Protocol):
    """Minimal simulator/task interface for counterfactual fork rollouts."""

    def reset(self, seed: int) -> Any: ...

    def step(
        self,
        action: Any,
        *,
        seam_overrides: Mapping[str, Any] | None = None,
        witness_overrides: Mapping[str, Any] | None = None,
    ) -> Any: ...


@runtime_checkable
class SnapshotableCounterfactualEnv(CounterfactualEnv, Protocol):
    """L2 checkpoint-capable environment (simulator + scene recorder state)."""

    def capture_state(self) -> Any: ...

    def restore_state(self, snapshot: Any) -> None: ...


@dataclass(frozen=True)
class Intervention:
    """Counterfactual surgery `do(seam_overrides)` at discrete tick `at_tick`."""

    seam_overrides: Mapping[str, Any]
    at_tick: int
    witness_overrides: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.at_tick) is not int or self.at_tick < 0:
            raise ValueError("Intervention.at_tick must be a non-negative integer")
        object.__setattr__(self, "seam_overrides", freeze(dict(self.seam_overrides)))
        object.__setattr__(self, "witness_overrides", freeze(dict(self.witness_overrides)))


@dataclass(frozen=True)
class ForkResult:
    """Full `[0..T-1]` trace and provenance returned by a counterfactual fork."""

    trace: tuple[Any, ...]
    fork_tick: int
    seam_overrides: Mapping[str, Any]
    witness_overrides: Mapping[str, Any]
    backend_mode: str  # "l1_prefix" | "l2_checkpoint" | "l1_fallback"
    composition_drift: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.backend_mode not in ("l1_prefix", "l2_checkpoint", "l1_fallback"):
            raise ValueError(f"invalid backend_mode: {self.backend_mode!r}")
        object.__setattr__(self, "seam_overrides", freeze(dict(self.seam_overrides)))
        object.__setattr__(self, "witness_overrides", freeze(dict(self.witness_overrides)))
        object.__setattr__(self, "metadata", freeze(dict(self.metadata)))


@dataclass(frozen=True)
class CompositionCheckResult:
    """Pearl Composition Axiom verification (`L2 no-op == L1 prefix replay`)."""

    passed: bool
    max_drift: float
    eps: float
    fork_tick: int
    divergent_tick: int | None = None
    divergent_key: str | None = None
    fallback_used: bool = False


class CounterfactualForker(Protocol):
    """Common protocol consumed by attribution and invariance evaluators."""

    def fork(
        self,
        fork_tick: int,
        seam_overrides: Mapping[str, Any],
        *,
        witness_overrides: Mapping[str, Any] | None = None,
        horizon: int | None = None,
    ) -> ForkResult: ...


def _step_env(
    env: Any,
    action: Any,
    *,
    seam_overrides: Mapping[str, Any],
    witness_overrides: Mapping[str, Any],
    accepts_witness: bool,
    accepts_seams: bool,
) -> Any:
    if accepts_witness and accepts_seams:
        return env.step(
            action,
            seam_overrides=dict(seam_overrides),
            witness_overrides=dict(witness_overrides),
        )
    if accepts_seams:
        if witness_overrides:
            merged = dict(seam_overrides)
            merged.update(witness_overrides)
            return env.step(action, seam_overrides=merged)
        return env.step(action, seam_overrides=dict(seam_overrides))
    return env.step(action)


def _inspect_step_capabilities(env: Any) -> tuple[bool, bool]:
    sig = inspect.signature(env.step)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    accepts_seams = has_var_kw or "seam_overrides" in params
    accepts_witness = has_var_kw or "witness_overrides" in params
    return accepts_seams, accepts_witness


def _numeric_drift(a: Any, b: Any, path: str = "") -> tuple[float, str | None]:
    if type(a) is bool or type(b) is bool:
        return (0.0, None) if a is b else (float("inf"), path or "bool")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (isfinite(fa) and isfinite(fb)):
            return float("inf"), path or "nonfinite"
        diff = abs(fa - fb)
        return diff, (path if diff > 0.0 else None)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return float("inf"), f"{path}.<keys>"
        worst = 0.0
        worst_key: str | None = None
        for k in sorted(a.keys(), key=str):
            sub_path = f"{path}.{k}" if path else str(k)
            d, dk = _numeric_drift(a[k], b[k], sub_path)
            if d > worst:
                worst = d
                worst_key = dk or sub_path
        return worst, worst_key
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float("inf"), f"{path}.<len>"
        worst = 0.0
        worst_key = None
        for idx, (xa, xb) in enumerate(zip(a, b)):
            sub_path = f"{path}[{idx}]"
            d, dk = _numeric_drift(xa, xb, sub_path)
            if d > worst:
                worst = d
                worst_key = dk or sub_path
        return worst, worst_key
    if a == b:
        return 0.0, None
    return float("inf"), path or "mismatch"


def _trace_max_drift(
    trace_a: Sequence[Any], trace_b: Sequence[Any], eps: float = 0.0
) -> tuple[float, int | None, str | None]:
    if len(trace_a) != len(trace_b):
        return float("inf"), min(len(trace_a), len(trace_b)), "<length>"
    worst = 0.0
    first_div_tick: int | None = None
    first_div_key: str | None = None
    worst_tick: int | None = None
    worst_key: str | None = None
    for idx, (fa, fb) in enumerate(zip(trace_a, trace_b)):
        d, key = _numeric_drift(fa, fb, "")
        if d > eps and first_div_tick is None:
            first_div_tick = idx
            first_div_key = key
        if d > worst:
            worst = d
            worst_tick = idx
            worst_key = key
    if first_div_tick is not None:
        return worst, first_div_tick, first_div_key
    return worst, worst_tick, worst_key


class PrefixReplayForker:
    """L1 Prefix-Action Forker: deterministic replay from fixed `seed`."""

    def __init__(
        self,
        env: CounterfactualEnv,
        *,
        seed: int,
        actions: Sequence[Any],
        policy: Callable[[Any, int], Any] | None = None,
        base_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.env = env
        self.seed = seed
        self.actions = tuple(actions)
        self.policy = policy
        self.base_overrides = dict(base_overrides or {})
        self._accepts_seams, self._accepts_witness = _inspect_step_capabilities(env)

    def _resolve_horizon(self, horizon: int | None) -> int:
        h = len(self.actions) if horizon is None else horizon
        if type(h) is not int or h <= 0:
            raise ValueError("horizon must be a positive integer")
        if self.policy is None and h > len(self.actions):
            raise ValueError(
                f"open-loop horizon {h} exceeds recorded action length {len(self.actions)}"
            )
        return h

    def factual_rollout(self, *, horizon: int | None = None) -> tuple[Any, ...]:
        """Run the un-intervened factual trajectory from `seed`."""
        return self.fork(0, {}, horizon=horizon).trace

    def fork(
        self,
        fork_tick: int,
        seam_overrides: Mapping[str, Any],
        *,
        witness_overrides: Mapping[str, Any] | None = None,
        horizon: int | None = None,
    ) -> ForkResult:
        h = self._resolve_horizon(horizon)
        if type(fork_tick) is not int or not 0 <= fork_tick <= h:
            raise ValueError(f"fork_tick {fork_tick!r} out of range [0, {h}]")
        if fork_tick > len(self.actions):
            raise ValueError(
                f"fork_tick {fork_tick} exceeds prefix action length {len(self.actions)}"
            )

        witness = dict(witness_overrides or {})
        intervened = dict(self.base_overrides)
        intervened.update(seam_overrides)

        last_obs = self.env.reset(self.seed)
        frames: list[Any] = []

        # Deterministic factual prefix `[0 .. fork_tick - 1]`
        for tick in range(fork_tick):
            frame = _step_env(
                self.env,
                self.actions[tick],
                seam_overrides=self.base_overrides,
                witness_overrides={},
                accepts_seams=self._accepts_seams,
                accepts_witness=self._accepts_witness,
            )
            frames.append(frame)
            last_obs = frame

        # Counterfactual continuation `[fork_tick .. h - 1]`
        for tick in range(fork_tick, h):
            action = self.policy(last_obs, tick) if self.policy is not None else self.actions[tick]
            frame = _step_env(
                self.env,
                action,
                seam_overrides=intervened,
                witness_overrides=witness,
                accepts_seams=self._accepts_seams,
                accepts_witness=self._accepts_witness,
            )
            frames.append(frame)
            last_obs = frame

        return ForkResult(
            trace=tuple(frames),
            fork_tick=fork_tick,
            seam_overrides=seam_overrides,
            witness_overrides=witness,
            backend_mode="l1_prefix",
            composition_drift=0.0,
        )


class CheckpointForker:
    """L2 State-Checkpoint Forker with Pearl Composition Axiom verification & L1 fallback."""

    def __init__(
        self,
        env: SnapshotableCounterfactualEnv,
        *,
        seed: int,
        actions: Sequence[Any],
        policy: Callable[[Any, int], Any] | None = None,
        base_overrides: Mapping[str, Any] | None = None,
        composition_eps: float = 1e-9,
        auto_verify_composition: bool = True,
    ) -> None:
        capture_fn = getattr(env, "capture_state", None) or getattr(env, "capture_checkpoint", None)
        restore_fn = getattr(env, "restore_state", None) or getattr(env, "restore_checkpoint", None)
        if not (callable(capture_fn) and callable(restore_fn)):
            raise TypeError(
                "CheckpointForker requires an env implementing capture_state/restore_state "
                "(or capture_checkpoint/restore_checkpoint)"
            )
        if not isfinite(composition_eps) or composition_eps < 0.0:
            raise ValueError("composition_eps must be finite and non-negative")
        self.env = env
        self._capture_fn = capture_fn
        self._restore_fn = restore_fn
        self.seed = seed
        self.actions = tuple(actions)
        self.policy = policy
        self.base_overrides = dict(base_overrides or {})
        self.composition_eps = float(composition_eps)
        self.auto_verify_composition = bool(auto_verify_composition)
        self._accepts_seams, self._accepts_witness = _inspect_step_capabilities(env)
        self._l1 = PrefixReplayForker(
            env,
            seed=seed,
            actions=actions,
            policy=policy,
            base_overrides=base_overrides,
        )
        self._checkpoints: dict[int, tuple[tuple[Any, ...], Any, Any]] = {}
        self._composition_checks: dict[tuple[int, int], CompositionCheckResult] = {}

    def capture_at(self, fork_tick: int) -> Any:
        """Replay factual prefix `[0 .. fork_tick)` and capture L2 simulator+recorder snapshot."""
        if type(fork_tick) is not int or not 0 <= fork_tick <= len(self.actions):
            raise ValueError(f"fork_tick {fork_tick!r} out of range [0, {len(self.actions)}]")
        last_obs = self.env.reset(self.seed)
        prefix: list[Any] = []
        for tick in range(fork_tick):
            frame = _step_env(
                self.env,
                self.actions[tick],
                seam_overrides=self.base_overrides,
                witness_overrides={},
                accepts_seams=self._accepts_seams,
                accepts_witness=self._accepts_witness,
            )
            prefix.append(frame)
            last_obs = frame
        snapshot = self._capture_fn()
        self._checkpoints[fork_tick] = (tuple(prefix), snapshot, last_obs)
        return snapshot

    def _run_l2_from_checkpoint(
        self,
        fork_tick: int,
        seam_overrides: Mapping[str, Any],
        witness_overrides: Mapping[str, Any],
        horizon: int,
    ) -> tuple[Any, ...]:
        if fork_tick not in self._checkpoints:
            self.capture_at(fork_tick)
        prefix, snapshot, last_obs = self._checkpoints[fork_tick]
        self._restore_fn(snapshot)

        intervened = dict(self.base_overrides)
        intervened.update(seam_overrides)

        frames = list(prefix)
        for tick in range(fork_tick, horizon):
            action = self.policy(last_obs, tick) if self.policy is not None else self.actions[tick]
            frame = _step_env(
                self.env,
                action,
                seam_overrides=intervened,
                witness_overrides=witness_overrides,
                accepts_seams=self._accepts_seams,
                accepts_witness=self._accepts_witness,
            )
            frames.append(frame)
            last_obs = frame
        return tuple(frames)

    def verify_composition_axiom(
        self,
        fork_tick: int,
        *,
        eps: float | None = None,
        horizon: int | None = None,
    ) -> CompositionCheckResult:
        """Verify Pearl Composition Axiom: L2 no-op replay == L1 prefix replay."""
        h = self._l1._resolve_horizon(horizon)
        tol = self.composition_eps if eps is None else float(eps)
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("eps must be finite and non-negative")
        l1_trace = self._l1.fork(fork_tick, {}, horizon=h).trace
        l2_trace = self._run_l2_from_checkpoint(fork_tick, {}, {}, h)
        drift, div_tick, div_key = _trace_max_drift(l1_trace, l2_trace, tol)
        passed = bool(isfinite(drift) and drift <= tol)
        result = CompositionCheckResult(
            passed=passed,
            max_drift=drift,
            eps=tol,
            fork_tick=fork_tick,
            divergent_tick=None if passed else div_tick,
            divergent_key=None if passed else div_key,
            fallback_used=(not passed),
        )
        self._composition_checks[(fork_tick, h)] = result
        return result

    def factual_rollout(self, *, horizon: int | None = None) -> tuple[Any, ...]:
        return self._l1.factual_rollout(horizon=horizon)

    def fork(
        self,
        fork_tick: int,
        seam_overrides: Mapping[str, Any],
        *,
        witness_overrides: Mapping[str, Any] | None = None,
        horizon: int | None = None,
    ) -> ForkResult:
        h = self._l1._resolve_horizon(horizon)
        if type(fork_tick) is not int or not 0 <= fork_tick <= h:
            raise ValueError(f"fork_tick {fork_tick!r} out of range [0, {h}]")
        witness = dict(witness_overrides or {})

        check: CompositionCheckResult | None = self._composition_checks.get((fork_tick, h))
        if self.auto_verify_composition and check is None:
            check = self.verify_composition_axiom(fork_tick, horizon=h)

        if check is not None and not check.passed:
            l1_res = self._l1.fork(
                fork_tick,
                seam_overrides,
                witness_overrides=witness,
                horizon=h,
            )
            return ForkResult(
                trace=l1_res.trace,
                fork_tick=fork_tick,
                seam_overrides=seam_overrides,
                witness_overrides=witness,
                backend_mode="l1_fallback",
                composition_drift=check.max_drift,
                metadata={
                    "composition_failed": True,
                    "divergent_tick": check.divergent_tick,
                    "divergent_key": check.divergent_key,
                },
            )

        trace = self._run_l2_from_checkpoint(fork_tick, seam_overrides, witness, h)
        return ForkResult(
            trace=trace,
            fork_tick=fork_tick,
            seam_overrides=seam_overrides,
            witness_overrides=witness,
            backend_mode="l2_checkpoint",
            composition_drift=None if check is None else check.max_drift,
        )


def verify_composition_axiom(
    forker: CheckpointForker,
    fork_tick: int,
    *,
    eps: float | None = None,
    horizon: int | None = None,
) -> CompositionCheckResult:
    """Verify Pearl's Composition Axiom on a `CheckpointForker` at `fork_tick`."""
    return forker.verify_composition_axiom(fork_tick, eps=eps, horizon=horizon)


__all__ = [
    "CounterfactualEnv",
    "SnapshotableCounterfactualEnv",
    "Intervention",
    "ForkResult",
    "CompositionCheckResult",
    "CounterfactualForker",
    "PrefixReplayForker",
    "CheckpointForker",
    "verify_composition_axiom",
]
