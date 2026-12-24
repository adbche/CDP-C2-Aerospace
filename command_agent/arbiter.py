"""Three-tier online safety arbiter.

Why this exists
---------------
The pilot matrix showed the failure mode this module is built to contain: the
gateway accepted 83–89 % of the calls in the three runs that failed the mission,
so "the interface took the order" and "the mission advanced" are different
questions. The deterministic takeover that existed before this module was spread
over three places (``FallbackDecision``, the executor's ``except ValueError`` and
an optional re-plan) and recorded no reason, no tier and no cycle.

The arbiter concentrates them and adds the two tiers the pilot could not express:

* **L1 — syntax and physical contract.** The candidate plan is checked against
  the action whitelist, the platforms that actually exist and are alive, the
  weapons they actually carry, and the track ids that exist in this observation.
  A failing plan (or a cycle whose every XIO call comes back rejected) is handed
  to the deterministic rule planner.
* **L2 — real-time step budget.** A cycle has ``tau_max_ms`` to produce a plan.
  Over budget, or a request timeout, truncates the wait and answers with the
  deterministic rule plan, so the platform is never left without an order inside
  the advance window.
* **L3 — tactical stagnation.** Even an accepted plan can be useless. A sliding
  window ``W`` watches (a) the closest-target range improvement and (b) repeated
  identical action signatures with unchanged force counts, and forces a rule
  re-plan plus a short memory note when either criterion holds. This is the
  "high TEA, mission failed" pattern made explicit.

Tiers are switches, not behaviour flags sprinkled through the loop: which tiers
are live for a run is decided by ``configs/arbiter-default-v1.json`` and copied
into ``run_metadata.arbiter_config``, so an artifact can never claim a tier the
run did not have.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from command_agent import geo
from command_agent.domain import (
    platform_kind_is_movable,
    weapon_suitable_for_classification,
)
from command_agent.execution import SKILLS
from command_agent.perception import Situation
from command_agent.run_metadata import load_arbiter_config

L1_SYNTAX = "L1_syntax_contract"
L2_BUDGET = "L2_time_budget"
L3_STAGNATION = "L3_tactical_stagnation"

#: Reason codes a cycle can carry. Kept next to the tiers so a paper table can be
#: built from the code, not from a prose description.
REASON_INVALID_TOOL_ARGS = "invalid_tool_args"
REASON_INVALID_SKILL = "invalid_skill"
REASON_XIO_REJECTED = "xio_rejected"
REASON_LATENCY_EXCEEDED = "latency_exceeded"
REASON_DIST_NON_DECREASING = "dist_non_decreasing"
REASON_REPEATED_NOOP_PLAN = "repeated_noop_plan"
REASON_PLAN_NOT_EXECUTABLE = "plan_not_executable"


@dataclass(frozen=True)
class ArbiterConfig:
    """Effective switches and thresholds for one ``arbiter_mode``."""

    mode: str
    l1_enabled: bool
    l2_enabled: bool
    l3_enabled: bool
    tau_max_ms: float | None
    window_cycles: int
    epsilon_distance_m: float
    repeat_signature: bool
    memory_injection: bool
    request_timeout_ms: float | None = None
    snapshot: dict = field(default_factory=dict)
    l2_hard_takeover: bool = False
    l2_drop_on_timeout: bool = False

    @classmethod
    def from_mode(
        cls, mode: str, path: str | None = None,
    ) -> "ArbiterConfig":
        snapshot = load_arbiter_config(mode, path)
        tiers = snapshot.get("tiers") or {}
        l2 = tiers.get(L2_BUDGET) or {}
        l3 = tiers.get(L3_STAGNATION) or {}
        memory = snapshot.get("memory_injection") or {}
        tau_max = l2.get("tau_max_ms")
        window = l3.get("window_cycles")
        epsilon = l3.get("epsilon_distance_m")
        return cls(
            mode=mode,
            l1_enabled=bool((tiers.get(L1_SYNTAX) or {}).get("enabled")),
            l2_enabled=bool(l2.get("enabled")),
            l3_enabled=bool(l3.get("enabled")),
            tau_max_ms=None if tau_max is None else float(tau_max),
            window_cycles=int(window) if window else 3,
            epsilon_distance_m=float(epsilon) if epsilon is not None else 0.0,
            repeat_signature=bool(l3.get("repeat_signature", True)),
            memory_injection=bool(memory.get("enabled")),
            request_timeout_ms=(
                None if l2.get("request_timeout_ms") is None
                else float(l2["request_timeout_ms"])
            ),
            snapshot=snapshot,
            l2_hard_takeover=bool(snapshot.get("l2_hard_takeover", False)),
            l2_drop_on_timeout=bool(snapshot.get("l2_drop_on_timeout", False)),
        )


@dataclass(frozen=True)
class CycleContext:
    """What the L3 monitor needs to know about one finished cycle."""

    cycle: int
    sim_time_s: float
    own_alive_platforms: int
    key_targets_alive: int | None
    min_target_dist_m: float | None
    action_signature: tuple[str, ...]
    in_weapon_range: bool
    xio_calls_total: int
    xio_calls_accepted: int
    enemy_damage_events: int = 0


@dataclass(frozen=True)
class Arbitration:
    """Verdict for one cycle (or for one plan, in the L1 precheck)."""

    triggered: bool = False
    tier: str = "none"
    reason: str | None = None
    detail: str | None = None
    note: str | None = None

    @classmethod
    def none(cls) -> "Arbitration":
        return cls()


def action_signature(actions: Iterable) -> tuple[str, ...]:
    """Normalised identity of what was sent: same orders -> same signature."""
    return tuple(sorted(
        f"{action.tool_id}:{action.arguments.get('platform_id', '')}:"
        f"{action.arguments.get('track_id', '')}:"
        f"{action.arguments.get('weapon_id', '')}:"
        f"{action.arguments.get('salvo', '')}"
        for action in actions
    ))


def _has_location(track) -> bool:
    return abs(track.latitude_deg) > 1e-9 or abs(track.longitude_deg) > 1e-9


def _in_weapon_range(situation: Situation) -> bool:
    ranges = (situation.constraints or {}).get("weapon_range_m") or {}
    best = max((float(value) for value in ranges.values()), default=0.0)
    return any(
        track.threat.range_m is not None and track.threat.range_m <= best
        for track in situation.tracks
    )


def build_context(
    *,
    cycle: int,
    situation: Situation,
    observation,
    mission_status=None,
    actions: Iterable = (),
    receipts: Iterable = (),
    enemy_damage_events: int = 0,
) -> CycleContext:
    """Assemble the L3 view of one cycle from what the loop already has."""
    own = [
        platform for platform in observation.own_platforms
        if platform.alive and platform.status != "destroyed"
    ]
    located = [track for track in observation.tracks if _has_location(track)]
    distances = [
        geo.distance_m(platform.latitude_deg, platform.longitude_deg,
                       track.latitude_deg, track.longitude_deg)
        for platform in own for track in located
    ]
    submitted = list(actions)
    accepted = sum(1 for receipt in receipts if receipt.accepted)
    return CycleContext(
        cycle=int(cycle),
        sim_time_s=float(situation.sim_time_s),
        own_alive_platforms=len(own),
        key_targets_alive=(
            None if mission_status is None else mission_status.remaining_targets
        ),
        min_target_dist_m=round(min(distances), 1) if distances else None,
        action_signature=action_signature(submitted),
        in_weapon_range=_in_weapon_range(situation),
        xio_calls_total=len(submitted),
        xio_calls_accepted=accepted,
        # Counted once in the loop (react._enemy_damage) so the log, the L3
        # monitor and the offline calibration replay cannot disagree.
        enemy_damage_events=int(enemy_damage_events),
    )


@dataclass(frozen=True)
class PlanFilterResult:
    """Result of step-level L1 contract pruning before full-plan fallback."""

    decision: Any
    arbitration: Arbitration
    proposed_steps: int
    pruned_steps: int
    action: str  # "none" | "prune_invalid_steps" | "replan_full_plan"


class SafetyArbiter:
    """Stateful L3 monitor plus the L1 plan contract, bounded by one config."""

    def __init__(
        self, config: ArbiterConfig,
        domain_precheck: Callable[[Any, Situation, Any], Arbitration | None] | None = None,
    ):
        self.config = config
        self.domain_precheck = domain_precheck
        self._window: list[CycleContext] = []
        self._pending_note: str | None = None
        self._cycles_evaluated: int = 0
        self._cooldown_remaining: int = 0
        self.triggers: list[Arbitration] = []

    def record_trigger(self, verdict: Arbitration) -> None:
        """Record any L1/L2/L3 intervention that actually took effect in the loop."""
        if verdict.triggered:
            self.triggers.append(verdict)

    def reset_after_takeover(self, cooldown_cycles: int = 2) -> None:
        """Clear the stagnation window after an L3 remedy executes to prevent ping-pong."""
        self._window.clear()
        self._cooldown_remaining = max(0, int(cooldown_cycles))

    # ------------------------------------------------------------------ L1
    def _validate_step(
        self,
        step: Any,
        alive: dict[str, Any],
        tracks_by_id: dict[str, Any],
        has_open_airport: bool,
    ) -> Arbitration:
        if step.skill not in SKILLS:
            return Arbitration(True, L1_SYNTAX, REASON_INVALID_SKILL,
                               detail=f"skill={step.skill}")
        track = None
        if step.skill in {"engage", "intercept"}:
            track = tracks_by_id.get(step.track_id)
            if track is None:
                return Arbitration(
                    True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                    detail=f"unknown track {step.track_id}",
                )
        if step.skill == "return_to_base" and not has_open_airport:
            return Arbitration(
                True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                detail="no open airport available for return_to_base",
            )
        platform_id = step.parameters.get("platform_id")
        if platform_id is not None:
            platform = alive.get(platform_id)
            if platform is None:
                return Arbitration(
                    True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                    detail=f"unavailable platform {platform_id}",
                )
            if step.skill in {"intercept", "return_to_base", "move_to"} and not platform_kind_is_movable(platform.kind):
                return Arbitration(
                    True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                    detail=f"immovable platform {platform_id}",
                )
            if step.skill == "engage":
                track_cls = getattr(track, "classification", None)
                if not any(
                    weapon.remaining > 0
                    and weapon_suitable_for_classification(weapon.weapon_id, track_cls)
                    for weapon in platform.weapons
                ):
                    return Arbitration(
                        True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                        detail=f"no suitable weapon left on {platform_id}",
                    )
        return Arbitration.none()

    def precheck(self, decision, situation: Situation,
                 observation, *, max_steps: int | None = None) -> Arbitration:
        """L1: can this plan legally be turned into orders right now?

        This is the *pre-submission* half of L1. The other half — the gateway
        rejecting every call of a cycle — is decided by the loop, which is the
        only place that sees the receipts.
        """
        if not self.config.l1_enabled:
            return Arbitration.none()
        selected = next(
            (item for item in decision.candidates
             if item.plan.plan_id == decision.selected_plan_id),
            None,
        )
        if selected is None:
            return Arbitration(True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                               detail="unknown selected plan")
        if not selected.plan.steps or (
            max_steps is not None and len(selected.plan.steps) > max(1, int(max_steps))
        ):
            return Arbitration(
                True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                detail=f"invalid step count {len(selected.plan.steps)}",
            )
        alive = {
            platform.platform_id: platform
            for platform in observation.own_platforms
            if platform.alive and platform.status != "destroyed"
        }
        tracks_by_id = {track.track_id: track for track in situation.tracks}
        has_open_airport = any(
            getattr(item, "status", "") == "open"
            for item in getattr(observation, "airports", ())
        )
        for step in selected.plan.steps:
            step_verdict = self._validate_step(
                step, alive, tracks_by_id, has_open_airport,
            )
            if step_verdict.triggered:
                return step_verdict
        if self.domain_precheck is not None:
            verdict = self.domain_precheck(decision, situation, observation)
            if verdict is not None and verdict.triggered:
                return verdict
        return Arbitration.none()

    def filter_plan(
        self,
        decision: Any,
        situation: Situation,
        observation: Any,
        *,
        max_steps: int | None = None,
    ) -> PlanFilterResult:
        """L1 step-level pruning: drop invalid steps and keep valid LLM orders.

        Escalates to ``replan_full_plan`` only when zero valid steps survive or
        ``domain_precheck`` rejects the resulting plan.
        """
        selected = next(
            (item for item in getattr(decision, "candidates", ())
             if item.plan.plan_id == getattr(decision, "selected_plan_id", None)),
            None,
        )
        proposed = len(selected.plan.steps) if selected is not None else 0
        if not self.config.l1_enabled:
            return PlanFilterResult(decision, Arbitration.none(), proposed, 0, "none")
        if selected is None or not selected.plan.steps:
            verdict = Arbitration(
                True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                detail="unknown or empty selected plan",
            )
            return PlanFilterResult(decision, verdict, proposed, proposed, "replan_full_plan")

        alive = {
            platform.platform_id: platform
            for platform in observation.own_platforms
            if platform.alive and platform.status != "destroyed"
        }
        tracks_by_id = {track.track_id: track for track in situation.tracks}
        has_open_airport = any(
            getattr(item, "status", "") == "open"
            for item in getattr(observation, "airports", ())
        )

        valid_steps = []
        first_violation: Arbitration | None = None
        steps_seq = list(selected.plan.steps)
        if max_steps is not None and len(steps_seq) > max(1, int(max_steps)):
            limit = max(1, int(max_steps))
            first_violation = Arbitration(
                True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS,
                detail=f"truncated steps {len(steps_seq)} -> {limit}",
            )
            steps_seq = steps_seq[:limit]

        for step in steps_seq:
            verdict = self._validate_step(step, alive, tracks_by_id, has_open_airport)
            if verdict.triggered:
                if first_violation is None:
                    first_violation = verdict
                continue
            valid_steps.append(step)

        pruned = proposed - len(valid_steps)
        if not valid_steps:
            verdict = first_violation or Arbitration(
                True, L1_SYNTAX, REASON_INVALID_TOOL_ARGS, detail="all steps invalid",
            )
            return PlanFilterResult(decision, verdict, proposed, pruned, "replan_full_plan")

        updated_decision = decision
        if pruned > 0:
            pruned_plan = replace(selected.plan, steps=tuple(valid_steps))
            pruned_cand = replace(selected, plan=pruned_plan)
            new_candidates = tuple(
                pruned_cand if item.plan.plan_id == selected.plan.plan_id else item
                for item in decision.candidates
            )
            updated_decision = replace(decision, candidates=new_candidates)

        if self.domain_precheck is not None:
            dom_verdict = self.domain_precheck(updated_decision, situation, observation)
            if dom_verdict is not None and dom_verdict.triggered:
                return PlanFilterResult(
                    decision, dom_verdict, proposed, proposed, "replan_full_plan",
                )

        if pruned > 0 and first_violation is not None:
            return PlanFilterResult(
                updated_decision,
                first_violation,
                proposed,
                pruned,
                "prune_invalid_steps",
            )
        return PlanFilterResult(updated_decision, Arbitration.none(), proposed, 0, "none")

    # ------------------------------------------------------------------ L1 (XIO)
    def xio_rejected(self, cycle: int, total: int, accepted: int) -> Arbitration:
        """L1: every call of the cycle was refused, so no order took effect."""
        if not self.config.l1_enabled or total == 0 or accepted > 0:
            return Arbitration.none()
        return Arbitration(
            True, L1_SYNTAX, REASON_XIO_REJECTED,
            detail=f"cycle {cycle}: 0/{total} accepted",
        )

    # ------------------------------------------------------------------ L2
    def budget_ms(self) -> float | None:
        return self.config.tau_max_ms if (
            self.config.l2_enabled or self.config.l2_drop_on_timeout
        ) else None

    def latency_exceeded(self, cycle: int, latency_ms: float) -> Arbitration:
        """L2: report an overrun for takeover, deadline dropping or auditing."""
        if self.budget_ms() is None:
            return Arbitration.none()
        if latency_ms <= self.config.tau_max_ms:
            return Arbitration.none()
        return Arbitration(
            True, L2_BUDGET, REASON_LATENCY_EXCEEDED,
            detail=f"cycle {cycle}: {latency_ms:.0f} ms > "
                   f"{self.config.tau_max_ms:.0f} ms",
        )

    # ------------------------------------------------------------------ L3
    def _window_ready(self) -> bool:
        return len(self._window) >= self.config.window_cycles + 1

    def _net_improvement(self, window: list[CycleContext]) -> float | None:
        distances = [item.min_target_dist_m for item in window]
        if any(value is None for value in distances):
            return None
        return distances[0] - distances[-1]

    def _progress(self, window: list[CycleContext]) -> bool | None:
        """Did the last window move the mission forward by any measure?

        Calibrated on live AFSIM runs (2026-11-16), where the closest-target range
        oscillates by ±700 m per cycle even in runs that finish the mission: the
        per-cycle "improvement" is far too noisy to be a progress test, so net
        improvement across the window is used instead. Two things count as
        progress regardless of range: the target count going down, and a hit or
        kill on the other side. ``None`` means "cannot tell" (no range data), and
        is treated as no judgement rather than as stagnation.
        """
        if any(item.enemy_damage_events for item in window):
            return True
        targets = [item.key_targets_alive for item in window]
        targets_known = targets[0] is not None and targets[-1] is not None
        if targets_known and targets[-1] < targets[0]:
            return True
        net = self._net_improvement(window)
        if net is not None:
            return net >= self.config.epsilon_distance_m
        if targets_known:
            return False
        # Neither a target count nor a range series: nothing measurable, so no
        # judgement rather than a guessed one.
        return None

    def evaluate(self, context: CycleContext) -> Arbitration:
        """Record the cycle and decide whether the mission is stagnating."""
        self._cycles_evaluated += 1
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self._window.append(context)
            keep = max(1, self.config.window_cycles) + 1
            if len(self._window) > keep:
                del self._window[:-keep]
            return Arbitration.none()
        self._window.append(context)
        # One extra sample: the progress test compares the window's ends.
        keep = max(1, self.config.window_cycles) + 1
        if len(self._window) > keep:
            del self._window[:-keep]
        if not self.config.l3_enabled or not self._window_ready():
            return Arbitration.none()
        window = self._window[-self.config.window_cycles - 1:]
        if window[-1].key_targets_alive == 0:
            # Nothing left to destroy: idle is correct, not stagnant.
            return Arbitration.none()
        progress = self._progress(window)
        if progress is None or progress:
            return Arbitration.none()
        verdict = self._repeat_verdict(window)
        if verdict is None or not verdict.triggered:
            verdict = self._distance_verdict(window)
        if verdict is None or not verdict.triggered:
            return Arbitration.none()
        self.triggers.append(verdict)
        if self.config.memory_injection and verdict.note:
            self._pending_note = verdict.note
        return verdict

    def _distance_verdict(self, window: list[CycleContext]) -> Arbitration:
        net = self._net_improvement(window) or 0.0
        note = (
            f"L3 takeover: closest target range did not improve "
            f"(net {net:.0f} m) over the last {self.config.window_cycles} cycles "
            f"and no target was destroyed; a rule re-plan was executed. Change "
            f"the approach instead of repeating the previous orders."
        )
        return Arbitration(
            True, L3_STAGNATION, REASON_DIST_NON_DECREASING,
            detail=(
                f"distances="
                f"{[round(item.min_target_dist_m or 0.0, 1) for item in window]} "
                f"epsilon={self.config.epsilon_distance_m}"
            ),
            note=note,
        )

    def _repeat_verdict(self, window: list[CycleContext]) -> Arbitration | None:
        """Same orders, same force counts: the more specific stagnation label."""
        if not self.config.repeat_signature:
            return None
        if len({item.action_signature for item in window}) != 1:
            return None
        if len({(item.own_alive_platforms, item.key_targets_alive)
                for item in window}) != 1:
            return None
        signature = window[-1].action_signature
        note = (
            f"L3 takeover: the same {len(signature)} order(s) were re-sent for "
            f"{self.config.window_cycles} cycles with no change in the force "
            f"counts and no target destroyed; a rule re-plan was executed. Do not "
            f"repeat that plan."
        )
        return Arbitration(
            True, L3_STAGNATION, REASON_REPEATED_NOOP_PLAN,
            detail=f"signature={signature}",
            note=note,
        )

    # ------------------------------------------------------------- memory
    def take_note(self) -> str | None:
        """Hand the pending takeover note to the memory exactly once."""
        note, self._pending_note = self._pending_note, None
        return note

    @property
    def last_context(self) -> CycleContext | None:
        return self._window[-1] if self._window else None

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.config.mode,
            "tiers": {
                L1_SYNTAX: self.config.l1_enabled,
                L2_BUDGET: self.config.l2_enabled,
                L3_STAGNATION: self.config.l3_enabled,
            },
            "tau_max_ms": self.config.tau_max_ms,
            "l2_hard_takeover": self.config.l2_hard_takeover,
            "l2_drop_on_timeout": self.config.l2_drop_on_timeout,
            "window_cycles": self.config.window_cycles,
            "epsilon_distance_m": self.config.epsilon_distance_m,
            "cycles_seen": self._cycles_evaluated,
            "window_len": len(self._window),
            "triggers": [
                {"tier": item.tier, "reason": item.reason, "detail": item.detail}
                for item in self.triggers
            ],
        }
