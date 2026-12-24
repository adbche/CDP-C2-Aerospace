"""ReACT v1: Think → Act → Observe loop over the simulation gateway.

The loop is deliberately transport-agnostic.  It accepts any object with the
same ``observe`` / ``submit`` / ``advance`` / ``is_terminal`` methods used by
``AfsimGateway`` and ``FakeGateway``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import re
from typing import Callable

from command_agent.arbiter import Arbitration, L1_SYNTAX, SafetyArbiter, build_context
from command_agent.decision import CandidatePlan, DecisionResult, decide
from command_agent.domain import (
    Event,
    Observation,
    Plan,
    PlanStep,
    Receipt,
    utc_now,
)
from command_agent.execution import ExecutionResult, execute_decision
from command_agent.gateway_protocol import ReactGateway
from command_agent.memory import SharedMemory
from command_agent.mission import MissionStatus, MissionTracker
from command_agent.perception import Situation, perceive
from command_agent.planner_probe import PlannerReport, is_noop_decision, noop_decision


@dataclass(frozen=True)
class ReactStep:
    cycle: int
    observation_id: str
    observation: Observation
    situation: Situation
    decision: DecisionResult
    execution: ExecutionResult
    receipts: tuple[Receipt, ...]
    events: tuple[Event, ...]
    outcome: str
    failure: str | None
    cycle_outcome: str = "retry"
    action_effect: str = "none"
    mission_success: bool = False
    mission_phase: str | None = None
    replanned: bool = False
    # Per-cycle provenance (run-metadata v2 / cycle-log v2). The loop records what
    # the planner and the gateway actually did, so the transcript can be audited
    # without replaying the mission.
    planner_status: str | None = None
    planner_latency_ms: float | None = None
    executed_source: str | None = None
    arbiter_triggered: bool = False
    arbiter_tier: str = "none"
    arbiter_reason: str | None = None
    arbiter_action: str = "none"
    steps_proposed: int = 0
    steps_pruned: int = 0
    llm_prompt_tokens: int | None = None
    llm_completion_tokens: int | None = None
    xio_calls_total: int = 0
    xio_calls_accepted: int = 0
    mission_targets_alive: int | None = None
    # Hits/kills on the other side only. Own-missile removals arrive as
    # ``killed`` events too, and counting them as damage made a stalled run look
    # like it was progressing (found in the 2026-11-16 calibration runs).
    enemy_damage_events: int = 0


@dataclass(frozen=True)
class ReactResult:
    schema_version: str
    run_id: str
    status: str
    cycles: tuple[ReactStep, ...]
    failure: str | None
    mission_success: bool = False
    mission_phase: str | None = None


def _own_platform_ids(observation: Observation) -> frozenset[str]:
    ids = {platform.platform_id for platform in observation.own_platforms}
    # AFSIM exposes weapons as child platforms (red_uav_1_aam_1).  They share
    # the parent's prefix but are not own platforms for loss/success purposes.
    return frozenset(
        item for item in ids
        if not any(
            other != item and item.startswith(other + "_")
            for other in ids
        )
    )


def _is_own(identifier: str, own_ids: frozenset[str], side: str) -> bool:
    # Only actual own platforms count as own losses.  Own weapons/missiles
    # (for example red_uav_1_aam_1) share the side prefix but are not losses.
    return identifier in own_ids


def _is_own_weapon(identifier: str, own_ids: frozenset[str]) -> bool:
    return any(identifier.startswith(item + "_") for item in own_ids)


def _is_enemy_kill(
    event: Event, own_ids: frozenset[str], side: str
) -> bool:
    return (
        event.kind == "killed"
        and not _is_own(event.actor_id, own_ids, side)
        and not _is_own_weapon(event.actor_id, own_ids)
    )


def _action_effect(
    events: tuple[Event, ...],
    receipts: tuple[Receipt, ...],
    own_ids: frozenset[str],
    side: str,
) -> str:
    killed = [event for event in events if event.kind == "killed"]
    if any(_is_own(event.actor_id, own_ids, side) for event in killed):
        return "own_loss"
    if any(_is_enemy_kill(event, own_ids, side) for event in killed):
        return "enemy_killed"
    if any(event.kind == "hit" for event in events):
        return "enemy_hit"
    if any(receipt.effect_status == "observed" for receipt in receipts):
        return "observed"
    if any(receipt.accepted for receipt in receipts):
        return "accepted"
    if receipts:
        return "rejected"
    return "none"


def _mission_success(
    events: tuple[Event, ...], own_ids: frozenset[str], side: str
) -> bool:
    return any(
        _is_enemy_kill(event, own_ids, side)
        for event in events
    )


def _rejected(receipts: tuple[Receipt, ...]) -> bool:
    return bool(receipts) and all(not receipt.accepted for receipt in receipts)


def _planner_report(decider) -> PlannerReport | None:
    """The report left behind by the last planner call, when the planner keeps one."""
    report = getattr(decider, "last_report", None)
    return report if isinstance(report, PlannerReport) else None


def _accepted_count(receipts: tuple[Receipt, ...]) -> int:
    return sum(1 for receipt in receipts if receipt.accepted)


def _enemy_damage(events: tuple[Event, ...], own_ids: frozenset[str],
                  side: str) -> int:
    """Hits and kills on the other side; own missiles being removed do not count."""
    return sum(
        1 for event in events
        if event.kind in {"hit", "killed"}
        and not _is_own(event.actor_id, own_ids, side)
        and not _is_own_weapon(event.actor_id, own_ids)
    )


def _planner_telemetry(
    report: PlannerReport | None, *, arbiter_mode: str | None = None
) -> dict:
    """Map a planner report onto the per-cycle log fields.

    Without a report the cycle was planned by the deterministic rule planner: it
    did not call a model, so status is ``skipped_rule_only`` and latency is zero
    rather than unknown.
    """
    if report is None:
        return {
            "planner_status": "skipped_rule_only",
            "planner_latency_ms": 0.0,
            "executed_source": (
                "rule_only" if arbiter_mode == "rule_only" else "rule_fallback"
            ),
            "arbiter_triggered": False,
            "arbiter_tier": "none",
            "arbiter_reason": None,
            "arbiter_action": "none",
            "llm_prompt_tokens": None,
            "llm_completion_tokens": None,
        }
    triggered = bool(report.arbiter_triggered)
    action = "none"
    if triggered:
        if report.source == "timeout_dropped":
            action = "timeout_drop"
        elif report.arbiter_tier == "L2_time_budget":
            action = "timeout_fallback"
        else:
            action = "fallback_full_plan"
    return {
        "planner_status": report.status,
        "planner_latency_ms": report.latency_ms,
        "executed_source": report.source,
        "arbiter_triggered": triggered,
        "arbiter_tier": report.arbiter_tier if triggered else "none",
        "arbiter_reason": report.arbiter_reason if triggered else None,
        "arbiter_action": action,
        "llm_prompt_tokens": report.prompt_tokens,
        "llm_completion_tokens": report.completion_tokens,
    }


def _mission_telemetry(receipts: tuple[Receipt, ...], activity: int,
                       mission_status: MissionStatus | None) -> dict:
    """Fields shared by the three mission-layer (non-planner) exit paths."""
    return {
        "planner_status": "skipped_mission_rtb",
        "planner_latency_ms": 0.0,
        "executed_source": "mission_rtb",
        "arbiter_triggered": False,
        "arbiter_tier": "none",
        "arbiter_reason": None,
        "xio_calls_total": activity,
        "xio_calls_accepted": _accepted_count(receipts),
        "mission_targets_alive": (
            None if mission_status is None else mission_status.remaining_targets
        ),
    }


def _rtb_decision(observation: Observation, situation: Situation) -> DecisionResult:
    plan_id = f"plan-{observation.observation_id}-mission-rtb"
    plan = Plan(
        schema_version="plan-v1",
        plan_id=plan_id,
        observation_id=observation.observation_id,
        intent="return_to_base",
        steps=(PlanStep("step-1", "return_to_base", None, {}),),
        knowledge_refs=(),
        rationale_summary="Mission layer requested RTB after ammunition exhaustion",
        created_at_utc=utc_now(),
    )
    candidate = CandidatePlan("rtb", plan, 0.0, plan.rationale_summary)
    return DecisionResult(
        schema_version="decision-v1",
        run_id=situation.run_id,
        observation_id=observation.observation_id,
        situation_source=situation.source,
        selected_plan_id=plan_id,
        candidates=(candidate,),
    )


class ReactLoop:
    def __init__(
        self,
        gateway: ReactGateway,
        decider: Callable[[Situation], DecisionResult] | None = None,
        *,
        max_cycles: int = 3,
        advance_seconds: int = 2,
        max_actions_per_cycle: int = 3,
        memory: SharedMemory | None = None,
        memory_decider: Callable[[Situation, dict], DecisionResult] | None = None,
        executor: Callable[[DecisionResult, Situation, Observation], ExecutionResult] | None = None,
        mission: MissionTracker | None = None,
        replan: Callable[[Situation], DecisionResult] | None = None,
        l3_replan: Callable[[Situation], DecisionResult] | None = None,
        arbiter: SafetyArbiter | None = None,
    ):
        if max_cycles < 1:
            raise ValueError("max_cycles must be >= 1")
        if advance_seconds < 1:
            raise ValueError("advance_seconds must be >= 1")
        if max_actions_per_cycle < 1:
            raise ValueError("max_actions_per_cycle must be >= 1")
        self.gateway = gateway
        self.decider = decider or decide
        self.max_cycles = max_cycles
        self.advance_seconds = advance_seconds
        self.max_actions_per_cycle = max_actions_per_cycle
        self.memory = memory
        self.memory_decider = memory_decider
        raw_strict = (
            arbiter is not None
            and getattr(arbiter.config, "mode", None) == "raw_llm"
        )
        if executor is not None:
            self.executor = executor
        elif max_actions_per_cycle == 3 and not raw_strict:
            self.executor = execute_decision
        else:
            self.executor = partial(
                execute_decision,
                max_steps=max_actions_per_cycle,
                strict_platform=raw_strict,
            )
        # Called when the chosen plan cannot be turned into actions at all, e.g.
        # the model names a platform that cannot move or a weapon that platform
        # does not carry. The paper's Algorithm 1 calls this "re-plan on failure".
        self.replan = replan
        self.l3_replan = l3_replan or replan
        self.mission = mission
        # The arbiter owns L1/L2/L3 policy; the loop only tells it what happened
        # and obeys the verdict. Passing None keeps the historical behaviour.
        self.arbiter = arbiter
        self._pending_takeover: tuple[str, str] | None = None
        self._track_targets: dict[str, str] = {}
        self._dead_targets: set[str] = set()
        self._pending_tracks: dict[str, int] = {}
        self._pending_targets: dict[str, int] = {}
        self._exhausted_weapons: set[tuple[str, str]] = set()
        self._current_cycle = 0
        # A cycle in which every action was rejected is not automatically the end
        # of the mission: tracks of already-destroyed targets keep being offered
        # until the observation catches up. Tolerate a few before giving up.
        self._consecutive_rejections = 0
        self.max_consecutive_rejections = 3

    def _merge_receipt_updates(self, receipts: tuple[Receipt, ...]) -> tuple[Receipt, ...]:
        pop = getattr(self.gateway, "pop_receipt_updates", None)
        if pop is None:
            return receipts
        updates = {item.action_id: item for item in pop()}
        if not updates:
            return receipts
        return tuple(updates.get(item.action_id, item) for item in receipts)

    def _suppress_pending_targets(self, actions, observation, cycle):
        """Drop fire orders that the current observation cannot justify.

        Three cases used to reach the gateway and come back rejected, which the
        loop then counted towards ALL_ACTIONS_REJECTED:

        * the track no longer exists in the observation;
        * the track points at a platform already recorded as destroyed (a fresh
          track id for a dead target is not covered by ``_prune_dead_tracks``,
          whose mapping is learned from track events);
        * the same target was already shot at within the last three cycles.
        """
        result = []
        seen: set[str] = set()
        by_id = {track.track_id: track for track in observation.tracks}
        for action in actions:
            if action.tool_id == "FIRE":
                track = by_id.get(action.arguments.get("track_id") or "")
                if track is None:
                    continue
                target = track.target_id
                if target:
                    if target in self._dead_targets or target in seen:
                        continue
                    since = self._pending_targets.get(target)
                    if since is not None and cycle - since < 3:
                        continue
                    seen.add(target)
            result.append(action)
        return result

    def _remember_targets(self, events: tuple[Event, ...],
                          own_ids: frozenset[str], side: str) -> None:
        for event in events:
            if event.kind == "track" and event.target_id:
                match = re.search(r"track=([^\s;]+)", event.detail or "")
                if match:
                    self._track_targets[match.group(1)] = event.target_id
            elif event.kind in {"hit", "missed", "killed", "track_dropped"}:
                target = event.target_id or event.actor_id
                if target:
                    self._pending_targets.pop(target, None)
                    self._pending_tracks = {
                        track: since for track, since in self._pending_tracks.items()
                        if self._track_targets.get(track) != target
                    }
                if event.kind == "killed" and target:
                    if (not _is_own(target, own_ids, side)
                            and not _is_own_weapon(target, own_ids)):
                        self._dead_targets.add(target)

    def _prune_dead_tracks(self, situation: Situation) -> Situation:
        kept = tuple(
            track for track in situation.tracks
            if (self._track_targets.get(track.track_id) not in self._dead_targets
                and not (
                    track.track_id in self._pending_tracks
                    and self._current_cycle - self._pending_tracks[track.track_id] < 2
                ))
        )
        if len(kept) == len(situation.tracks):
            return situation
        return replace(situation, tracks=kept)

    def run(self) -> ReactResult:
        steps: list[ReactStep] = []
        failure: str | None = None
        status = "failed"
        for cycle in range(1, self.max_cycles + 1):
            self._current_cycle = cycle
            for track, since in list(self._pending_tracks.items()):
                if cycle - since > 6:
                    del self._pending_tracks[track]
            for target, since in list(self._pending_targets.items()):
                if cycle - since > 6:
                    del self._pending_targets[target]
            if self.gateway.is_terminal() and steps:
                failure = "TERMINAL_WITHOUT_SUCCESS"
                break
            observation = self.gateway.observe()
            if self._exhausted_weapons:
                patched_platforms = []
                for plat in observation.own_platforms:
                    patched_weapons = tuple(
                        replace(w, remaining=0)
                        if (plat.platform_id, w.weapon_id) in self._exhausted_weapons
                        else w
                        for w in plat.weapons
                    )
                    patched_platforms.append(replace(plat, weapons=patched_weapons))
                observation = replace(observation, own_platforms=tuple(patched_platforms))
            for trk in observation.tracks:
                if trk.target_id:
                    self._track_targets[trk.track_id] = trk.target_id
            situation = perceive(observation)
            situation = self._prune_dead_tracks(situation)
            own_ids = _own_platform_ids(observation)
            side = situation.side
            if (self.mission is not None
                    and self.mission.last_status is not None
                    and self.mission.last_status.phase == "RTB"):
                if self._pending_tracks:
                    # Let already-fired missiles resolve before declaring RTB.
                    events = tuple(self.gateway.advance(self.advance_seconds))
                    receipts = ()
                    effect = _action_effect(events, receipts, own_ids, side)
                    self._remember_targets(events, own_ids, side)
                    mission_status = self.mission.update(
                        observation, events, situation
                    )
                    completed = mission_status.success and effect != "own_loss"
                    steps.append(ReactStep(
                        cycle=cycle,
                        observation_id=observation.observation_id,
                        observation=observation,
                        situation=situation,
                        decision=_rtb_decision(observation, situation),
                        execution=ExecutionResult("plan-pending-fire-drain", ()),
                        receipts=receipts,
                        events=events,
                        outcome="success" if completed else "retry",
                        failure=None,
                        cycle_outcome="success" if completed else "retry",
                        action_effect=effect,
                        mission_success=completed,
                        mission_phase=mission_status.phase,
                        **_mission_telemetry(receipts, 0, mission_status),
                    ))
                    if self.memory is not None:
                        self.memory.append_step(steps[-1])
                    if completed:
                        status = "success"
                        failure = None
                        break
                    continue
                decision = _rtb_decision(observation, situation)
                try:
                    execution = self.executor(decision, situation, observation)
                    actions = execution.actions[: self.max_actions_per_cycle]
                    receipts = tuple(self.gateway.submit(action) for action in actions)
                    events = tuple(self.gateway.advance(self.advance_seconds))
                    receipts = self._merge_receipt_updates(receipts)
                    effect = _action_effect(events, receipts, own_ids, side)
                    self._remember_targets(events, own_ids, side)
                    mission_status = self.mission.update(
                        observation, events, situation
                    )
                    completed = mission_status.success and effect != "own_loss"
                    if completed:
                        outcome = "success"
                        status = "success"
                        failure = None
                    else:
                        outcome = "terminal"
                        # Never invent a reason: an unspecified terminal state is
                        # reported as such instead of being blamed on ammunition.
                        failure = (
                            mission_status.failure_reason
                            or f"MISSION_TERMINAL:{mission_status.phase}"
                        )
                    steps.append(ReactStep(
                        cycle=cycle,
                        observation_id=observation.observation_id,
                        observation=observation,
                        situation=situation,
                        decision=decision,
                        execution=execution,
                        receipts=receipts,
                        events=events,
                        outcome=outcome,
                        failure=failure,
                        cycle_outcome=outcome,
                        action_effect=effect,
                        mission_success=completed,
                        mission_phase=mission_status.phase,
                        **_mission_telemetry(receipts, len(actions), mission_status),
                    ))
                    if self.memory is not None:
                        self.memory.append_step(steps[-1])
                except ValueError as exc:
                    failure = f"RTB_EXECUTION_ERROR:{exc}"
                break
            # An L1/L3 takeover was decided at the end of the previous cycle, so
            # this cycle is planned by the rules. Anything earlier would be
            # dishonest: the orders of the triggering cycle were already sent.
            takeover = self._pending_takeover
            self._pending_takeover = None
            if self.arbiter is not None:
                note = self.arbiter.take_note()
                if note and self.memory is not None:
                    # Injected once, then visible to the planner through
                    # SharedMemory.summary() from the following cycle on.
                    self.memory.note(note)
            arbiter_mode = (
                self.arbiter.config.mode if self.arbiter is not None else None
            )
            if takeover is not None and self.replan is not None:
                tier, reason = takeover
                if tier == "L3_tactical_stagnation" and self.l3_replan is not None:
                    decision = self.l3_replan(situation)
                    t_action = "l3_closing_takeover"
                    if self.arbiter is not None:
                        self.arbiter.reset_after_takeover(cooldown_cycles=2)
                else:
                    decision = self.replan(situation)
                    t_action = "replan_full_plan"
                telemetry = {
                    "planner_status": "skipped_rule_only",
                    "planner_latency_ms": 0.0,
                    "executed_source": "rule_replan",
                    "arbiter_triggered": True,
                    "arbiter_tier": tier,
                    "arbiter_reason": reason,
                    "arbiter_action": t_action,
                    "llm_prompt_tokens": None,
                    "llm_completion_tokens": None,
                }
            elif self.memory is not None and self.memory_decider is not None:
                decision = self.memory_decider(situation, self.memory.summary())
                telemetry = _planner_telemetry(
                    _planner_report(self.memory_decider), arbiter_mode=arbiter_mode
                )
            else:
                decision = self.decider(situation)
                telemetry = _planner_telemetry(
                    _planner_report(self.decider), arbiter_mode=arbiter_mode
                )
            if (
                takeover is None
                and self.arbiter is not None
                and telemetry.get("arbiter_triggered")
            ):
                self.arbiter.record_trigger(Arbitration(
                    True,
                    str(telemetry.get("arbiter_tier") or "L1_syntax_contract"),
                    str(telemetry.get("arbiter_reason") or "planner_fallback"),
                ))
            replanned = takeover is not None and self.replan is not None
            l2_replaced = False
            if self.arbiter is not None:
                verdict = self.arbiter.latency_exceeded(
                    cycle, float(telemetry.get("planner_latency_ms") or 0.0),
                )
                if verdict.triggered:
                    # PlannerProbe may already have enforced the deadline. Do
                    # not run the rule planner a second time for that same event.
                    probe_replaced = (
                        telemetry["executed_source"] in {"rule_fallback", "timeout_dropped"}
                        and telemetry["arbiter_tier"] == verdict.tier
                    )
                    if probe_replaced:
                        l2_replaced = True
                    elif self.arbiter.config.l2_hard_takeover and self.replan is not None:
                        decision = self.replan(situation)
                        replanned = True
                        l2_replaced = True
                        telemetry["executed_source"] = "rule_replan"
                        telemetry["arbiter_action"] = "timeout_fallback"
                        self.arbiter.record_trigger(verdict)
                    elif self.arbiter.config.l2_drop_on_timeout:
                        decision = noop_decision(situation, reason="latency_exceeded")
                        l2_replaced = True
                        telemetry["executed_source"] = "timeout_dropped"
                        telemetry["arbiter_action"] = "timeout_drop"
                        self.arbiter.record_trigger(verdict)
                    # With neither policy, keep the historical marked-only path.
                    if l2_replaced or not telemetry.get("arbiter_triggered"):
                        if not probe_replaced and not l2_replaced:
                            self.arbiter.record_trigger(verdict)
                        telemetry = dict(
                            telemetry,
                            arbiter_triggered=True,
                            arbiter_tier=verdict.tier,
                            arbiter_reason=verdict.reason,
                        )
            if takeover is None and not l2_replaced and self.arbiter is not None:
                # L1 pre-submission contract: prune invalid steps first when valid
                # LLM steps remain; escalate to full rule re-plan only when empty.
                filtered = self.arbiter.filter_plan(
                    decision, situation, observation,
                    max_steps=self.max_actions_per_cycle,
                )
                telemetry["steps_proposed"] = filtered.proposed_steps
                telemetry["steps_pruned"] = filtered.pruned_steps
                if filtered.arbitration.triggered:
                    self.arbiter.record_trigger(filtered.arbitration)
                    if filtered.action == "prune_invalid_steps":
                        decision = filtered.decision
                        telemetry = dict(
                            telemetry,
                            executed_source="llm_pruned",
                            arbiter_triggered=True,
                            arbiter_tier=filtered.arbitration.tier,
                            arbiter_reason=filtered.arbitration.reason,
                            arbiter_action="prune_invalid_steps",
                        )
                    else:
                        if self.replan is not None:
                            decision = self.replan(situation)
                            replanned = True
                            telemetry["executed_source"] = "rule_replan"
                        telemetry = dict(
                            telemetry,
                            arbiter_triggered=True,
                            arbiter_tier=filtered.arbitration.tier,
                            arbiter_reason=filtered.arbitration.reason,
                            arbiter_action="replan_full_plan",
                        )
            try:
                # A no-op plan carries no step on purpose: running it through the
                # executor would either raise INVALID_STEP_COUNT or turn it into a
                # real HOLD order, and neither is what "advance an empty cycle"
                # means. Nothing is submitted; the clock still moves.
                if is_noop_decision(decision):
                    execution = ExecutionResult(decision.selected_plan_id, ())
                else:
                    execution = self.executor(decision, situation, observation)
            except ValueError as exc:
                if self.replan is None:
                    if arbiter_mode == "raw_llm":
                        # Symmetric raw_llm semantics: an unexecutable model step
                        # advances one no-op cycle instead of aborting the whole run.
                        execution = ExecutionResult(decision.selected_plan_id, ())
                        telemetry = dict(
                            telemetry,
                            planner_status=(
                                "schema_error"
                                if telemetry.get("planner_status") == "ok"
                                else telemetry.get("planner_status")
                            ),
                            executed_source="noop_on_raw_fail",
                            arbiter_triggered=False,
                            arbiter_tier="none",
                            arbiter_reason=None,
                            arbiter_action="none",
                        )
                    else:
                        failure = f"EXECUTION_ERROR:{exc}"
                else:
                    try:
                        decision = self.replan(situation)
                        execution = self.executor(decision, situation, observation)
                        replanned = True
                        if self.arbiter is not None:
                            self.arbiter.record_trigger(Arbitration(
                                True, "L1_syntax_contract", "plan_not_executable", str(exc)
                            ))
                        # L1: the model's plan parsed but was not executable
                        # (unknown platform, un-carried weapon, impossible move).
                        telemetry = dict(
                            telemetry,
                            executed_source="rule_replan",
                            arbiter_triggered=True,
                            arbiter_tier="L1_syntax_contract",
                            arbiter_reason="plan_not_executable",
                            arbiter_action="replan_full_plan",
                        )
                    except ValueError as inner:
                        failure = f"EXECUTION_ERROR:{inner}"
                if failure is not None:
                    steps.append(ReactStep(
                        cycle=cycle,
                        observation_id=observation.observation_id,
                        observation=observation,
                        situation=situation,
                        decision=decision,
                        execution=ExecutionResult(decision.selected_plan_id, ()),
                        receipts=(),
                        events=(),
                        outcome="rejected",
                        failure=failure,
                        cycle_outcome="rejected",
                        action_effect="none",
                        mission_success=False,
                        **telemetry,
                    ))
                    if self.memory is not None:
                        self.memory.append_step(steps[-1])
                    break
            actions = execution.actions[: self.max_actions_per_cycle]
            actions = self._suppress_pending_targets(actions, observation, cycle)
            receipts = tuple(self.gateway.submit(action) for action in actions)
            for action, receipt in zip(actions, receipts):
                if (
                    action.tool_id == "FIRE"
                    and not receipt.accepted
                    and receipt.reason == "INSUFFICIENT_AMMUNITION"
                ):
                    pid = action.arguments.get("platform_id")
                    wid = action.arguments.get("weapon_id")
                    if pid and wid:
                        self._exhausted_weapons.add((str(pid), str(wid)))
                if action.tool_id == "FIRE" and receipt.accepted:
                    track = next(
                        (item for item in observation.tracks
                         if item.track_id == action.arguments.get("track_id")),
                        None,
                    )
                    if track is not None and track.target_id:
                        self._pending_targets[track.target_id] = cycle
            for action in actions:
                if action.tool_id == "FIRE":
                    track = action.arguments.get("track_id")
                    if track:
                        self._pending_tracks[track] = cycle
            events = tuple(self.gateway.advance(self.advance_seconds))
            receipts = self._merge_receipt_updates(receipts)
            effect = _action_effect(events, receipts, own_ids, side)
            self._remember_targets(events, own_ids, side)
            # Return-to-base is the paper's terminal task: once the gateway
            # accepts it the platform is going home, and any later movement
            # order is a contradiction (the backend would reject it with
            # PLATFORM_UNAVAILABLE). Ending here keeps that from being reported
            # as ALL_ACTIONS_REJECTED.
            returned = any(
                action.tool_id == "RTB" and receipt.accepted
                for action, receipt in zip(actions, receipts)
            )
            if _rejected(receipts) and self._pending_tracks:
                # The current action was rejected, but earlier missiles are
                # still in flight. Give them one more cycle to resolve.
                extra = tuple(self.gateway.advance(self.advance_seconds))
                events = events + extra
                effect = _action_effect(events, receipts, own_ids, side)
                self._remember_targets(extra, own_ids, side)
            mission_status: MissionStatus | None = None
            if self.mission is not None:
                mission_status = self.mission.update(observation, events, situation)
                mission = mission_status.success and effect != "own_loss"
            else:
                mission = (
                    _mission_success(events, own_ids, side)
                    and effect != "own_loss"
                )
            # "Consecutive" has to mean consecutive. The counter used to be
            # cumulative, so three scattered rejections over a long run ended a
            # mission that was still progressing (8v8 calibration seed 6,
            # 2026-11-16: rejected at cycles 4, 7 and 11 -> ALL_ACTIONS_REJECTED
            # with one target left). Any cycle that got an order through, or that
            # sent nothing at all, breaks the streak.
            all_rejected = _rejected(receipts)
            if not all_rejected:
                self._consecutive_rejections = 0

            if mission:
                outcome = "success"
                status = "success"
            elif returned:
                outcome = "rtb"
                status = "rtb"
                failure = None
            elif effect == "own_loss":
                outcome = "terminal"
                failure = "OWN_PLATFORM_KILLED"
            elif mission_status is not None and mission_status.terminal and mission_status.phase == "RTB":
                # Let the next cycle issue the safety RTB action.
                outcome = "retry"
            elif mission_status is not None and mission_status.terminal:
                outcome = "terminal"
                failure = mission_status.failure_reason or "MISSION_FAILED"
            elif all_rejected:
                self._consecutive_rejections += 1
                if self._consecutive_rejections >= self.max_consecutive_rejections:
                    outcome = "rejected"
                    failure = "ALL_ACTIONS_REJECTED"
                else:
                    outcome = "retry"
            elif self.gateway.is_terminal():
                outcome = "terminal"
                failure = "TERMINAL_WITHOUT_SUCCESS"
            else:
                outcome = "retry"

            damage = _enemy_damage(events, own_ids, side)
            if self.arbiter is not None:
                # L1, gateway half: a cycle whose every order was refused moved
                # nothing forward, whatever the plan looked like.
                verdict = self.arbiter.xio_rejected(
                    cycle, len(actions), _accepted_count(receipts),
                )
                if verdict.triggered:
                    self.arbiter.record_trigger(verdict)
                    telemetry = dict(
                        telemetry,
                        arbiter_triggered=True,
                        arbiter_tier=verdict.tier,
                        arbiter_reason=verdict.reason,
                        arbiter_action="schedule_next_replan",
                    )
                    if self.replan is not None:
                        self._pending_takeover = (verdict.tier, verdict.reason)
                # L3: orders that were accepted can still be pointless.
                context = build_context(
                    cycle=cycle,
                    situation=situation,
                    observation=observation,
                    mission_status=mission_status,
                    actions=actions,
                    receipts=receipts,
                    enemy_damage_events=damage,
                )
                stagnation = self.arbiter.evaluate(context)
                if stagnation.triggered and not telemetry.get("arbiter_triggered"):
                    telemetry = dict(
                        telemetry,
                        arbiter_triggered=True,
                        arbiter_tier=stagnation.tier,
                        arbiter_reason=stagnation.reason,
                        arbiter_action="schedule_next_replan",
                    )
                    if self.replan is not None or self.l3_replan is not None:
                        self._pending_takeover = (
                            stagnation.tier, stagnation.reason,
                        )

            steps.append(ReactStep(
                cycle=cycle,
                observation_id=observation.observation_id,
                observation=observation,
                situation=situation,
                decision=decision,
                execution=execution,
                receipts=receipts,
                events=events,
                outcome=outcome,
                failure=failure,
                cycle_outcome=outcome,
                action_effect=effect,
                mission_success=mission,
                mission_phase=None if mission_status is None else mission_status.phase,
                replanned=replanned,
                xio_calls_total=len(actions),
                xio_calls_accepted=_accepted_count(receipts),
                mission_targets_alive=(
                    None if mission_status is None
                    else mission_status.remaining_targets
                ),
                enemy_damage_events=damage,
                **telemetry,
            ))
            if self.memory is not None:
                self.memory.append_step(steps[-1])
            if outcome in {"success", "rejected", "terminal", "rtb"}:
                break
        # A deliberate RTB end is not a cycle-budget failure.
        if status == "failed" and failure is None:
            failure = "MAX_CYCLES_EXHAUSTED"
        return ReactResult(
            schema_version="react-v1",
            run_id=steps[0].situation.run_id if steps else "",
            status=status,
            cycles=tuple(steps),
            failure=failure,
            mission_success=status == "success",
            mission_phase=steps[-1].mission_phase if steps else None,
        )
