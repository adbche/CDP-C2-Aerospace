"""Planner telemetry and the deterministic takeover around a high-level planner.

Why this exists
---------------
The pilot matrix knew only two facts about a model failure: "fallback used" per
run and "replan count" per run. Neither says *which* cycle broke, *why*, or how
long the request took, so a paper cannot report a per-cycle failure rate. And
``raw_llm`` — the configuration that must show what the bare model does — was not
expressible at all: the wrapper that rescued a bad answer was always installed.

``PlannerProbe`` is the smallest object that makes both measurable:

* it records one :class:`PlannerReport` per call (status, latency, source,
  takeover tier and reason);
* it can rescue a failed call with the deterministic rule planner
  (``fallback``), with a no-op cycle (``noop_on_failure``), or not at all
  (neither option set: the exception propagates, which is what ``raw_llm``
  needs when it is *not* asked to stay alive).

This is not the whole arbiter: the tactical picture (L3) and the plan contract
(L1) live in ``command_agent/arbiter.py``, which reuses the report vocabulary
defined here. What is enforced here is the L2 budget: an optional wall-clock
deadline around the planner call, because a cycle that waits forever is a cycle
with no order in it.
"""

from __future__ import annotations

import concurrent.futures
import inspect
import socket
import time
from dataclasses import dataclass
from typing import Any, Callable

from command_agent.decision import CandidatePlan, DecisionResult
from command_agent.domain import Plan, utc_now
from command_agent.perception import Situation

NOOP_INTENT = "noop_hold"

#: Errors the planner layer can raise, mapped to the report vocabulary and to the
#: takeover tier that a full arbiter would use for them.
#: Unparseable output is a JSON error; parseable output that names the wrong
#: entity or breaks the candidate schema is a schema error. Keeping them apart
#: matters: "the model cannot produce JSON" and "the model invents track ids" ask
#: for different fixes.
_JSON_ERRORS = ("DEEPSEEK_INVALID_JSON", "DEEPSEEK_DECISION_NOT_OBJECT")
_SCHEMA_ERRORS = (
    "DEEPSEEK_INVALID_CANDIDATES", "DEEPSEEK_INVALID_CANDIDATE",
    "DEEPSEEK_INVALID_STEPS", "DEEPSEEK_INVALID_STEP",
    "DEEPSEEK_INVALID_PARAMETERS", "DEEPSEEK_INVALID_KNOWLEDGE_REFS",
    "DEEPSEEK_UNKNOWN_CANDIDATE", "DEEPSEEK_DUPLICATE_CANDIDATE",
    "DEEPSEEK_UNKNOWN_SKILL", "DEEPSEEK_UNKNOWN_TRACK",
    "DEEPSEEK_UNKNOWN_PLATFORM", "DEEPSEEK_MEMORY_TARGET",
)


@dataclass(frozen=True)
class PlannerReport:
    """What one planner call actually did."""

    status: str
    latency_ms: float
    source: str
    arbiter_triggered: bool = False
    arbiter_tier: str = "none"
    arbiter_reason: str | None = None
    error: str | None = None
    model_resolved: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class EmptyPlanError(ValueError):
    """The planner answered, but with no executable step."""

    def __init__(self) -> None:
        super().__init__("PLANNER_EMPTY_PLAN")


class PlannerBudgetExceeded(TimeoutError):
    """L2: the planner did not answer inside the cycle's wall-clock budget."""

    def __init__(self, budget_ms: float) -> None:
        super().__init__(f"PLANNER_BUDGET_EXCEEDED:{budget_ms:.0f}ms")
        self.budget_ms = budget_ms


def classify_planner_error(exc: BaseException) -> tuple[str, str, str]:
    """``(planner_raw_status, arbiter_tier, arbiter_reason)`` for one failure."""
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, (TimeoutError, socket.timeout)) or "timed out" in text.lower():
        return "api_timeout", "L2_time_budget", "latency_exceeded"
    if isinstance(exc, EmptyPlanError) or "PLANNER_EMPTY_PLAN" in text:
        return "empty_plan", "L1_syntax_contract", "empty_plan"
    if any(token in text for token in _JSON_ERRORS):
        return "json_error", "L1_syntax_contract", "invalid_json"
    if any(token in text for token in _SCHEMA_ERRORS):
        return "schema_error", "L1_syntax_contract", "invalid_schema"
    if isinstance(exc, ValueError):
        return "schema_error", "L1_syntax_contract", "invalid_schema"
    return "api_error", "L1_syntax_contract", "api_error"


def _call(fn: Callable, situation: Situation, memory: dict | None,
          knowledge_hits) -> Any:
    """Call ``fn`` with as many of the three arguments as it accepts."""
    try:
        parameter_count = sum(
            1 for parameter in inspect.signature(fn).parameters.values()
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )
        has_varargs = any(
            parameter.kind == inspect.Parameter.VAR_POSITIONAL
            for parameter in inspect.signature(fn).parameters.values()
        )
    except (TypeError, ValueError):
        return fn(situation, memory, knowledge_hits)
    if has_varargs:
        return fn(situation, memory, knowledge_hits)
    arguments = (situation, memory, knowledge_hits)[:max(1, parameter_count)]
    return fn(*arguments)


def _has_executable_step(decision: DecisionResult) -> bool:
    selected = next(
        (item for item in decision.candidates
         if item.plan.plan_id == decision.selected_plan_id),
        None,
    )
    if selected is None:
        return False
    return bool(selected.plan.steps)


def noop_decision(situation: Situation, reason: str = "planner_failed") -> DecisionResult:
    """A plan that asks for nothing: the cycle still advances, nothing is sent."""
    plan_id = f"plan-{situation.observation_id}-noop"
    plan = Plan(
        schema_version="plan-v1",
        plan_id=plan_id,
        observation_id=situation.observation_id,
        intent=NOOP_INTENT,
        steps=(),
        knowledge_refs=(),
        rationale_summary=f"No-op cycle: {reason}",
        created_at_utc=utc_now(),
    )
    candidate = CandidatePlan("noop", plan, 0.0, plan.rationale_summary)
    return DecisionResult(
        schema_version="decision-v1",
        run_id=situation.run_id,
        observation_id=situation.observation_id,
        situation_source=situation.source,
        selected_plan_id=plan_id,
        candidates=(candidate,),
    )


def is_noop_decision(decision: DecisionResult) -> bool:
    """True when the plan deliberately carries no step (executor must be skipped)."""
    selected = next(
        (item for item in decision.candidates
         if item.plan.plan_id == decision.selected_plan_id),
        None,
    )
    return selected is not None and selected.plan.intent == NOOP_INTENT and not selected.plan.steps


class PlannerProbe:
    """Wrap one planner callable and report what happened on every call."""

    def __init__(
        self,
        primary: Callable,
        *,
        fallback: Callable | None = None,
        noop_on_failure: bool = False,
        budget_ms: float | None = None,
        fallback_on_timeout: bool = True,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.primary = primary
        self.fallback = fallback
        self.noop_on_failure = noop_on_failure
        self.fallback_on_timeout = fallback_on_timeout
        # L2. Two mechanisms, because they fail differently: the provider's own
        # socket timeout catches a stalled HTTP read, and this deadline catches
        # everything else (a hung planner, a slow DNS, a proxy that answers
        # nothing). Only the deadline can turn "still waiting" into an order.
        self.budget_ms = None if budget_ms is None else float(budget_ms)
        self.clock = clock
        self.last_report: PlannerReport | None = None
        self.used_fallback = False
        self.last_error: str | None = None
        self.fallback_count = 0
        self.noop_count = 0
        self.planner_calls = 0
        self.resolved_model: str | None = None
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._retired_executors: list[concurrent.futures.ThreadPoolExecutor] = []

    def _extract_agent_telemetry(self) -> tuple[str | None, int | None, int | None]:
        owner = getattr(self.primary, "__self__", None) or self.primary
        model = (
            getattr(owner, "thread_model_resolved", None)
            or getattr(owner, "last_model_resolved", None)
            or getattr(self.primary, "last_model_resolved", None)
        )
        if model:
            self.resolved_model = str(model)
        usage = (
            getattr(owner, "thread_usage", None)
            or getattr(owner, "last_usage", None)
            or getattr(self.primary, "last_usage", None)
        )
        p_tok = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        c_tok = usage.get("completion_tokens") if isinstance(usage, dict) else None
        return model or self.resolved_model, p_tok, c_tok

    def __call__(self, situation: Situation, memory: dict | None = None,
                 knowledge_hits=None) -> DecisionResult:
        started = self.clock()
        self.planner_calls += 1
        try:
            decision = self._call_primary(situation, memory, knowledge_hits)
            latency_ms = self._elapsed_ms(started)
            if not _has_executable_step(decision):
                raise EmptyPlanError()
        except Exception as exc:  # noqa: BLE001 - every failure is data here
            latency_ms = self._elapsed_ms(started)
            return self._handle_failure(exc, latency_ms, situation, memory,
                                        knowledge_hits)
        model, p_tok, c_tok = self._extract_agent_telemetry()
        self.last_report = PlannerReport(
            status="ok",
            latency_ms=latency_ms,
            source="llm",
            model_resolved=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )
        return decision

    def _call_primary(self, situation: Situation, memory: dict | None,
                      knowledge_hits) -> Any:
        if self.budget_ms is None:
            return _call(self.primary, situation, memory, knowledge_hits)
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="planner-budget",
            )
        future = self._executor.submit(
            _call, self.primary, situation, memory, knowledge_hits,
        )
        try:
            return future.result(timeout=self.budget_ms / 1000.0)
        except TimeoutError as exc:
            # A worker that never returns cannot be killed; rotate the single-worker
            # executor immediately so subsequent cycles never queue behind it.
            future.cancel()
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._retired_executors.append(self._executor)
            self._executor = None
            raise PlannerBudgetExceeded(self.budget_ms) from exc

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        for retired in self._retired_executors:
            retired.shutdown(wait=False, cancel_futures=True)
        self._retired_executors.clear()

    def _handle_failure(self, exc: BaseException, latency_ms: float,
                        situation: Situation, memory: dict | None,
                        knowledge_hits) -> DecisionResult:
        status, tier, reason = classify_planner_error(exc)
        self.last_error = f"{type(exc).__name__}: {exc}"
        model, p_tok, c_tok = self._extract_agent_telemetry()
        if self.fallback is not None and (
            status != "api_timeout" or self.fallback_on_timeout
        ):
            self.used_fallback = True
            self.fallback_count += 1
            decision = _call(self.fallback, situation, memory, knowledge_hits)
            self.last_report = PlannerReport(
                status=status,
                latency_ms=latency_ms,
                source="rule_fallback",
                arbiter_triggered=True,
                arbiter_tier=tier,
                arbiter_reason=reason,
                error=self.last_error,
                model_resolved=model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )
            return decision
        if self.noop_on_failure:
            self.noop_count += 1
            deadline_drop = status == "api_timeout" and self.budget_ms is not None
            self.last_report = PlannerReport(
                status=status,
                latency_ms=latency_ms,
                source="timeout_dropped" if deadline_drop else "noop_on_raw_fail",
                arbiter_triggered=deadline_drop,
                arbiter_tier=tier if deadline_drop else "none",
                arbiter_reason=reason if deadline_drop else None,
                error=self.last_error,
                model_resolved=model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )
            return noop_decision(situation, reason=status)
        self.last_report = PlannerReport(
            status=status,
            latency_ms=latency_ms,
            source="llm",
            error=self.last_error,
            model_resolved=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )
        raise exc

    def _elapsed_ms(self, started: float) -> float:
        return round(max(0.0, (self.clock() - started) * 1000.0), 3)


class MemoryAwarePlanner:
    """Adapter that hands the shared-memory summary to the planner.

    ``ReactLoop`` already has a ``memory_decider`` hook; the hook must not hide
    the planner's telemetry, or a memory-enabled run would look like a run whose
    planner never ran.
    """

    def __init__(self, decider: Callable):
        self.decider = decider

    @property
    def last_report(self):
        return getattr(self.decider, "last_report", None)

    @property
    def used_fallback(self) -> bool:
        return bool(getattr(self.decider, "used_fallback", False))

    @property
    def last_error(self):
        return getattr(self.decider, "last_error", None)

    @property
    def resolved_model(self):
        return getattr(self.decider, "resolved_model", None)

    def __call__(self, situation: Situation, summary: dict | None = None):
        return self.decider(situation, summary)
