"""Shared memory v1: append-only cycle records for the ReACT loop.

The memory stores only the agent-visible cycle summary: selected plan, actions,
receipts, events and outcome.  It does not store blue-side ground truth and it
does not mutate simulation state.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from command_agent.react import ReactStep


@dataclass(frozen=True)
class MemoryRecord:
    schema_version: str
    run_id: str
    cycle: int
    observation_id: str
    sim_time_s: float
    selected_plan_id: str
    intent: str
    skills: tuple[str, ...]
    target_ids: tuple[str, ...]
    weapon_ids: tuple[str, ...]
    action_ids: tuple[str, ...]
    accepted_actions: int
    rejected_actions: int
    observed_receipts: int
    event_kinds: tuple[str, ...]
    outcome: str
    failure: str | None


def _selected_plan(step: "ReactStep"):
    return next(
        (item for item in step.decision.candidates
         if item.plan.plan_id == step.decision.selected_plan_id),
        None,
    )


def record_from_step(step: "ReactStep") -> MemoryRecord:
    selected = _selected_plan(step)
    plan = selected.plan if selected is not None else None
    steps = tuple(plan.steps) if plan is not None else ()
    actions = tuple(step.execution.actions)
    receipts = tuple(step.receipts)
    return MemoryRecord(
        schema_version="memory-record-v1",
        run_id=step.situation.run_id,
        cycle=step.cycle,
        observation_id=step.observation_id,
        sim_time_s=step.situation.sim_time_s,
        selected_plan_id=step.decision.selected_plan_id,
        intent=plan.intent if plan is not None else "unknown",
        skills=tuple(item.skill for item in steps),
        target_ids=tuple(item.track_id for item in steps if item.track_id),
        weapon_ids=tuple(
            str(item.arguments.get("weapon_id"))
            for item in actions if item.arguments.get("weapon_id")
        ),
        action_ids=tuple(item.action_id for item in actions),
        accepted_actions=sum(1 for item in receipts if item.accepted),
        rejected_actions=sum(1 for item in receipts if not item.accepted),
        observed_receipts=sum(1 for item in receipts if item.effect_status == "observed"),
        event_kinds=tuple(item.kind for item in step.events),
        outcome=step.outcome,
        failure=step.failure,
    )


class SharedMemory:
    """In-memory records plus optional append-only JSONL persistence."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self._records: list[MemoryRecord] = []
        # Arbiter takeover notes: short, planner-facing hints ("the last plan
        # stalled, change the approach"). They are not cycle records and must not
        # be mistaken for one.
        self._notes: list[str] = []
        if self.path is not None and self.path.exists():
            self._records = self._read(self.path)

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        return tuple(self._records)

    @property
    def notes(self) -> tuple[str, ...]:
        return tuple(self._notes)

    def note(self, text: str) -> None:
        text = str(text).strip()
        if text:
            self._notes.append(text)

    def append_step(self, step: "ReactStep") -> MemoryRecord:
        record = record_from_step(step)
        self._records.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        return record

    def append_record(self, record: MemoryRecord) -> None:
        self._records.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def recent(self, limit: int = 5) -> tuple[MemoryRecord, ...]:
        if limit <= 0:
            return ()
        return tuple(self._records[-limit:])

    def summary(self, limit: int = 5) -> dict[str, Any]:
        records = self.recent(limit)
        outcomes = Counter(item.outcome for item in self._records)
        failures = [item.failure for item in records if item.failure]
        return {
            "record_count": len(self._records),
            "outcomes": dict(sorted(outcomes.items())),
            "recent_failures": failures,
            "arbiter_notes": self._notes[-3:],
            "recent_records": [asdict(item) for item in records],
        }

    @staticmethod
    def _read(path: Path) -> list[MemoryRecord]:
        records: list[MemoryRecord] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            records.append(MemoryRecord(
                schema_version=str(data["schema_version"]),
                run_id=str(data["run_id"]),
                cycle=int(data["cycle"]),
                observation_id=str(data["observation_id"]),
                sim_time_s=float(data["sim_time_s"]),
                selected_plan_id=str(data["selected_plan_id"]),
                intent=str(data["intent"]),
                skills=tuple(str(item) for item in data.get("skills", [])),
                target_ids=tuple(str(item) for item in data.get("target_ids", [])),
                weapon_ids=tuple(str(item) for item in data.get("weapon_ids", [])),
                action_ids=tuple(str(item) for item in data.get("action_ids", [])),
                accepted_actions=int(data.get("accepted_actions", 0)),
                rejected_actions=int(data.get("rejected_actions", 0)),
                observed_receipts=int(data.get("observed_receipts", 0)),
                event_kinds=tuple(str(item) for item in data.get("event_kinds", [])),
                outcome=str(data["outcome"]),
                failure=data.get("failure"),
            ))
        return records
