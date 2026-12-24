"""Run-level provenance and per-cycle logs (``run-metadata-v2``/``cycle-log-v2``).

Why this exists
---------------
The pilot matrix (``docs/afsim-matrix-v1.csv``) cannot answer three questions that
a paper has to answer for every run:

* which model version produced the plan (the 50 pilot transcripts record none);
* which software produced it (``paper_index`` stamps the revision of *indexing
  time* on all rows, so a later docs-only commit relabels old runs);
* what the agent did cycle by cycle (the pilot transcripts have no cycle log at
  all, so a failed run cannot be diagnosed from its own artifact).

This module writes that information **into the transcript at run time**, and
validates it afterwards. ``run_metadata`` is a snapshot taken by the process that
runs the mission; ``cycles_log`` is filled while the loop advances, not
reconstructed later from a summary.

Field rules
-----------
* ``planner_raw_status`` values: ``ok``, ``json_error``, ``schema_error``,
  ``api_timeout``, ``api_error``, ``empty_plan``, ``skipped_rule_only``.
  ``api_error`` is an addition to the six values fixed by the plan: an HTTP 5xx
  or a dropped connection is not a schema violation, and reporting it as one
  would inflate the schema-error rate.
* ``executed_source`` values: ``llm``, ``rule_fallback``, ``rule_replan``,
  ``noop_on_raw_fail``, ``mission_rtb``. ``mission_rtb`` is the safety return
  ordered by the mission layer after ammunition exhaustion; it is not a planner
  output, so it is named instead of being folded into ``rule_fallback``.
* ``arbiter_tier`` is ``none`` whenever ``arbiter_triggered`` is false.

Usage::

    python -m command_agent.run_metadata --check runs/arbiter-v2/smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from command_agent import geo
from command_agent.domain import utc_now

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARBITER_CONFIG = ROOT / "configs" / "arbiter-default-v1.json"

RUN_METADATA_SCHEMA = "run-metadata-v2"
CYCLE_LOG_SCHEMA = "cycle-log-v2"

ARBITER_MODES = ("rule_only", "raw_llm", "syntax_fallback", "full_arbiter")
PLANNER_STATUSES = (
    "ok",
    "json_error",
    "schema_error",
    "api_timeout",
    "api_error",
    "empty_plan",
    "skipped_rule_only",
    # The mission layer ordered the return (ammunition exhausted): no planner of
    # any kind ran. Labelling those cycles "skipped_rule_only" made a raw_llm run
    # look as if the rule planner had been involved.
    "skipped_mission_rtb",
)
EXECUTED_SOURCES = (
    "llm",
    "llm_pruned",
    "timeout_dropped",
    "rule_only",
    "rule_fallback",
    "rule_replan",
    "noop_on_raw_fail",
    "mission_rtb",
)
ARBITER_TIERS = (
    "none",
    "L1_syntax_contract",
    "L2_time_budget",
    "L3_tactical_stagnation",
)
MISSION_STATUSES = ("ongoing", "succeeded", "failed", "timeout")

RUN_METADATA_FIELDS = (
    "schema_version",
    "run_id",
    "started_at_utc",
    "completed_at_utc",
    "scenario_id",
    "scenario_path",
    "scale",
    "backend",
    "seed",
    "replicate_idx",
    "arbiter_mode",
    "arbiter_config",
    "llm_provider",
    "llm_model_requested",
    "llm_model_resolved",
    "temperature",
    "runtime_git_sha",
    "runtime_git_sha_short",
    "git_is_dirty",
    "code_fingerprint",
    "config_fingerprint",
    "llm_config_fingerprint",
    "sim_step_seconds",
    "max_cycles",
)

CYCLE_LOG_FIELDS = (
    "cycle_idx",
    "sim_time_sec",
    "obs_summary",
    "planner_raw_status",
    "llm_latency_ms",
    "arbiter_triggered",
    "arbiter_tier",
    "arbiter_reason",
    "executed_source",
    "xio_calls_total",
    "xio_calls_accepted",
    "mission_status_after",
)

OBS_SUMMARY_FIELDS = (
    "own_alive_platforms",
    "own_platforms_total",
    "enemy_tracks",
    "key_targets_alive",
    "min_target_dist_m",
)

_SCALE_PATTERN = re.compile(r"(\d+)v(\d+)")


# --------------------------------------------------------------------------- #
# identity of the code and the configuration that produced a run
# --------------------------------------------------------------------------- #
def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=str(root), capture_output=True, text=True, check=False,
    ).stdout.strip()


def git_state(root: Path | None = None) -> dict[str, Any]:
    """Full revision of the checkout plus whether the tree is dirty.

    Unlike ``fingerprint.repo_revision`` this looks at the *whole* tree: a run
    made while unrelated files were modified still ran from a dirty tree, and the
    transcript should say so.
    """
    base = Path(root) if root is not None else ROOT
    full = _git(base, "rev-parse", "HEAD")
    if not full:
        return {"runtime_git_sha": "no-git", "runtime_git_sha_short": "no-git",
                "git_is_dirty": False}
    short = _git(base, "rev-parse", "--short", "HEAD") or full[:7]
    dirty = bool(_git(base, "status", "--porcelain"))
    return {
        "runtime_git_sha": full,
        "runtime_git_sha_short": short,
        "git_is_dirty": dirty,
    }


def sha256_file(path: str | Path) -> str | None:
    candidate = Path(path)
    try:
        return hashlib.sha256(candidate.read_bytes()).hexdigest()
    except OSError:
        return None


def config_fingerprint(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Per-file SHA-256 plus one combined digest for the run's configuration."""
    files: dict[str, str | None] = {}
    hasher = hashlib.sha256()
    for value in paths:
        path = Path(value)
        digest = sha256_file(path)
        name = _relative(path)
        files[name] = None if digest is None else digest[:16]
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update((digest or "").encode("utf-8"))
        hasher.update(b"\0")
    return {
        "algorithm": "sha256",
        "files": dict(sorted(files.items())),
        "sha256": hasher.hexdigest()[:16],
    }


def llm_config_fingerprint(path: str | Path | None = None) -> dict[str, Any]:
    """Digest of the *behavioural* LLM settings, never of the API key.

    Hashing the whole ``llm.local.json`` would put a digest of a credential into
    an artifact that gets shared with reviewers. The key does not change what the
    run does; the endpoint and the model name do, so only those are hashed.
    """
    from command_agent.llm_config import DEFAULT_CONFIG

    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"config_path": _relative(config_path), "sha256": None}
    section = data.get("deepseek") if isinstance(data, dict) else None
    section = section if isinstance(section, dict) else {}
    payload = {
        "provider": "deepseek",
        "base_url": section.get("base_url"),
        "model": section.get("model"),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "config_path": _relative(config_path),
        "sha256": digest,
        "fields": sorted(key for key, value in payload.items() if value),
    }


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


# --------------------------------------------------------------------------- #
# scenario identity
# --------------------------------------------------------------------------- #
def scale_from_scenario(scenario: str | Path) -> str:
    """``red_uav_4v4_datalink.txt`` -> ``4v4``; unknown names fall back to 1v1."""
    match = _SCALE_PATTERN.search(Path(str(scenario)).name)
    if match is None:
        return "1v1"
    return f"{int(match.group(1))}v{int(match.group(2))}"


def scenario_id_from(scenario: str | Path) -> str:
    return Path(str(scenario)).stem or "unknown"


# --------------------------------------------------------------------------- #
# arbiter configuration snapshot
# --------------------------------------------------------------------------- #
def load_arbiter_config(
    mode: str,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Effective tier switches and thresholds for ``mode``.

    The snapshot is what the run actually honoured: a tier is "enabled" only when
    the mode table asks for it *and* the tier itself is implemented (``enabled``
    in the config). That keeps a stage-1 ``full_arbiter`` run from claiming L2/L3
    coverage it does not have.
    """
    config_path = Path(path) if path is not None else DEFAULT_ARBITER_CONFIG
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    tiers = data.get("tiers") or {}
    mode_table = (data.get("modes") or {}).get(mode) or {}
    effective: dict[str, dict[str, Any]] = {}
    for tier in ARBITER_TIERS[1:]:
        block = tiers.get(tier) or {}
        implemented = bool(block.get("enabled", False))
        requested = bool(mode_table.get(tier, False))
        entry = {"enabled": implemented and requested}
        for key, value in block.items():
            if key != "enabled":
                entry[key] = value
        if requested and not implemented:
            entry["pending_implementation"] = True
        effective[tier] = entry
    # Memory write-back is part of the method, not a tier: a mode gets it only if
    # both the global switch and its own row ask for it, so `syntax_fallback`
    # cannot acquire the memory prompts that `full_arbiter` adds.
    memory_global = data.get("memory_injection") or {}
    memory_snapshot = dict(memory_global)
    memory_snapshot["enabled"] = bool(memory_global.get("enabled", False)) and bool(
        mode_table.get("memory_injection", False)
    )
    return {
        "schema_version": "arbiter-config-snapshot-v1",
        "config_path": _relative(config_path),
        "config_sha256": (sha256_file(config_path) or "")[:16] or None,
        "mode": mode,
        "tiers": effective,
        "l2_hard_takeover": bool(mode_table.get("l2_hard_takeover", False)),
        "l2_drop_on_timeout": bool(mode_table.get("l2_drop_on_timeout", False)),
        "memory_injection": memory_snapshot,
    }


# --------------------------------------------------------------------------- #
# run_metadata
# --------------------------------------------------------------------------- #
def build_run_metadata(
    *,
    run_id: str,
    scenario: str | Path,
    backend: str,
    seed: int,
    replicate_idx: int = 1,
    arbiter_mode: str,
    arbiter_config: dict[str, Any] | None = None,
    llm_provider: str | None = None,
    llm_model_requested: str | None = None,
    temperature: float | None = None,
    sim_step_seconds: float = 5.0,
    max_cycles: int = 20,
    config_paths: Sequence[str | Path] = (),
    root: Path | None = None,
    started_at_utc: str | None = None,
) -> dict[str, Any]:
    """Snapshot of everything a reader needs to place one run in context."""
    if arbiter_mode not in ARBITER_MODES:
        raise ValueError(f"INVALID_ARBITER_MODE:{arbiter_mode}")
    if replicate_idx < 1:
        raise ValueError("INVALID_REPLICATE_IDX")
    if sim_step_seconds <= 0:
        raise ValueError("INVALID_SIM_STEP_SECONDS")
    if max_cycles < 1:
        raise ValueError("INVALID_MAX_CYCLES")
    from command_agent.fingerprint import code_fingerprint, fingerprint_version

    git = git_state(root)
    base = Path(root) if root is not None else ROOT
    paths = [Path(item) if Path(item).is_absolute() else base / item
             for item in config_paths]
    return {
        "schema_version": RUN_METADATA_SCHEMA,
        "run_id": run_id,
        "started_at_utc": started_at_utc or utc_now(),
        "completed_at_utc": None,
        "scenario_id": scenario_id_from(scenario),
        "scenario_path": str(scenario),
        "scale": scale_from_scenario(scenario),
        "backend": backend,
        "seed": int(seed),
        "replicate_idx": int(replicate_idx),
        "arbiter_mode": arbiter_mode,
        "arbiter_config": (
            load_arbiter_config(arbiter_mode)
            if arbiter_config is None else arbiter_config
        ),
        "llm_provider": llm_provider,
        "llm_model_requested": llm_model_requested,
        "llm_model_resolved": None,
        "temperature": temperature,
        "runtime_git_sha": git["runtime_git_sha"],
        "runtime_git_sha_short": git["runtime_git_sha_short"],
        "git_is_dirty": git["git_is_dirty"],
        "code_fingerprint": code_fingerprint(str(base)),
        "code_fingerprint_version": fingerprint_version(),
        "config_fingerprint": config_fingerprint(paths),
        "llm_config_fingerprint": llm_config_fingerprint(),
        "sim_step_seconds": float(sim_step_seconds),
        "max_cycles": int(max_cycles),
    }


# --------------------------------------------------------------------------- #
# cycles_log
# --------------------------------------------------------------------------- #
def _alive_own_platforms(observation) -> list:
    return [
        platform for platform in observation.own_platforms
        if platform.alive and platform.status != "destroyed"
    ]


def _has_location(track) -> bool:
    return abs(track.latitude_deg) > 1e-9 or abs(track.longitude_deg) > 1e-9


def obs_summary(step) -> dict[str, Any]:
    """Red/blue picture at the start of the cycle plus the closest target range.

    ``key_targets_alive`` comes from the mission layer (ground truth about the
    objective); ``enemy_tracks`` is what the red side can see. Both are recorded
    because "no track" and "no target left" mean opposite things.
    """
    observation = step.observation
    own = _alive_own_platforms(observation)
    located = [track for track in observation.tracks if _has_location(track)]
    distances = [
        geo.distance_m(platform.latitude_deg, platform.longitude_deg,
                       track.latitude_deg, track.longitude_deg)
        for platform in own for track in located
    ]
    return {
        "own_alive_platforms": len(own),
        "own_platforms_total": len(observation.own_platforms),
        "enemy_tracks": len(observation.tracks),
        "key_targets_alive": getattr(step, "mission_targets_alive", None),
        "min_target_dist_m": round(min(distances), 1) if distances else None,
    }


def mission_status_after(step) -> str:
    """Cycle-level mission verdict in the four-value vocabulary."""
    if step.mission_success:
        return "succeeded"
    if step.failure == "MAX_CYCLES_EXHAUSTED":
        return "timeout"
    if step.outcome in {"terminal", "rejected", "rtb"}:
        return "failed"
    if step.failure:
        return "failed"
    return "ongoing"


def cycle_entry(step) -> dict[str, Any]:
    """One ``cycles_log`` row: the v2 fields plus the v1 diagnostic detail."""
    entry = {
        "cycle_idx": int(step.cycle),
        "sim_time_sec": round(float(step.situation.sim_time_s), 3),
        "obs_summary": obs_summary(step),
        "planner_raw_status": step.planner_status or "skipped_rule_only",
        "llm_latency_ms": round(float(step.planner_latency_ms or 0.0), 2),
        "arbiter_triggered": bool(step.arbiter_triggered),
        "arbiter_tier": step.arbiter_tier or "none",
        "arbiter_reason": step.arbiter_reason,
        "executed_source": step.executed_source or "llm",
        "xio_calls_total": int(step.xio_calls_total),
        "xio_calls_accepted": int(step.xio_calls_accepted),
        "mission_status_after": mission_status_after(step),
    }
    # The v1 diagnostics stay: they are what makes a rejected cycle readable
    # without re-running the mission.
    entry.update({
        "cycle": int(step.cycle),
        "phase": step.mission_phase,
        "outcome": step.outcome,
        "effect": step.action_effect,
        "replanned": bool(getattr(step, "replanned", False)),
        "tools": [action.tool_id for action in step.execution.actions],
        "receipts": [
            {"accepted": receipt.accepted, "reason": receipt.reason}
            for receipt in step.receipts
        ],
        "event_kinds": [event.kind for event in step.events],
        # Hits/kills on the other side, counted by the loop (own-missile removals
        # arrive as `killed` too and must not look like progress).
        "enemy_damage_events": int(getattr(step, "enemy_damage_events", 0) or 0),
        "arbiter_action": getattr(step, "arbiter_action", "none") or "none",
        "steps_proposed": int(getattr(step, "steps_proposed", 0) or 0),
        "steps_pruned": int(getattr(step, "steps_pruned", 0) or 0),
        "llm_prompt_tokens": getattr(step, "llm_prompt_tokens", None),
        "llm_completion_tokens": getattr(step, "llm_completion_tokens", None),
    })
    return entry


def build_cycle_log(result) -> list[dict[str, Any]]:
    log = [cycle_entry(step) for step in result.cycles]
    # The loop only learns that it ran out of cycles after the last step is
    # appended, so that step still says "ongoing". The run-level verdict is known
    # here, and a log whose last row contradicts the run status is exactly what
    # the gate refuses.
    if (log and str(result.status).lower() != "success"
            and result.failure == "MAX_CYCLES_EXHAUSTED"
            and log[-1]["mission_status_after"] == "ongoing"):
        log[-1]["mission_status_after"] = "timeout"
    return log


# --------------------------------------------------------------------------- #
# validation (smoke gate 3 / gate 1)
# --------------------------------------------------------------------------- #
def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def validate_transcript(data: dict) -> list[str]:
    """Every reason this transcript cannot carry a paper experiment.

    Returns human-readable problems; an empty list means the run is usable.
    """
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["transcript is not a JSON object"]

    metadata = data.get("run_metadata")
    mode = None
    if not isinstance(metadata, dict):
        problems.append("run_metadata: missing")
        metadata = {}
    else:
        missing = [field for field in RUN_METADATA_FIELDS if field not in metadata]
        if missing:
            problems.append("run_metadata: missing fields " + ", ".join(missing))
        if metadata.get("schema_version") != RUN_METADATA_SCHEMA:
            problems.append(
                f"run_metadata.schema_version: expected {RUN_METADATA_SCHEMA}, "
                f"got {metadata.get('schema_version')!r}"
            )
        for field in ("run_id", "started_at_utc", "completed_at_utc",
                      "scenario_id", "runtime_git_sha"):
            if _blank(metadata.get(field)):
                problems.append(f"run_metadata.{field}: empty")
        if not _SCALE_PATTERN.fullmatch(str(metadata.get("scale") or "")):
            problems.append(
                f"run_metadata.scale: expected NvN, got {metadata.get('scale')!r}"
            )
        mode = metadata.get("arbiter_mode")
        if mode not in ARBITER_MODES:
            problems.append(
                f"run_metadata.arbiter_mode: {mode!r} not in {ARBITER_MODES}"
            )
        if not isinstance(metadata.get("git_is_dirty"), bool):
            problems.append("run_metadata.git_is_dirty: not a boolean")
        fingerprint = metadata.get("config_fingerprint")
        if not isinstance(fingerprint, dict) or not fingerprint.get("sha256"):
            problems.append("run_metadata.config_fingerprint: empty")
        if mode in {"raw_llm", "syntax_fallback", "full_arbiter"}:
            for field in ("llm_provider", "llm_model_requested",
                          "llm_model_resolved"):
                if _blank(metadata.get(field)):
                    problems.append(
                        f"run_metadata.{field}: empty for arbiter_mode={mode}"
                    )
            if not isinstance(metadata.get("temperature"), (int, float)):
                problems.append("run_metadata.temperature: not numeric")
        for field in ("sim_step_seconds", "max_cycles"):
            value = metadata.get(field)
            if not isinstance(value, (int, float)) or value <= 0:
                problems.append(f"run_metadata.{field}: not a positive number")

    log = data.get("cycles_log")
    if not isinstance(log, list) or not log:
        problems.append("cycles_log: empty or missing")
        return problems

    labels = data.get("da_labels")
    if isinstance(labels, list) and labels and len(labels) != len(log):
        problems.append(
            f"cycles_log: {len(log)} entries but {len(labels)} DA labels"
        )
    max_cycles = metadata.get("max_cycles")
    if isinstance(max_cycles, (int, float)) and len(log) > max_cycles:
        problems.append(
            f"cycles_log: {len(log)} entries exceed max_cycles={max_cycles}"
        )

    for index, entry in enumerate(log):
        prefix = f"cycles_log[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{prefix}: not an object")
            continue
        missing = [field for field in CYCLE_LOG_FIELDS if field not in entry]
        if missing:
            problems.append(f"{prefix}: missing fields " + ", ".join(missing))
            continue
        if entry["cycle_idx"] != index + 1:
            problems.append(
                f"{prefix}.cycle_idx: {entry['cycle_idx']!r} != {index + 1}"
            )
        if not isinstance(entry["sim_time_sec"], (int, float)):
            problems.append(f"{prefix}.sim_time_sec: not numeric")
        summary = entry["obs_summary"]
        if not isinstance(summary, dict):
            problems.append(f"{prefix}.obs_summary: not an object")
        else:
            for field in OBS_SUMMARY_FIELDS:
                if field not in summary:
                    problems.append(f"{prefix}.obs_summary.{field}: missing")
        if entry["planner_raw_status"] not in PLANNER_STATUSES:
            problems.append(
                f"{prefix}.planner_raw_status: {entry['planner_raw_status']!r}"
            )
        if not isinstance(entry["llm_latency_ms"], (int, float)):
            problems.append(f"{prefix}.llm_latency_ms: not numeric")
        triggered = entry["arbiter_triggered"]
        if not isinstance(triggered, bool):
            problems.append(f"{prefix}.arbiter_triggered: not a boolean")
        if entry["arbiter_tier"] not in ARBITER_TIERS:
            problems.append(f"{prefix}.arbiter_tier: {entry['arbiter_tier']!r}")
        if isinstance(triggered, bool):
            if triggered and entry["arbiter_tier"] == "none":
                problems.append(
                    f"{prefix}: arbiter_triggered with tier 'none'"
                )
            if not triggered and entry["arbiter_tier"] != "none":
                problems.append(
                    f"{prefix}: tier {entry['arbiter_tier']!r} without a trigger"
                )
            if triggered and _blank(entry["arbiter_reason"]):
                problems.append(f"{prefix}.arbiter_reason: empty when triggered")
        if entry["executed_source"] not in EXECUTED_SOURCES:
            problems.append(
                f"{prefix}.executed_source: {entry['executed_source']!r}"
            )
        total = entry["xio_calls_total"]
        accepted = entry["xio_calls_accepted"]
        if not isinstance(total, int) or not isinstance(accepted, int):
            problems.append(f"{prefix}: XIO counts are not integers")
        elif accepted > total or min(total, accepted) < 0:
            problems.append(
                f"{prefix}: xio_calls_accepted={accepted} outside 0..{total}"
            )
        if entry["mission_status_after"] not in MISSION_STATUSES:
            problems.append(
                f"{prefix}.mission_status_after: "
                f"{entry['mission_status_after']!r}"
            )
        # raw_llm must be honest: no deterministic planner may have run.
        if mode == "raw_llm" and entry["executed_source"] in {
            "rule_only", "rule_fallback", "rule_replan", "llm_pruned",
        }:
            problems.append(
                f"{prefix}: raw_llm run but executed_source="
                f"{entry['executed_source']!r}"
            )
        if mode == "syntax_fallback" and entry["arbiter_tier"] in {
            "L2_time_budget", "L3_tactical_stagnation",
        }:
            problems.append(
                f"{prefix}: syntax_fallback run has forbidden tier "
                f"{entry['arbiter_tier']!r}"
            )
        if mode == "rule_only" and entry["arbiter_triggered"]:
            problems.append(
                f"{prefix}: rule_only run must not trigger arbiter"
            )
        # A mission-layer RTB cycle is neither a rule plan nor a planner call.
        # Transcripts written before `skipped_mission_rtb` existed label them
        # `skipped_rule_only`; that combination is accepted as a legacy alias,
        # but a raw_llm cycle labelled `skipped_rule_only` for any other reason is
        # the rule planner hiding in a raw run.
        if (mode == "raw_llm"
                and entry["planner_raw_status"] == "skipped_rule_only"
                and entry["executed_source"] != "mission_rtb"):
            problems.append(
                f"{prefix}: raw_llm run but planner_raw_status="
                f"'skipped_rule_only' with executed_source="
                f"{entry['executed_source']!r}"
            )

    final = log[-1]
    if isinstance(final, dict) and final.get("mission_status_after") in MISSION_STATUSES:
        expected = _expected_final_status(data)
        actual = final["mission_status_after"]
        # Transcripts written before the fix record "ongoing" on the last cycle of
        # a run that then exhausted its cycle budget: the loop learns the verdict
        # only after appending that step. Accepted as a legacy pattern; new runs
        # write "timeout" (see build_cycle_log).
        legacy_exhaustion = actual == "ongoing" and expected == "timeout"
        if expected is not None and actual != expected and not legacy_exhaustion:
            problems.append(
                "cycles_log[-1].mission_status_after: "
                f"{actual!r} but run status expects {expected!r}"
            )
    return problems


def _expected_final_status(data: dict) -> str | None:
    status = str(data.get("status") or "").lower()
    failure = data.get("failure")
    if status == "success":
        return "succeeded"
    if status == "failed" and failure == "MAX_CYCLES_EXHAUSTED":
        return "timeout"
    if status in {"failed", "rtb"}:
        return "failed"
    return None


def check_paths(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Validate every transcript under ``paths`` (files or case directories)."""
    results: list[dict[str, Any]] = []
    problems: list[str] = []
    checked = 0
    for value in paths:
        path = Path(value)
        candidates = (
            sorted(path.glob("**/transcript.json")) if path.is_dir() else [path]
        )
        for candidate in candidates:
            if not candidate.is_file():
                problems.append(f"{candidate}: not a file")
                continue
            checked += 1
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                problems.append(f"{candidate}: unreadable ({exc})")
                continue
            found = validate_transcript(data)
            results.append({
                "path": str(candidate),
                "ok": not found,
                "problems": found,
            })
            problems.extend(f"{candidate}: {item}" for item in found)
    return {
        "ok": not problems and checked > 0,
        "checked": checked,
        "problems": problems,
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Validate run_metadata / cycles_log in transcripts.",
    )
    parser.add_argument("--check", nargs="+", required=True, dest="paths",
                        help="transcript.json files or case directories")
    args = parser.parse_args(argv)
    report = check_paths(args.paths)
    printable = dict(report)
    printable.pop("cases", None)
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
