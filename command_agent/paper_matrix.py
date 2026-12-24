"""In-repo ReACT matrix runner for the paper-caliber metrics.

Why this exists
---------------
``metrics.py`` / ``metrics_paper.py`` / ``batch.py`` already implement the paper's
DA/LBR/EE/TEA equations, but nothing in this repository *ran* the ReACT loop and
wrote the ``transcript.json`` that ``batch`` consumes: that job lived in external
``p1c_*.py`` scripts whose artifacts are not in the repo. As a result the
published tables carry DA/EE/TEA/composite without LBR, and the evaluation cannot
be reproduced from the checkout.

This runner closes that gap for the backends that exist locally:

* gateway   ``fake-1v1`` (deterministic, no AFSIM needed)
* planners  ``rule``, ``rule+kb``, ``deepseek``, ``deepseek+kb``

The paper's four configurations also include ``MCTool`` (single agent and
``R1+MCTool``); those need an external QLoRA service that is not available here,
so they are reported as not reproducible rather than simulated with a stub.

Every case writes ``<out>/<variant>-seed<seed>/transcript.json`` with the raw
ReACT result, both metric layers, the DA label source and the failure reason, so
any table row can be traced back to one file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

from command_agent.afsim_harness import (
    AfsimSession,
    afsim_available,
    resolve_assets,
    session_summary,
)
from command_agent.arbiter import ArbiterConfig, SafetyArbiter
from command_agent.batch import aggregate, compare_variants, load_transcripts
from command_agent.da import label_react
from command_agent.decision import decide, decide_stagnation_remedy
from command_agent.decision_r1 import DeepSeekDecisionAgent
from command_agent.domain import to_dict, utc_now
from command_agent.fake_gateway import FakeGateway
from command_agent.gateway_protocol import GatewayProtocol
from command_agent.knowledge import KnowledgeAwareDecision, KnowledgeBase
from command_agent.memory import SharedMemory
from command_agent.metrics import compute_metrics
from command_agent.metrics_paper import compute_paper_metrics
from command_agent.matrix import materialize_scenario
from command_agent.mission import MissionSpec, MissionTracker
from command_agent.paper_summary import (
    load_runs as load_paper_runs,
    render_table as render_paper_table,
    summarize as summarize_paper,
)
from command_agent.planner_probe import MemoryAwarePlanner, PlannerProbe
from command_agent.react import ReactLoop
from command_agent.run_metadata import (
    ARBITER_MODES,
    DEFAULT_ARBITER_CONFIG,
    build_cycle_log,
    build_run_metadata,
    validate_transcript,
)
from command_agent.zmq_gateway import (
    AfsimZmqLockstepSession,
    resolve_zmq_assets,
    zmq_afsim_available,
    zmq_session_summary,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "knowledge" / "doctrine.json"
DEFAULT_SCENARIO = ROOT / "configs" / "command-agent-demo.json"

SUPPORTED_VARIANTS = ("rule", "rule+kb", "deepseek", "deepseek+kb")

#: Files whose content changes what a run does; their hashes travel with the
#: transcript so a configuration change is visible in the artifact. The LLM
#: config is recorded separately and redacted: see run_metadata.llm_config_fingerprint.
DEFAULT_CONFIG_PATHS = (
    ROOT / "configs" / "command-agent-afsim.json",
    DEFAULT_ARBITER_CONFIG,
)


def parse_variant(name: str) -> tuple[str, bool]:
    value = name.strip()
    knowledge = value.endswith("+kb")
    if knowledge:
        value = value[: -len("+kb")]
    if value not in {"rule", "deepseek"}:
        raise ValueError(f"INVALID_VARIANT:{name}")
    return value, knowledge


def build_decider(planner: str, with_knowledge: bool):
    """Backwards-compatible wrapper: the decider only, no metadata."""
    return build_planner(planner, with_knowledge)[0]


def resolve_arbiter_mode(planner: str, mode: str | None) -> str:
    """Which ``arbiter_mode`` a run of ``planner`` may use.

    ``None`` keeps the historical behaviour: the rule arm is pure symbols, the
    DeepSeek arm keeps the rule fallback *and* the rule re-plan it always had.
    Nothing is inferred from a global switch, so two modes can never share an
    implicit setting.
    """
    if mode is None:
        return "rule_only" if planner == "rule" else "full_arbiter"
    if mode not in ARBITER_MODES:
        raise ValueError(f"INVALID_ARBITER_MODE:{mode}")
    if planner == "rule" and mode != "rule_only":
        raise ValueError(f"ARBITER_MODE_PLANNER_MISMATCH:{mode}:{planner}")
    if planner == "deepseek" and mode == "rule_only":
        raise ValueError(f"ARBITER_MODE_PLANNER_MISMATCH:{mode}:{planner}")
    return mode


def replan_for(planner: str, mode: str, *, max_steps: int = 3):
    """Both protected model arms can replace an invalid or rejected plan."""
    if not (planner == "deepseek" and mode in {"syntax_fallback", "full_arbiter"}):
        return None
    return decide if max_steps == 3 else partial(decide, max_steps=max_steps)


def l3_replan_for(planner: str, mode: str, *, max_steps: int = 3):
    """Stagnation takeover remedy for ``full_arbiter`` (aggressive closing + engage)."""
    if not (planner == "deepseek" and mode == "full_arbiter"):
        return None
    return (
        decide_stagnation_remedy
        if max_steps == 3
        else partial(decide_stagnation_remedy, max_steps=max_steps)
    )


def build_planner(
    planner: str, with_knowledge: bool, *, arbiter_mode: str = "full_arbiter",
    arbiter_config: ArbiterConfig | None = None, max_steps: int = 3,
) -> tuple:
    """Decider plus the metadata a transcript needs about the planner.

    The mode decides what protects the run, and only that:

    * ``raw_llm``         — nothing: a failed call becomes a no-op cycle.
    * ``syntax_fallback`` — L1 only: a failed call is re-asked of the rule planner.
    * ``full_arbiter``    — L1 + L2 (wall-clock budget) + L3 (see ``arbiter.py``),
      plus the rule re-plan of an un-executable plan.
    """
    planner_meta = {
        "llm_provider": None,
        "llm_model_requested": None,
        "temperature": None,
    }
    config = arbiter_config or ArbiterConfig.from_mode(arbiter_mode)
    budget_ms = config.tau_max_ms if (
        config.l2_enabled and config.l2_hard_takeover
        or config.l2_drop_on_timeout
    ) else None
    rule_fn = decide if max_steps == 3 else partial(decide, max_steps=max_steps)
    agent = None
    if planner == "deepseek":
        # The model sometimes names a track or weapon that does not exist. Without
        # a fallback that turns one bad answer into a failed mission: four of the
        # ten R1 runs died on DEEPSEEK_UNKNOWN_TRACK / PLATFORM_NOT_MOVABLE /
        # UNKNOWN_WEAPON before this wrapper was in place.
        # The socket timeout and the cycle budget are different limits: the budget
        # (tau_max_ms) decides when the arbiter stops waiting, the request timeout
        # only keeps a dead connection from leaking a thread forever.
        timeout_s = 30.0
        if budget_ms is not None:
            timeout_s = max(
                1.0, (config.request_timeout_ms or 20_000.0) / 1000.0,
            )
        agent = DeepSeekDecisionAgent(
            timeout=timeout_s,
            max_steps=max_steps,
            strict_raw_mode=(arbiter_mode == "raw_llm"),
        )
        if arbiter_mode == "raw_llm":
            base = PlannerProbe(
                agent.decide, noop_on_failure=True, budget_ms=budget_ms,
            )
        elif arbiter_mode in {"syntax_fallback", "full_arbiter"}:
            base = PlannerProbe(
                agent.decide, fallback=rule_fn, budget_ms=budget_ms,
                noop_on_failure=True,
                fallback_on_timeout=config.l2_enabled and config.l2_hard_takeover,
            )
        else:
            raise ValueError(f"ARBITER_MODE_PLANNER_MISMATCH:{arbiter_mode}:{planner}")
        planner_meta = {
            "llm_provider": "deepseek",
            "llm_model_requested": agent.model,
            "temperature": agent.temperature,
        }
    elif planner == "rule":
        if arbiter_mode != "rule_only":
            raise ValueError(f"ARBITER_MODE_PLANNER_MISMATCH:{arbiter_mode}:{planner}")
        base = rule_fn
    else:
        raise ValueError(f"INVALID_PLANNER:{planner}")
    if with_knowledge:
        decider = KnowledgeAwareDecision(base, KnowledgeBase.from_json(DEFAULT_CORPUS))
    else:
        decider = base
    return decider, planner_meta


def _scenario_override(seed: int, ammo: int | None = None) -> dict[str, Any]:
    """Scenario overrides for the fake backend.

    ``seed`` is recorded but the fake gateway has no random source, so runs stay
    bit-identical across seeds. ``ammo`` exists because the doctrine rule
    "ammo <= 2 -> preserve reserve" fires at the backend default of 2 and makes a
    knowledge-enabled agent return to base before engaging; the paper's configs
    use AAM 2-4, so the loadout has to be a declared parameter, not a constant.
    """
    override: dict[str, Any] = {"seed": seed}
    if ammo is not None:
        override["red"] = {"ammo": ammo}
    return override


def _target_count_for(scenario: str) -> int:
    """Infer the blue team size from a scenario name such as red_uav_2v2_*.txt."""
    import re

    match = re.search(r"(\d+)v(\d+)", Path(scenario).name)
    if match is None:
        return 1
    return max(1, int(match.group(2)))


def _build_gateway(
    backend: str = "xio", *, resources: ExitStack, case_dir: Path,
    seed: int, scenario: str = "red_uav_1v1.txt",
    port: int | None = None, ammo: int | None = None,
) -> GatewayProtocol:
    """Build a transport adapter and register its lifetime with the run owner."""
    if backend == "fake":
        gateway = FakeGateway(
            scenario=_scenario_override(seed, ammo), run_id=case_dir.name,
        )
        resources.callback(gateway.close)
        return gateway
    if backend in {"xio", "afsim"}:  # Keep the historical CLI backend alias.
        available, missing = afsim_available(scenario)
        if not available:
            raise RuntimeError(f"AFSIM_ASSETS_MISSING:{missing}")
        seeded_scenario = materialize_scenario(
            resolve_assets(scenario).scenario, seed,
            (case_dir / f"scenario-seed{seed}.txt").resolve(),
        ).resolve()
        return resources.enter_context(AfsimSession(
            scenario=seeded_scenario, port=port, log_dir=case_dir,
            readiness_tracks=False,
        ))
    if backend in {"zmq", "lockstep"}:
        available, missing = zmq_afsim_available(scenario)
        if not available:
            raise RuntimeError(f"AFSIM_ZMQ_ASSETS_MISSING:{missing}")
        return resources.enter_context(AfsimZmqLockstepSession(
            scenario=resolve_zmq_assets(scenario).scenario,
            seed=seed,
            log_dir=case_dir,
            run_id=case_dir.name,
        ))
    raise ValueError(f"INVALID_GATEWAY_BACKEND:{backend}")


def _action_limit(scenario: str, backend: str, explicit: int | None) -> int:
    """Use the friendly scale in NvM scenario names unless explicitly set."""
    if explicit is not None:
        if explicit < 1:
            raise ValueError("max_actions_per_cycle must be >= 1")
        return explicit
    import re

    match = re.search(r"(\d+)v(\d+)", Path(scenario).name)
    friendly_count = int(match.group(1)) if match and backend != "fake" else 1
    return max(3, friendly_count)


def _case_dir_name(variant: str, mode: str, seed: int, replicate_idx: int,
                   explicit_mode: bool) -> str:
    """Directory for one run.

    A run without an explicit ``--arbiter-mode`` keeps the historical
    ``<variant>-seed<n>`` name so old paths and tests stay valid; an explicit
    mode gets its own directory, because two modes under the same variant are two
    different experiments and must not overwrite each other.
    """
    name = f"{variant}-{mode}-seed{seed}" if explicit_mode else f"{variant}-seed{seed}"
    if replicate_idx != 1:
        name += f"-r{replicate_idx}"
    return name


def _close_planner(decider) -> None:
    """Release the L2 worker thread, whatever wrapper the planner sits behind."""
    probe = decider.base if isinstance(decider, KnowledgeAwareDecision) else decider
    close = getattr(probe, "close", None)
    if callable(close):
        close()


def run_case(
    variant: str,
    seed: int,
    *,
    cycles: int = 20,
    advance_seconds: int = 30,
    ammo: int | None = None,
    backend: str = "fake",
    scenario: str = "red_uav_1v1.txt",
    port: int | None = None,
    out_root: Path,
    wall_clock: bool = True,
    arbiter_mode: str | None = None,
    replicate_idx: int = 1,
    max_actions_per_cycle: int | None = None,
    resume: bool = False,
) -> dict:
    planner, with_knowledge = parse_variant(variant)
    mode = resolve_arbiter_mode(planner, arbiter_mode)
    case_dir = out_root / _case_dir_name(
        variant, mode, seed, replicate_idx, arbiter_mode is not None,
    )
    transcript_path = case_dir / "transcript.json"
    if resume and transcript_path.exists():
        try:
            cached = json.loads(transcript_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and not validate_transcript(cached):
                return cached
        except (OSError, json.JSONDecodeError):
            pass
    case_dir.mkdir(parents=True, exist_ok=True)

    action_limit = _action_limit(scenario, backend, max_actions_per_cycle)
    live = backend != "fake"
    if backend in {"zmq", "lockstep"}:
        backend_name = "afsim-zmq-lockstep"
    elif backend in {"afsim", "xio"}:
        backend_name = "afsim-xio"
    else:
        backend_name = "fake-1v1"
    with ExitStack() as resources:
        gateway = _build_gateway(
            backend, resources=resources, case_dir=case_dir,
            seed=seed, scenario=scenario, port=port, ammo=ammo,
        )
        target_count = (
            _target_count_for(scenario) if live else 1
        )
        mission = MissionTracker(MissionSpec(
            mission_id=f"paper-matrix-{variant}-{seed}",
            objective="destroy_all",
            target_count=target_count,
            time_limit_s=None,
            weapon_domain="air",
        ))
        arbiter_config = ArbiterConfig.from_mode(mode)
        decider, planner_meta = build_planner(
            planner, with_knowledge, arbiter_mode=mode,
            arbiter_config=arbiter_config,
            max_steps=action_limit,
        )
        resources.callback(_close_planner, decider)
        arbiter = SafetyArbiter(arbiter_config)
        # Memory is part of `full_arbiter` only: it carries the L3 takeover note into
        # the following cycles. Wiring it into every arm would make the ablation
        # compare prompts as well as arbiters.
        memory = None
        memory_decider = None
        if planner == "deepseek" and arbiter_config.memory_injection:
            memory = SharedMemory()
            memory_decider = MemoryAwarePlanner(decider)
        # A model plan that cannot be executed at all (platform that cannot move,
        # weapon that platform does not carry) is re-planned once by the rule
        # planner instead of failing the mission.
        replan = replan_for(planner, mode, max_steps=action_limit)
        l3_replan = l3_replan_for(planner, mode, max_steps=action_limit)
        metadata = build_run_metadata(
            run_id=case_dir.name,
            scenario=scenario if live else "fake-1v1",
            backend=backend_name,
            seed=seed,
            replicate_idx=replicate_idx,
            arbiter_mode=mode,
            llm_provider=planner_meta["llm_provider"],
            llm_model_requested=planner_meta["llm_model_requested"],
            temperature=planner_meta["temperature"],
            sim_step_seconds=advance_seconds,
            max_cycles=cycles,
            config_paths=DEFAULT_CONFIG_PATHS,
        )
        metadata["max_actions_per_cycle"] = action_limit
        extra_loop_kwargs = {"l3_replan": l3_replan} if l3_replan is not None else {}
        loop = ReactLoop(
            gateway,
            decider,
            max_cycles=cycles,
            advance_seconds=advance_seconds,
            max_actions_per_cycle=action_limit,
            mission=mission,
            memory=memory,
            memory_decider=memory_decider,
            replan=replan,
            arbiter=arbiter,
            **extra_loop_kwargs,
        )
        started = time.perf_counter()
        result = loop.run()
        elapsed = time.perf_counter() - started

    labels = label_react(result)
    label_flags = [item.correct for item in labels]
    # Lockstep pauses simulation time during LLM inference and fast-forwards
    # physics between barriers, so tactical EE must use simulation seconds
    # (OK_SIM_TIME) rather than wall-clock seconds.
    ee_wall_clock_s = (
        elapsed if (wall_clock and backend not in {"zmq", "lockstep"}) else None
    )
    raw = compute_metrics(
        result,
        da_labels=label_flags,
        wall_clock_s=ee_wall_clock_s,
    )
    paper = compute_paper_metrics(
        result,
        da_labels=label_flags,
        wall_clock_s=ee_wall_clock_s,
    )
    # The identity of the model that answered, taken from the response body rather
    # than from the request: "deepseek-chat" is an alias the provider resolves.
    metadata["run_id"] = result.run_id or case_dir.name
    metadata["completed_at_utc"] = utc_now()
    metadata["llm_model_resolved"] = (
        getattr(decider, "resolved_model", None)
        or getattr(getattr(decider, "last_report", None), "model_resolved", None)
    )
    metadata["wall_clock_s"] = round(elapsed, 4)

    transcript = {
        "schema_version": "react-transcript-v1",
        "run_id": result.run_id,
        "variant": variant,
        "planner": planner,
        "knowledge": with_knowledge,
        "seed": seed,
        "cycles": cycles,
        "advance_seconds": advance_seconds,
        "max_actions_per_cycle": action_limit,
        "ammo": ammo,
        "scenario": scenario if live else "fake-1v1",
        "backend": backend_name,
        "target_count": target_count,
        "status": result.status,
        "failure": result.failure,
        "wall_clock_s": round(elapsed, 4),
        "da_label_source": "HEURISTIC_RUBRIC",
        "fallback_used": bool(getattr(decider, "used_fallback", False)),
        "replan_count": sum(
            1 for cycle in result.cycles if getattr(cycle, "replanned", False)
        ),
        "fallback_error": getattr(decider, "last_error", None),
        "afsim": (
            zmq_session_summary(resolve_zmq_assets(scenario))
            if backend in {"zmq", "lockstep"}
            else session_summary(resolve_assets(scenario))
            if live else None
        ),
        "metrics": to_dict(raw),
        "metrics_paper": paper.to_dict(),
        "da_labels": [asdict(item) for item in labels],
        # Per-cycle summary: without it a failed run cannot be diagnosed from its
        # own transcript, which defeats the point of keeping one. v2 adds the
        # planner/arbiter/XIO columns the cycle-level attribution needs.
        "cycles_log": build_cycle_log(result),
        # Frozen at run time, not at indexing time: see command_agent/run_metadata.py.
        "run_metadata": metadata,
        # Which tiers were live and what they did; a table cell can be traced to
        # the exact triggers of the run.
        "arbiter": arbiter.summary(),
        "memory_notes": list(memory.notes) if memory is not None else [],
    }
    transcript_path.write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return transcript


def _format(value, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_table(cases) -> str:
    """Markdown table with all four metrics plus the composite and LBR status."""
    grouped: dict[str, list] = {}
    for case in cases:
        grouped.setdefault(case.variant, []).append(case)
    header = (
        "| variant | n | success | status | DA | LBR | EE s | TEA | S_DA "
        "| S_LBR | S_EE | S_TEA | composite | LBR status |\n"
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
    )
    lines = [header]
    for variant in sorted(grouped):
        items = grouped[variant]
        n = len(items)

        def mean(key: str):
            values = [
                item.paper_metrics.get(key)
                for item in items
                if isinstance(item.paper_metrics, dict)
                and item.paper_metrics.get(key) is not None
            ]
            return sum(values) / len(values) if values else None

        # Mission success, not "the composite happened to be computable".
        successes = sum(
            1 for item in items if str(item.status).lower() == "success"
        )
        statuses = sorted({str(item.status) for item in items})
        lbr_statuses = sorted({
            str(item.metrics.get("lbr_status"))
            for item in items
            if isinstance(item.metrics, dict) and item.metrics.get("lbr_status")
        })
        lines.append(
            "| {v} | {n} | {ok}/{n} | {statuses} | {da} | {lbr} | {ee} | {tea} "
            "| {sda} | {slbr} | {see} | {stea} | {comp} | {status} |\n".format(
                v=variant,
                n=n,
                ok=successes,
                statuses=", ".join(statuses),
                da=_format(mean("da_percent")),
                lbr=_format(mean("lbr")),
                ee=_format(mean("ee_s")),
                tea=_format(mean("tea_percent")),
                sda=_format(mean("s_da"), 3),
                slbr=_format(mean("s_lbr"), 3),
                see=_format(mean("s_ee"), 3),
                stea=_format(mean("s_tea"), 3),
                comp=_format(mean("composite"), 3),
                status=", ".join(lbr_statuses) or "-",
            )
        )
    return "".join(lines)


def run_matrix(
    variants: tuple[str, ...],
    seeds: tuple[int, ...],
    *,
    cycles: int = 20,
    advance_seconds: int = 30,
    ammo: int | None = None,
    backend: str = "fake",
    scenario: str = "red_uav_1v1.txt",
    port: int | None = None,
    out_root: Path,
    arbiter_mode: str | None = None,
    replicate_idx: int = 1,
    replicates: int | None = None,
    workers: int = 1,
    resume: bool = False,
    max_actions_per_cycle: int | None = None,
) -> dict:
    cases = []
    failures = []
    rep_indices = (
        tuple(range(1, replicates + 1))
        if replicates is not None and replicates >= 1
        else (replicate_idx,)
    )
    jobs = [
        (variant, seed, rep)
        for variant in variants
        for seed in seeds
        for rep in rep_indices
    ]

    def _exec_one(job: tuple[str, int, int]) -> str | None:
        variant, seed, rep = job
        label = (
            f"{variant}/seed{seed}/r{rep}"
            if len(rep_indices) > 1 or rep != 1
            else f"{variant}/seed{seed}"
        )
        try:
            extra = {"resume": True} if resume else {}
            transcript = run_case(
                variant, seed, cycles=cycles,
                advance_seconds=advance_seconds, ammo=ammo,
                backend=backend, scenario=scenario, port=port,
                out_root=out_root, arbiter_mode=arbiter_mode,
                replicate_idx=rep,
                max_actions_per_cycle=max_actions_per_cycle,
                **extra,
            )
            if transcript.get("failure"):
                return f"{label}:{transcript['failure']}"
            return None
        except (ValueError, RuntimeError, OSError) as exc:
            return f"{label}:{type(exc).__name__}:{exc}"

    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_exec_one, job): job for job in jobs}
            for future in as_completed(futures):
                err = future.result()
                if err:
                    failures.append(err)
    else:
        for job in jobs:
            err = _exec_one(job)
            if err:
                failures.append(err)

    cases = load_transcripts([out_root])
    summary = aggregate(cases, group_by="variant")
    if "rule" in variants:
        for candidate in variants:
            if candidate == "rule":
                continue
            summary.setdefault("comparisons", {})[candidate] = compare_variants(
                cases, "rule", candidate, metric="paper_composite",
            )
    # The old aggregate stays (callers depend on it); the dual-denominator view
    # is what a paper table is built from.
    paper_rows = summarize_paper(load_paper_runs([out_root]))
    return {
        "schema_version": "paper-matrix-v1",
        "matrix_root": str(out_root),
        "cycles": cycles,
        "advance_seconds": advance_seconds,
        "max_actions_per_cycle": max_actions_per_cycle,
        "ammo": ammo,
        "backend": backend,
        "scenario": scenario,
        "arbiter_mode": arbiter_mode,
        "replicate_idx": replicate_idx,
        "replicates": replicates,
        "variants": list(variants),
        "seeds": list(seeds),
        "cases": len(cases),
        "failures": sorted(failures),
        "summary": summary,
        "paper_summary": paper_rows,
        "table": render_table(cases),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the in-repo ReACT matrix and report paper metrics.",
    )
    parser.add_argument("--variants", nargs="+", default=["rule", "rule+kb"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--backend", choices=("fake", "afsim", "xio", "zmq", "lockstep"), default="fake",
                        help="fake = deterministic in-repo 1v1; afsim/xio = live XIO; zmq/lockstep = native ZMQ lockstep")
    parser.add_argument("--scenario", default="red_uav_1v1.txt",
                        help="AFSIM scenario file name under AFSIM_APP/scenario")
    parser.add_argument("--port", type=int, default=None,
                        help="gateway TCP port (default 18781 or AFSIM_PORT)")
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument(
        "--max-actions-per-cycle", type=int, default=None,
        help="action cap per cycle (default: max(3, friendly scale in NvM scenario name))",
    )
    # 30 s per cycle is the step size the shipped configs use
    # (configs/command-agent-afsim.json: step_seconds = 30). A 2 s step cannot
    # close a 45 km approach inside 20 cycles, so actions never reach firing
    # range and every metric collapses to N/A.
    parser.add_argument("--advance-seconds", type=int, default=30)
    parser.add_argument(
        "--ammo", type=int, default=None,
        help="override the fake backend's AAM loadout (default: backend value 2)",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument(
        "--arbiter-mode", choices=ARBITER_MODES, default=None,
        help=("which safety configuration protects the run; default: rule_only "
              "for the rule arm, full_arbiter for the DeepSeek arm"),
    )
    parser.add_argument(
        "--replicate-idx", type=int, default=1,
        help="1-based index of a repeated run of the same seed (batch B)",
    )
    parser.add_argument(
        "--replicates", type=int, default=None,
        help="run replicate_idx 1..N for each seed in one invocation",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="parallel worker threads for lockstep/fake cases (default: 1)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="allow existing --out directory and skip validated transcripts",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_root = args.out or (ROOT / "runs" / f"paper-matrix-{stamp}")
    if out_root.exists() and not args.resume:
        print(json.dumps(
            {"ok": False, "error": f"OUTPUT_EXISTS:{out_root}"},
            ensure_ascii=False,
        ), file=sys.stderr)
        return 2
    result = run_matrix(
        tuple(args.variants), tuple(args.seeds),
        cycles=args.cycles, advance_seconds=args.advance_seconds,
        ammo=args.ammo, backend=args.backend, scenario=args.scenario,
        port=args.port, out_root=out_root,
        arbiter_mode=args.arbiter_mode, replicate_idx=args.replicate_idx,
        replicates=args.replicates, workers=args.workers, resume=args.resume,
        max_actions_per_cycle=args.max_actions_per_cycle,
    )
    summary_path = args.summary or (out_root / "summary.json")
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(result["table"])
    if result["paper_summary"]:
        print()
        print(render_paper_table(result["paper_summary"]))
    print(f"\nsummary: {summary_path}")
    if result["failures"]:
        print("failures:", *result["failures"], sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
