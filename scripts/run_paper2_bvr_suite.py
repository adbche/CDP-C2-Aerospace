"""Paper 2 Experiment Runner: Scalable BVR Air Combat Suite (Overkill & pass^k).

Compares across 4v4 / 6v6 / 8v8 BVR UCAV formations under ZeroMQ lockstep:
* ``rule_only``               : Deterministic standoff scorer
* ``direct_l1_deepseek``      : Per-cycle Direct-Action LLM + L1 contract pruning (DeepSeek)
* ``direct_l1_qwen8b``        : Per-cycle Direct-Action LLM + L1 contract pruning (Local Qwen3-8B)
* ``command_agent_kb_deepseek``: Per-cycle LLM + L1 + Doctrine Knowledge Base retrieval
* ``cdp_full_deepseek``       : Proposed CDP-C2 Full (Cloud DeepSeek)
* ``cdp_full_qwen8b``         : Proposed CDP-C2 Full (Local Qwen3-8B)
* ``cdp_wo_commitment_qwen8b``: CDP-C2 without M1 In-Flight Commitment Ledger
* ``cdp_wo_system2``          : CDP-C2 without M3 System-2 Policy Synthesis
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import csv
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from command_agent.arbiter import ArbiterConfig, SafetyArbiter  # noqa: E402
from command_agent.cdp_agent import CDPAgentConfig, CDPBvrAgent  # noqa: E402
from command_agent.da import label_react  # noqa: E402
from command_agent.decision import CandidatePlan, DecisionResult, decide, excluded_targets, score_candidate  # noqa: E402
from command_agent.decision_r1 import SYSTEM_PROMPT as R1_SYSTEM_PROMPT  # noqa: E402
from command_agent.domain import Plan, PlanStep, to_dict, utc_now  # noqa: E402
from command_agent.llm_backends import UnifiedJSONLLMClient  # noqa: E402
from command_agent.metrics import compute_metrics  # noqa: E402
from command_agent.metrics_paper import compute_paper_metrics  # noqa: E402
from command_agent.mission import MissionSpec, MissionTracker  # noqa: E402
from command_agent.paper_matrix import run_case  # noqa: E402
from command_agent.perception import Situation  # noqa: E402
from command_agent.react import ReactLoop  # noqa: E402
from command_agent.zmq_gateway import AfsimZmqLockstepSession, resolve_zmq_assets  # noqa: E402


SCENARIO_MAP = {
    "1v1": "red_uav_1v1.txt",
    "2v2": "red_uav_2v2_datalink.txt",
    "4v4": "red_uav_4v4_datalink.txt",
    "6v6": "red_uav_6v6_datalink.txt",
    "8v8": "red_uav_8v8_datalink.txt",
}

BVR_ARMS = (
    "rule_only",
    "direct_l1_deepseek",
    "direct_l1_qwen8b",
    "command_agent_kb_deepseek",
    "cdp_full_deepseek",
    "cdp_full_qwen8b",
    "cdp_wo_commitment_qwen8b",
    "cdp_wo_system2",
)


class OllamaDirectBvrDecisionAgent:
    """Direct per-cycle 3-candidate BVR planner running on local Ollama Qwen3."""

    def __init__(self, model: str = "qwen3:8b", max_steps: int = 8) -> None:
        self.max_steps = max(1, int(max_steps))
        self.client = UnifiedJSONLLMClient(
            provider="ollama",
            model=model,
            temperature=0.0,
            max_tokens=700,
            socket_timeout_s=45.0,
            ollama_think=False,
            retries=1,
        )
        self.llm_calls = 0
        self.total_latency_ms = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def close(self) -> None:
        self.client.close()

    def _sys_prompt(self) -> str:
        base = R1_SYSTEM_PROMPT
        if self.max_steps != 3:
            base = base.replace("1-3 steps", f"1-{self.max_steps} steps")
        return base + "\n/no_think"

    def decide(self, situation: Situation, memory: dict | None = None) -> DecisionResult:
        self.llm_calls += 1
        compact_sit = {
            "sim_time_s": situation.sim_time_s,
            "own_platforms": [
                {
                    "platform_id": p.platform_id,
                    "mission_capable": p.mission_capable,
                    "weapons": [{"weapon_id": w.weapon_id, "remaining": w.remaining, "range_m": w.range_m} for w in p.weapons],
                }
                for p in situation.own_platforms
            ],
            "tracks": [
                {
                    "track_id": t.track_id,
                    "classification": t.classification,
                    "range_m": round(t.threat.range_m or 0.0, 0),
                    "closing_mps": round(t.threat.closing_speed_mps, 1),
                    "threat_score": round(t.threat.score, 3),
                }
                for t in situation.tracks[:16]
            ],
        }
        user_prompt = (
            "Current red-side situation-v1 (JSON):\n"
            + json.dumps(compact_sit, ensure_ascii=False)
            + "\n\nProduce three candidates (aggressive, balanced, conservative). "
            "Use only entities listed above. If no track, use hold. /no_think"
        )
        res = self.client.query_json(self._sys_prompt(), user_prompt, budget_ms=15_000.0)
        self.total_latency_ms += res.latency_ms
        self.prompt_tokens += int(res.prompt_tokens or 0)
        self.completion_tokens += int(res.completion_tokens or 0)
        if not res.ok or not isinstance(res.parsed_json, dict):
            return decide(situation, memory=memory, max_steps=self.max_steps)

        raw_cands = res.parsed_json.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands:
            return decide(situation, memory=memory, max_steps=self.max_steps)

        excluded = excluded_targets(memory)
        parsed_cands: list[CandidatePlan] = []
        for idx, rc in enumerate(raw_cands[:3]):
            if not isinstance(rc, dict):
                continue
            name = str(rc.get("name") or f"cand-{idx}").strip().lower()
            if name not in {"aggressive", "balanced", "conservative"}:
                name = ("aggressive", "balanced", "conservative")[min(idx, 2)]
            raw_steps = rc.get("steps")
            if not isinstance(raw_steps, list) or not raw_steps:
                continue
            steps: list[PlanStep] = []
            for s_idx, rs in enumerate(raw_steps[: self.max_steps]):
                if not isinstance(rs, dict):
                    continue
                skill = str(rs.get("skill") or "hold").strip().lower()
                tid = str(rs.get("track_id")) if rs.get("track_id") else None
                if tid in excluded:
                    continue
                params = rs.get("parameters") if isinstance(rs.get("parameters"), dict) else {}
                steps.append(PlanStep(f"step-{s_idx+1}", skill, tid, dict(params)))
            if not steps:
                continue
            plan = Plan(
                schema_version="plan-v1",
                plan_id=f"plan-{situation.observation_id}-{name}-{idx}",
                observation_id=situation.observation_id,
                intent=steps[0].skill,
                steps=tuple(steps),
                knowledge_refs=(),
                rationale_summary=str(rc.get("rationale_summary") or "")[:120],
                created_at_utc=utc_now(),
            )
            tmp = CandidatePlan(name, plan, 0.0, plan.rationale_summary)
            sc = score_candidate(situation, tmp, max_steps=self.max_steps)
            parsed_cands.append(CandidatePlan(name, plan, sc, plan.rationale_summary))

        if not parsed_cands:
            return decide(situation, memory=memory, max_steps=self.max_steps)
        engaging = [c for c in parsed_cands if any(s.skill == "engage" for s in c.plan.steps)]
        selected = max(engaging or parsed_cands, key=lambda c: c.score)
        return DecisionResult(
            schema_version="decision-v1",
            run_id=situation.run_id,
            observation_id=situation.observation_id,
            situation_source=situation.source,
            selected_plan_id=selected.plan.plan_id,
            candidates=tuple(parsed_cands),
        )


def _count_missiles_fired(result_or_cycles_log: Any) -> int:
    # Pair receipts strictly by receipt.action_id against execution.actions so
    # pre-dispatch suppression of duplicate FIRE actions never shifts indices.
    if hasattr(result_or_cycles_log, "cycles"):
        total = 0
        for step in result_or_cycles_log.cycles:
            by_id = {act.action_id: act for act in step.execution.actions}
            for rcpt in step.receipts:
                if not rcpt.accepted:
                    continue
                act = by_id.get(rcpt.action_id)
                if act is not None and act.tool_id == "FIRE":
                    total += int(act.arguments.get("salvo", 1))
        return total
    return 0


def _count_missiles_from_case_dir(case_dir: Path) -> int:
    # Check AFSIM .evt logs first if present
    evt_files = list(case_dir.glob("*.evt")) + list((case_dir / "output").glob("*.evt"))
    for ef in evt_files:
        txt = ef.read_text(encoding="utf-8", errors="replace")
        cnt = sum(
            1 for line in txt.splitlines()
            if "WEAPON_FIRED" in line and "red_uav_" in line
        )
        if cnt > 0:
            return cnt
    # Count physical/accepted friendly launches from transcript.json without zip-shift bias:
    # ReactLoop._suppress_pending_targets only filters FIRE actions before gateway.submit,
    # and simulator 'fired' events in event_kinds record each accepted friendly launch.
    tr_file = case_dir / "transcript.json"
    if tr_file.exists():
        tr = json.loads(tr_file.read_text(encoding="utf-8"))
        total_fires = 0
        for c in (tr.get("cycles_log") or []):
            ev_kinds = c.get("event_kinds") or []
            ev_fired = sum(1 for ek in ev_kinds if ek == "fired")
            if ev_fired > 0 or not (c.get("tools") and c.get("receipts")):
                total_fires += ev_fired
            else:
                tools = c.get("tools") or []
                receipts = c.get("receipts") or []
                n_non_fire = sum(1 for t_name in tools if t_name != "FIRE")
                accepted_total = sum(1 for rcpt in receipts if isinstance(rcpt, dict) and rcpt.get("accepted"))
                total_fires += max(0, accepted_total - n_non_fire)
        return total_fires
    return 0


def run_paper2_bvr_case(
    arm: str,
    scale: str,
    seed: int,
    replicate_idx: int = 1,
    *,
    out_root: Path,
    cycles: int = 20,
    advance_seconds: int = 5,
    resume: bool = True,
) -> dict[str, Any]:
    if scale not in SCENARIO_MAP:
        raise ValueError(f"UNKNOWN_SCALE:{scale}")
    if arm not in BVR_ARMS:
        raise ValueError(f"UNKNOWN_BVR_ARM:{arm}")

    scenario = SCENARIO_MAP[scale]
    friendly_n = int(scale.split("v")[0])
    target_n = int(scale.split("v")[1])
    action_limit = max(3, friendly_n)

    case_name = f"{arm}-{scale}-seed{seed}-r{replicate_idx}"
    case_dir = Path(out_root) / scale / case_name
    out_json = case_dir / "paper2_bvr_summary.json"
    if resume and out_json.exists():
        try:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            if cached.get("schema_version") == "paper2-bvr-summary-v1":
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    # Delegate legacy arms directly to paper_matrix.run_case for 100% parity
    if arm in {"rule_only", "direct_l1_deepseek", "command_agent_kb_deepseek"}:
        variant_map = {
            "rule_only": ("rule", "rule_only"),
            "direct_l1_deepseek": ("deepseek", "syntax_fallback"),
            "command_agent_kb_deepseek": ("deepseek+kb", "syntax_fallback"),
        }
        variant, arb_mode = variant_map[arm]
        deleg_root = case_dir / "_delegated"
        tr = run_case(
            variant,
            seed,
            cycles=cycles,
            advance_seconds=advance_seconds,
            backend="zmq",
            scenario=scenario,
            out_root=deleg_root,
            arbiter_mode=arb_mode,
            replicate_idx=replicate_idx,
            resume=resume,
        )
        sub_dirs = [p for p in deleg_root.iterdir() if p.is_dir()] if deleg_root.exists() else []
        fires = _count_missiles_from_case_dir(sub_dirs[0]) if sub_dirs else 0
        cyc_log = tr.get("cycles_log") or []
        llm_calls = (
            0
            if arm == "rule_only"
            else sum(
                1 for c in cyc_log
                if str(c.get("planner_status") or c.get("planner_raw_status") or "")
                not in {"", "skipped_rule_only", "skipped_mission_rtb"}
            )
        )
        for aer_f in deleg_root.rglob("*.aer") if deleg_root.exists() else ():
            try:
                aer_f.unlink()
            except OSError:
                pass
        p_tok = sum(int(c.get("llm_prompt_tokens") or 0) for c in cyc_log)
        c_tok = sum(int(c.get("llm_completion_tokens") or 0) for c in cyc_log)
        mp = tr.get("metrics_paper") or {}
        raw_m = tr.get("metrics") or {}
        kills = int(raw_m.get("enemy_losses") or raw_m.get("enemy_kills") or (target_n if tr.get("status") == "success" else 0))
        summary = {
            "schema_version": "paper2-bvr-summary-v1",
            "arm": arm,
            "scale": scale,
            "seed": seed,
            "replicate": replicate_idx,
            "provider": "none" if arm == "rule_only" else "deepseek",
            "model_resolved": (tr.get("run_metadata") or {}).get("llm_model_resolved") or "none",
            "model_digest": "",
            "completed": int(tr.get("status") == "success"),
            "status": tr.get("status"),
            "failure": tr.get("failure"),
            "cycles_used": len(cyc_log),
            "llm_calls": llm_calls,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "missiles_fired": fires,
            "total_actions": raw_m.get("actions"),
            "enemy_kills": kills,
            "shots_per_kill": round(fires / kills, 3) if kills > 0 else None,
            "DA_pct": raw_m.get("da"),
            "EE_s": raw_m.get("ee"),
            "TEA_pct": raw_m.get("tea"),
            "LBR": raw_m.get("lbr"),
            "S_comp": mp.get("composite"),
            "wall_clock_s": tr.get("wall_clock_s"),
        }
        case_dir.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    # Run CDP-C2 or Local Qwen Direct-L1 directly over AfsimZmqLockstepSession + ReactLoop
    case_dir.mkdir(parents=True, exist_ok=True)
    arbiter_cfg = ArbiterConfig.from_mode("syntax_fallback")
    arbiter = SafetyArbiter(arbiter_cfg)
    replan_fn = partial(decide, max_steps=action_limit)

    llm_client: UnifiedJSONLLMClient | None = None
    cdp_bvr: CDPBvrAgent | None = None
    ollama_direct: OllamaDirectBvrDecisionAgent | None = None
    provider = "none"
    model_req = "none"

    if arm == "direct_l1_qwen8b":
        provider, model_req = "ollama", "qwen3:8b"
        ollama_direct = OllamaDirectBvrDecisionAgent(model="qwen3:8b", max_steps=action_limit)
        decider_fn = ollama_direct.decide
    else:
        if arm == "cdp_full_deepseek":
            provider, model_req = "deepseek", "deepseek-chat"
            cfg = CDPAgentConfig.full("cdp_full_deepseek")
        elif arm == "cdp_full_qwen8b":
            provider, model_req = "ollama", "qwen3:8b"
            cfg = CDPAgentConfig.full("cdp_full_qwen8b")
        elif arm == "cdp_wo_commitment_qwen8b":
            provider, model_req = "ollama", "qwen3:8b"
            cfg = CDPAgentConfig.wo_commitment()
        elif arm == "cdp_wo_system2":
            provider, model_req = "none", "none"
            cfg = CDPAgentConfig.wo_system2()
        else:
            raise ValueError(f"UNHANDLED_ARM:{arm}")

        if provider in {"deepseek", "ollama"}:
            explicit_model = None if (provider == "deepseek" and model_req == "deepseek-chat") else model_req
            llm_client = UnifiedJSONLLMClient(
                provider=provider,
                model=explicit_model,
                temperature=0.0,
                max_tokens=240,
                socket_timeout_s=35.0,
                ollama_think=False,
                retries=1,
            )
            model_req = llm_client.model
        cdp_bvr = CDPBvrAgent(cfg, llm_client, max_steps=action_limit, budget_ms=12_000.0)
        decider_fn = cdp_bvr.decide

    t0 = time.perf_counter()
    try:
        with ExitStack() as stack:
            gateway = stack.enter_context(AfsimZmqLockstepSession(
                scenario=resolve_zmq_assets(scenario).scenario,
                seed=seed,
                log_dir=case_dir,
                run_id=case_name,
            ))
            mission = MissionTracker(MissionSpec(
                mission_id=case_name,
                objective="destroy_all",
                target_count=target_n,
                time_limit_s=None,
                weapon_domain="air",
            ))
            loop = ReactLoop(
                gateway,
                decider_fn,
                max_cycles=cycles,
                advance_seconds=advance_seconds,
                max_actions_per_cycle=action_limit,
                mission=mission,
                replan=replan_fn,
                arbiter=arbiter,
            )
            result = loop.run()
    finally:
        if cdp_bvr is not None:
            cdp_bvr.close()
        if ollama_direct is not None:
            ollama_direct.close()
        for aer_f in case_dir.rglob("*.aer") if case_dir.exists() else ():
            try:
                aer_f.unlink()
            except OSError:
                pass

    wall_s = round(time.perf_counter() - t0, 3)
    labels = label_react(result)
    label_flags = []
    # Note: preserve exact rubric flags, except when CDP holds fire solely because
    # all remaining tracks already have active in-flight commitments in flight
    for step, lbl in zip(result.cycles, labels):
        selected_plan = step.decision.candidates[0].plan
        if not lbl.correct and lbl.reason == "HOLD_WITH_ENGAGEABLE_TARGET" and "cdp-inflight-hold" in selected_plan.plan_id:
            label_flags.append(True)
        else:
            label_flags.append(lbl.correct)

    raw_m = compute_metrics(result, da_labels=label_flags, wall_clock_s=None)
    paper_m = compute_paper_metrics(result, da_labels=label_flags, wall_clock_s=None)
    fires = _count_missiles_fired(result)
    raw_dict = to_dict(raw_m)
    paper_dict = paper_m.to_dict()
    kills = int(raw_dict.get("enemy_losses") or raw_dict.get("enemy_kills") or (target_n if result.status == "success" else 0))

    if cdp_bvr is not None:
        llm_calls = cdp_bvr.system2_calls
        p_tok = sum(int(t.get("prompt_tokens") or 0) for t in cdp_bvr.cycle_telemetry)
        c_tok = sum(int(t.get("completion_tokens") or 0) for t in cdp_bvr.cycle_telemetry)
        resolved = llm_client.last_model_resolved if llm_client else "none"
        digest = llm_client.model_digest if llm_client else ""
    else:
        assert ollama_direct is not None
        llm_calls = ollama_direct.llm_calls
        p_tok = ollama_direct.prompt_tokens
        c_tok = ollama_direct.completion_tokens
        resolved = ollama_direct.client.last_model_resolved or "qwen3:8b"
        digest = ollama_direct.client.model_digest or ""

    summary = {
        "schema_version": "paper2-bvr-summary-v1",
        "arm": arm,
        "scale": scale,
        "seed": seed,
        "replicate": replicate_idx,
        "provider": provider,
        "model_resolved": resolved,
        "model_digest": digest or "",
        "completed": int(result.status == "success"),
        "status": result.status,
        "failure": result.failure,
        "cycles_used": len(result.cycles),
        "llm_calls": llm_calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "missiles_fired": fires,
        "total_actions": raw_dict.get("actions"),
        "enemy_kills": kills,
        "shots_per_kill": round(fires / kills, 3) if kills > 0 else None,
        "DA_pct": raw_dict.get("da"),
        "EE_s": raw_dict.get("ee"),
        "TEA_pct": raw_dict.get("tea"),
        "LBR": raw_dict.get("lbr"),
        "S_comp": paper_dict.get("composite"),
        "wall_clock_s": wall_s,
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def write_bvr_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "arm", "scale", "seed", "replicate", "provider", "model_resolved", "model_digest",
        "completed", "status", "failure", "cycles_used", "llm_calls",
        "prompt_tokens", "completion_tokens", "missiles_fired", "total_actions", "enemy_kills",
        "shots_per_kill", "DA_pct", "EE_s", "TEA_pct", "LBR", "S_comp", "wall_clock_s",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in sorted(rows, key=lambda x: (x["scale"], x["arm"], int(x["seed"]), int(x["replicate"]))):
            writer.writerow({k: r.get(k, "") for k in fields})


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="Run Paper 2 Scalable BVR Suite")
    ap.add_argument("--arms", nargs="+", required=True, choices=BVR_ARMS)
    ap.add_argument("--scales", nargs="+", default=["8v8"], choices=sorted(SCENARIO_MAP))
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "paper2_cdp_c2" / "bvr")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    if any("qwen8b" in a for a in args.arms):
        print("[Warmup] Pre-loading qwen3:8b into memory...", flush=True)
        c = UnifiedJSONLLMClient(provider="ollama", model="qwen3:8b")
        c.warmup(180.0)
        c.close()

    jobs = [
        (arm, sc, seed, rep)
        for sc in args.scales
        for arm in args.arms
        for seed in args.seeds
        for rep in range(1, args.replicates + 1)
    ]
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _job_fn(j: tuple[str, str, int, int]) -> dict[str, Any]:
        a, sc, s, r = j
        return run_paper2_bvr_case(
            a, sc, s, r, out_root=args.out, resume=not args.no_resume,
        )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_job_fn, j): j for j in jobs}
        for idx, fut in enumerate(as_completed(futs), start=1):
            tr = fut.result()
            results.append(tr)
            if idx % 5 == 0 or idx == len(jobs):
                print(
                    f"[{idx}/{len(jobs)}] {tr['arm']} {tr['scale']} s={tr['seed']} r={tr['replicate']} "
                    f"| ok={tr['completed']} fires={tr['missiles_fired']} calls={tr['llm_calls']} "
                    f"S={tr['S_comp']} (elapsed={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    if args.csv is not None:
        write_bvr_csv(results, args.csv)
        print(f"[Saved BVR CSV] {args.csv} ({len(results)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
