"""Paper 2 Experiment Runner: Sealed 420s Fog-of-War Cognitive IADS Suite.

Supports:
1. Main 30-seed CRN comparison & strictly orthogonal single-factor ablations.
2. Dual model backbones: cloud ``deepseek-chat`` and local weight-pinned Ollama
   ``qwen3:8b`` / ``qwen3:32b``.
3. Edge compute & per-cycle time-budget stress testing (``--budget-ms``).
4. Resume-safe per-case ``transcript.json`` caching + SHA-256 sealed-scenario
   integrity checks before and after every run.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from command_agent.cdp_agent import CDPAgentConfig, CDPIadsAgent, IadsMacroPolicy  # noqa: E402
from command_agent.domain import Action, Receipt, utc_now  # noqa: E402
from command_agent.llm_backends import UnifiedJSONLLMClient  # noqa: E402
from command_agent.us_iads_lockstep import (  # noqa: E402
    C2Order,
    C2_SYSTEM_PROMPT,
    DEFAULT_US_IADS_DIR,
    SHOOTER_ALT_CEILING_M,
    SHOOTER_MAX_RANGE_M,
    SHOOTER_MIN_AMMO,
    _own_unit_coords,
    _parse_post_run_metrics,
    _shooter_distance_m,
    c2_rule_plan,
    detect_inbound_arm_radars,
    materialize_us_iads_wrapper,
     run_us_iads_case,
    validate_c2_order,
    verify_sealed_us_iads_hashes,
)
from command_agent.zmq_gateway import AfsimZmqLockstepSession  # noqa: E402


# Supported Paper 2 arms: (provider, model_name, kind, cdp_config_or_legacy_mode)
ARM_SPECS: dict[str, tuple[str | None, str | None, str, Any]] = {
    "rule_only": (None, None, "legacy", "rule_only"),
    "direct_l1_deepseek": ("deepseek", "deepseek-chat", "direct_l1", None),
    "direct_l1_qwen8b": ("ollama", "qwen3:8b", "direct_l1", None),
    "direct_l1_qwen32b": ("ollama", "qwen3:32b", "direct_l1", None),
    "static_arbiter_deepseek": ("deepseek", "deepseek-chat", "legacy", "full_arbiter"),
    "cdp_full_deepseek": ("deepseek", "deepseek-chat", "cdp", CDPAgentConfig.full("cdp_full_deepseek")),
    "cdp_full_qwen8b": ("ollama", "qwen3:8b", "cdp", CDPAgentConfig.full("cdp_full_qwen8b")),
    "cdp_full_qwen32b": ("ollama", "qwen3:32b", "cdp", CDPAgentConfig.full("cdp_full_qwen32b")),
    "cdp_wo_system2": (None, None, "cdp", CDPAgentConfig.wo_system2()),
    "cdp_wo_belief_qwen8b": ("ollama", "qwen3:8b", "cdp", CDPAgentConfig.wo_belief()),
    "cdp_wo_commitment_qwen8b": ("ollama", "qwen3:8b", "cdp", CDPAgentConfig.wo_commitment()),
    "cdp_wo_gate_qwen8b": ("ollama", "qwen3:8b", "cdp", CDPAgentConfig.wo_gate()),
    "cdp_wo_belief_deepseek": ("deepseek", "deepseek-chat", "cdp", CDPAgentConfig.wo_belief()),
    "cdp_wo_commitment_deepseek": ("deepseek", "deepseek-chat", "cdp", CDPAgentConfig.wo_commitment()),
    "cdp_wo_gate_deepseek": ("deepseek", "deepseek-chat", "cdp", CDPAgentConfig.wo_gate()),
    "cdp_wo_system2_misprior": (
        None,
        None,
        "cdp",
        CDPAgentConfig(
            arm_name="cdp_wo_system2_misprior",
            enable_system2=False,
            initial_iads_policy=IadsMacroPolicy.uncalibrated_standoff_prior(),
        ),
    ),
    "cdp_full_deepseek_misprior": (
        "deepseek",
        "deepseek-chat",
        "cdp",
        CDPAgentConfig(
            arm_name="cdp_full_deepseek_misprior",
            enable_system2=True,
            initial_iads_policy=IadsMacroPolicy.uncalibrated_standoff_prior(),
        ),
    ),
}


def _compact_direct_prompt(domain_state: dict[str, Any], obs) -> str:
    unit_coords = _own_unit_coords(obs)
    tracks = [
        t for t in (domain_state.get("tracks") or [])
        if float(t.get("speed_mps") or 0.0) >= 15.0
        and float(t.get("range_m") or 999_999.0) <= 75_000.0
    ]
    tracks.sort(key=lambda t: (
        0 if float(t.get("speed_mps") or 0) > 650 else 1,
        float(t.get("tta_asset_s") or 9999.0) if float(t.get("tta_asset_s") or -1) > 0 else 9999.0,
        float(t.get("range_m") or 999999.0),
    ))
    compact_tracks = []
    for t in tracks[:10]:
        in_range = [
            uid for uid, max_r in SHOOTER_MAX_RANGE_M.items()
            if _shooter_distance_m(uid, t, unit_coords) <= max_r
            and float(t.get("alt_m") or 0.0) <= SHOOTER_ALT_CEILING_M[uid]
        ]
        compact_tracks.append({
            "id": t.get("id"),
            "range_m": round(float(t.get("range_m") or 0.0), 0),
            "alt_m": round(float(t.get("alt_m") or 0.0), 0),
            "speed_mps": round(float(t.get("speed_mps") or 0.0), 1),
            "tta_asset_s": round(float(t.get("tta_asset_s") or -1.0), 1),
            "sentinel_range_m": round(float(t.get("sentinel_range_m") or -1.0), 0),
            "heading_to_radar_deg": round(float(t.get("heading_to_radar_deg") or -1.0), 1),
            "est_rcs_dbsm": round(float(t.get("est_rcs_dbsm") or -99.0), 1),
            "rcs_variance": round(float(t.get("rcs_variance") or 0.0), 2),
            "eoir_status": t.get("eoir_status"),
            "pending_tasks": t.get("pending_tasks", 0),
            "shots_assigned": t.get("shots_assigned", 0),
            "eligible_shooters": in_range,
        })
    payload = {
        "time_s": domain_state.get("time_s"),
        "asset_hp": domain_state.get("asset_hp"),
        "defense_cost": domain_state.get("defense_cost"),
        "radars": domain_state.get("radars"),
        "units": domain_state.get("units"),
        "tracks": compact_tracks,
    }
    return json.dumps(payload, ensure_ascii=False) + " /no_think"


def _parse_direct_orders(parsed: dict[str, Any] | None) -> list[C2Order] | None:
    if not isinstance(parsed, dict):
        return None
    raw_orders = parsed.get("orders")
    if not isinstance(raw_orders, list):
        return None
    orders: list[C2Order] = []
    for item in raw_orders[:14]:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("tool_id") or "")
        args = item.get("arguments")
        if tid and isinstance(args, dict):
            orders.append(C2Order(tool_id=tid, arguments=dict(args)))
    return orders


def _submit_iads_orders(gateway, obs, run_id: str, cycle_idx: int, orders: list[C2Order]) -> list[Receipt]:
    receipts: list[Receipt] = []
    for idx, order in enumerate(orders, start=1):
        act = Action(
            schema_version="action-v1",
            action_id=f"c{cycle_idx}-a{idx}",
            run_id=run_id,
            plan_id=f"plan-c{cycle_idx}",
            step_id=f"step-{idx}",
            observation_id=obs.observation_id,
            approval_ref=None,
            created_at_utc=utc_now(),
            tool_id=order.tool_id,
            arguments=order.arguments,
        )
        rcpt = gateway.submit(act)
        receipts.append(rcpt)
    return receipts


def run_paper2_iads_case(
    arm: str,
    seed: int,
    *,
    out_root: Path,
    scenario_dir: Path = DEFAULT_US_IADS_DIR,
    step_seconds: float = 5.0,
    max_cycles: int = 84,
    budget_ms: float | None = 12_000.0,
    timeout_policy: str = "fallback",  # "fallback" | "drop"
    resume: bool = True,
) -> dict[str, Any]:
    """Execute one 420s sealed IADS episode for any Paper 2 arm."""
    if arm not in ARM_SPECS:
        raise ValueError(f"UNKNOWN_PAPER2_ARM:{arm}")

    provider, model_name, kind, spec_obj = ARM_SPECS[arm]
    budget_tag = f"-b{int(budget_ms)}" if budget_ms is not None and budget_ms < 10_000 else ""
    case_name = f"{arm}{budget_tag}-seed{seed}"
    case_dir = Path(out_root) / case_name
    transcript_path = case_dir / "transcript.json"

    if resume and transcript_path.exists():
        try:
            cached = json.loads(transcript_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("schema_version") == "paper2-iads-transcript-v1":
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    if kind == "legacy":
        # Delegate legacy rule_only / static_arbiter_deepseek directly to verified runner
        legacy = run_us_iads_case(
            str(spec_obj),
            seed,
            out_root=out_root / "_legacy_delegate" / arm,
            scenario_dir=scenario_dir,
            step_seconds=step_seconds,
            max_cycles=max_cycles,
            tau_max_ms=budget_ms or 15_000.0,
            resume=resume,
        )
        metrics = legacy.get("iads_metrics") or legacy.get("outcomes") or {}
        cyc_logs = legacy.get("cycles_log") or []
        llm_calls = (
            0
            if arm == "rule_only"
            else sum(
                1 for c in cyc_logs
                if (c.get("planner_raw_status") or c.get("planner_status"))
                not in {None, "skipped_rule_only", "skipped_empty_airspace"}
            )
        )
        p_toks = sum(int(c.get("llm_prompt_tokens") or 0) for c in cyc_logs)
        c_toks = sum(int(c.get("llm_completion_tokens") or 0) for c in cyc_logs)
        lats = [
            float(c.get("llm_latency_ms") or c.get("planner_latency_ms") or 0.0)
            for c in cyc_logs
            if float(c.get("llm_latency_ms") or c.get("planner_latency_ms") or 0.0) > 0
        ]
        wrapped = {
            "schema_version": "paper2-iads-transcript-v1",
            "arm": arm,
            "seed": seed,
            "provider": provider or "none",
            "model_requested": model_name or "none",
            "model_resolved": (legacy.get("run_metadata") or {}).get("llm_model_resolved") or "none",
            "model_digest": None,
            "budget_ms": budget_ms,
            "wall_time_s": round(float(legacy.get("wall_clock_s") or legacy.get("wall_time_s") or 0.0), 2),
            "cycles_executed": len(cyc_logs),
            "llm_calls": llm_calls,
            "llm_timeouts": sum(
                1 for c in cyc_logs
                if (c.get("planner_raw_status") or c.get("planner_status")) == "api_timeout"
            ),
            "total_prompt_tokens": p_toks,
            "total_completion_tokens": c_toks,
            "mean_llm_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
            "max_llm_latency_ms": round(max(lats), 2) if lats else 0.0,
            "orders_submitted": sum(int(c.get("orders_sent") or c.get("xio_calls_total") or 0) for c in cyc_logs),
            "kernel_rejections": sum(
                int(c.get("orders_sent") or c.get("xio_calls_total") or 0)
                - int(c.get("orders_accepted") or c.get("xio_calls_accepted") or 0)
                for c in cyc_logs
            ),
            "pruned_suborders": sum(int(c.get("steps_pruned") or 0) for c in cyc_logs),
            "outcomes": metrics,
            "commitment_summary": None,
            "policy_history": [],
        }
        case_dir.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(json.dumps(wrapped, ensure_ascii=False, indent=2), encoding="utf-8")
        return wrapped

    verify_sealed_us_iads_hashes(scenario_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    port_file = case_dir / "zmq_port_handshake.json"
    run_id = f"p2-iads-{case_name}"
    wrapper_path = materialize_us_iads_wrapper(
        case_dir,
        seed=seed,
        run_id=run_id,
        port_file=port_file,
        scenario_dir=scenario_dir,
        initial_sim_time_s=step_seconds,
        end_time_s=step_seconds * max_cycles,
    )

    llm_client: UnifiedJSONLLMClient | None = None
    if provider is not None:
        max_tok = 380 if kind == "direct_l1" else 220
        explicit_model = None if (provider == "deepseek" and model_name == "deepseek-chat") else model_name
        llm_client = UnifiedJSONLLMClient(
            provider=provider,
            model=explicit_model,
            temperature=0.0,
            max_tokens=max_tok,
            socket_timeout_s=max(35.0, ((budget_ms or 15_000.0) / 1000.0) + 15.0),
            ollama_think=False,
            retries=0 if (budget_ms is not None and budget_ms <= 6500.0) else 1,
        )
        model_name = llm_client.model

    cdp_agent: CDPIadsAgent | None = None
    if kind == "cdp":
        assert isinstance(spec_obj, CDPAgentConfig)
        cdp_agent = CDPIadsAgent(spec_obj, llm_client)

    cycles_log: list[dict[str, Any]] = []
    blink_issued = False
    final_domain_state: dict[str, Any] | None = None
    total_submitted = 0
    total_rejected = 0
    total_pruned = 0
    llm_calls = 0
    llm_timeouts = 0
    total_p_tok = 0
    total_c_tok = 0
    latencies: list[float] = []

    started = time.perf_counter()
    try:
        with AfsimZmqLockstepSession(
            scenario=wrapper_path,
            seed=seed,
            log_dir=case_dir,
            run_id=run_id,
            already_materialized=True,
            port_file=port_file,
            cwd=case_dir,
            startup_timeout_s=35.0,
        ) as gateway:
            for cycle_idx in range(1, max_cycles + 1):
                if gateway.is_terminal():
                    break
                obs = gateway.observe()
                domain_state = gateway.last_domain_state or {}
                final_domain_state = domain_state
                if float(domain_state.get("asset_hp", 100.0)) <= 0.0:
                    break

                if kind == "cdp":
                    assert cdp_agent is not None
                    orders, tel = cdp_agent.step(
                        cycle_idx, domain_state, obs, budget_ms=budget_ms,
                    )
                    if tel["llm_called"]:
                        llm_calls += 1
                        latencies.append(float(tel["latency_ms"]))
                        total_p_tok += int(tel["prompt_tokens"] or 0)
                        total_c_tok += int(tel["completion_tokens"] or 0)
                        if "timeout" in str(tel["planner_status"]):
                            llm_timeouts += 1
                else:
                    # Direct-Action per-cycle LLM + L1 contract pruning baseline
                    tracks = [
                        t for t in (domain_state.get("tracks") or [])
                        if float(t.get("speed_mps") or 0.0) >= 15.0
                        and float(t.get("range_m") or 999_999.0) <= 75_000.0
                    ]
                    arm_radars = detect_inbound_arm_radars(domain_state, already_blinked=blink_issued)
                    if not tracks and not arm_radars:
                        orders = []
                        tel = {
                            "cycle": cycle_idx,
                            "sim_time_s": float(domain_state.get("time_s") or obs.sim_time_s),
                            "llm_called": False,
                            "planner_status": "skipped_empty_airspace",
                            "latency_ms": 0.0,
                        }
                    else:
                        assert llm_client is not None
                        llm_calls += 1
                        res = llm_client.query_json(
                            C2_SYSTEM_PROMPT + "\n/no_think",
                            _compact_direct_prompt(domain_state, obs),
                            budget_ms=budget_ms,
                        )
                        latencies.append(res.latency_ms)
                        total_p_tok += int(res.prompt_tokens or 0)
                        total_c_tok += int(res.completion_tokens or 0)
                        if res.status == "timeout":
                            llm_timeouts += 1

                        cand_orders = _parse_direct_orders(res.parsed_json) if res.ok else None
                        if cand_orders is None:
                            if timeout_policy == "drop" and res.status == "timeout":
                                orders = []
                            else:
                                orders = c2_rule_plan(domain_state, obs, already_blinked=blink_issued)
                        else:
                            valid_orders: list[C2Order] = []
                            reserved_ammo: Counter[str] = Counter()
                            pruned_here = 0
                            for cand in cand_orders:
                                ok, _ = validate_c2_order(cand, domain_state, obs, reserved_ammo)
                                if ok:
                                    valid_orders.append(cand)
                                    if cand.tool_id == "IADS_ENGAGE":
                                        sid = str(cand.arguments["shooter_id"])
                                        reserved_ammo[sid] += SHOOTER_MIN_AMMO[sid]
                                else:
                                    pruned_here += 1
                            total_pruned += pruned_here
                            if valid_orders or pruned_here == 0:
                                orders = valid_orders
                            else:
                                orders = c2_rule_plan(domain_state, obs, already_blinked=blink_issued)

                        tel = {
                            "cycle": cycle_idx,
                            "sim_time_s": float(domain_state.get("time_s") or obs.sim_time_s),
                            "llm_called": True,
                            "planner_status": res.status,
                            "latency_ms": res.latency_ms,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                        }

                receipts = _submit_iads_orders(gateway, obs, run_id, cycle_idx, orders)
                accepted_flags = [bool(r.accepted) for r in receipts]
                for o, acc in zip(orders, accepted_flags):
                    if acc and o.tool_id == "RADAR_BLINK" and o.arguments.get("radar_id") == "sentinel_radar":
                        blink_issued = True

                if cdp_agent is not None:
                    cdp_agent.register_accepted_orders(
                        float(domain_state.get("time_s") or obs.sim_time_s),
                        domain_state,
                        obs,
                        orders,
                        accepted_flags,
                    )

                sub_n = len(receipts)
                acc_n = sum(1 for a in accepted_flags if a)
                total_submitted += sub_n
                total_rejected += (sub_n - acc_n)

                gateway.advance(step_seconds)
                tel["orders_submitted"] = sub_n
                tel["orders_accepted"] = acc_n
                cycles_log.append(tel)
    finally:
        if cdp_agent is not None:
            cdp_agent.close()
        elif llm_client is not None:
            llm_client.close()
        aer_file = case_dir / "output" / "us_iads_cog.aer"
        if aer_file.exists():
            try:
                aer_file.unlink()
            except OSError:
                pass

    wall_s = round(time.perf_counter() - started, 2)
    verify_sealed_us_iads_hashes(scenario_dir)
    outcomes = _parse_post_run_metrics(case_dir, final_domain_state)

    resolved_model = (
        llm_client.last_model_resolved if llm_client is not None else "none"
    )
    digest = llm_client.model_digest if llm_client is not None else None

    transcript = {
        "schema_version": "paper2-iads-transcript-v1",
        "arm": arm,
        "seed": seed,
        "provider": provider or "none",
        "model_requested": model_name or "none",
        "model_resolved": resolved_model or "none",
        "model_digest": digest,
        "budget_ms": budget_ms,
        "timeout_policy": timeout_policy,
        "wall_time_s": wall_s,
        "cycles_executed": len(cycles_log),
        "llm_calls": llm_calls,
        "llm_timeouts": llm_timeouts,
        "total_prompt_tokens": total_p_tok,
        "total_completion_tokens": total_c_tok,
        "mean_llm_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "max_llm_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        "orders_submitted": total_submitted,
        "kernel_rejections": total_rejected,
        "pruned_suborders": total_pruned,
        "outcomes": outcomes,
        "commitment_summary": cdp_agent.ledger.summary() if cdp_agent is not None else None,
        "policy_history": cdp_agent.policy_history if cdp_agent is not None else [],
        "cycles_log": cycles_log,
    }
    transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    return transcript


def write_iads_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arm", "seed", "provider", "model_requested", "model_resolved", "model_digest",
        "budget_ms", "wall_time_s", "cycles_executed", "llm_calls", "llm_timeouts",
        "total_prompt_tokens", "total_completion_tokens", "mean_llm_latency_ms", "max_llm_latency_ms",
        "orders_submitted", "kernel_rejections", "pruned_suborders",
        "Asset_Survived", "Asset_Final_HP", "Total_Defense_Cost", "Decoy_Wasted_Cost",
        "Decoy_Waste_Ratio", "Leaker_Count", "Radar_Damage_Events", "Radar_Survival_Count",
        "ARM_Fires", "ARM_Seeker_Lost", "EMCON_Blink_Count",
        "cmt_registered", "cmt_confirmed", "cmt_mismatch",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for tr in sorted(rows, key=lambda r: (str(r["arm"]), int(r["seed"]))):
            out = tr.get("outcomes") or {}
            cmt = tr.get("commitment_summary") or {}
            writer.writerow({
                "arm": tr["arm"],
                "seed": tr["seed"],
                "provider": tr["provider"],
                "model_requested": tr["model_requested"],
                "model_resolved": tr["model_resolved"],
                "model_digest": tr.get("model_digest") or "",
                "budget_ms": tr.get("budget_ms") or "",
                "wall_time_s": tr["wall_time_s"],
                "cycles_executed": tr["cycles_executed"],
                "llm_calls": tr["llm_calls"],
                "llm_timeouts": tr["llm_timeouts"],
                "total_prompt_tokens": tr["total_prompt_tokens"],
                "total_completion_tokens": tr["total_completion_tokens"],
                "mean_llm_latency_ms": tr["mean_llm_latency_ms"],
                "max_llm_latency_ms": tr["max_llm_latency_ms"],
                "orders_submitted": tr["orders_submitted"],
                "kernel_rejections": tr["kernel_rejections"],
                "pruned_suborders": tr["pruned_suborders"],
                "Asset_Survived": int(bool(out.get("Asset_Survived"))),
                "Asset_Final_HP": out.get("Asset_Final_HP"),
                "Total_Defense_Cost": out.get("Total_Defense_Cost"),
                "Decoy_Wasted_Cost": out.get("Decoy_Wasted_Cost"),
                "Decoy_Waste_Ratio": out.get("Decoy_Waste_Ratio"),
                "Leaker_Count": out.get("Leaker_Count"),
                "Radar_Damage_Events": out.get("Radar_Damage_Events"),
                "Radar_Survival_Count": out.get("Radar_Survival_Count"),
                "ARM_Fires": out.get("ARM_Fires"),
                "ARM_Seeker_Lost": out.get("ARM_Seeker_Lost"),
                "EMCON_Blink_Count": out.get("EMCON_Blink_Count"),
                "cmt_registered": cmt.get("total_registered", ""),
                "cmt_confirmed": cmt.get("confirmed_effects", ""),
                "cmt_mismatch": cmt.get("mismatch_expired", ""),
            })


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="Run Paper 2 Sealed Cognitive IADS Suite")
    ap.add_argument("--arms", nargs="+", required=True, choices=sorted(ARM_SPECS))
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "paper2_cdp_c2" / "iads")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--budget-ms", type=float, default=12_000.0)
    ap.add_argument("--timeout-policy", choices=["fallback", "drop"], default="fallback")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    # Warm up only local Ollama models that actually have uncached jobs to execute
    budget_tag = f"-b{int(args.budget_ms)}" if args.budget_ms is not None and args.budget_ms < 10_000 else ""
    ollama_models = {
        ARM_SPECS[a][1]
        for a in args.arms
        if ARM_SPECS[a][0] == "ollama"
        and ARM_SPECS[a][1]
        and (
            args.no_resume
            or any(not (args.out / f"{a}{budget_tag}-seed{s}" / "transcript.json").exists() for s in args.seeds)
        )
    }
    for m in sorted(ollama_models):
        print(f"[Warmup] Pre-loading local Ollama model {m} into memory...", flush=True)
        client = UnifiedJSONLLMClient(provider="ollama", model=m)
        warm_ms = client.warmup(timeout_s=360.0)
        client.close()
        print(f"[Warmup Done] {m} ready in {warm_ms:.1f} ms (digest={str(client.model_digest)[:16]})", flush=True)

    jobs = [(arm, seed) for arm in args.arms for seed in args.seeds]
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _run_one(job: tuple[str, int]) -> dict[str, Any]:
        arm_name, s = job
        return run_paper2_iads_case(
            arm_name,
            s,
            out_root=args.out,
            budget_ms=args.budget_ms,
            timeout_policy=args.timeout_policy,
            resume=not args.no_resume,
        )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_run_one, j): j for j in jobs}
        for idx, fut in enumerate(as_completed(futs), start=1):
            arm_name, s = futs[fut]
            tr = fut.result()
            results.append(tr)
            out = tr["outcomes"]
            print(
                f"[{idx}/{len(jobs)}] {arm_name} seed={s} | HP={out['Asset_Final_HP']:.1f} "
                f"Cost={out['Total_Defense_Cost']:.1f} Decoy%={100*out['Decoy_Waste_Ratio']:.1f}% "
                f"LLMCalls={tr['llm_calls']} Wall={tr['wall_time_s']:.1f}s (elapsed={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if args.csv is not None:
        write_iads_csv(results, args.csv)
        print(f"[Saved CSV] {args.csv} ({len(results)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
