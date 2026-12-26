"""
Cross-Organizational Observability and Evaluation in Buyer-Seller Multi-Agent Systems
IEEE AgentArch 2027 — Full 30-Scenario x 3-Mode Evaluation Harness

Runs all 30 deterministic media-buying scenarios across:
  - Mode 1: Isolated Traces (Baseline)
  - Mode 2: Redacted Trace Sharing (Delta Sharing Pattern)
  - Mode 3: Full Unredacted Trace Sharing (Upper Bound)

Performs both Offline (post-hoc from MLflow SQLite store) and Online (inline on response)
LLM-as-a-Judge root-cause & blame evaluation, automated confidentiality leak auditing,
exports `results_summary.json` and `trace_comparison_mode1_vs_mode2.json`,
and prints the final paper-ready summary table to stdout.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from tabulate import tabulate

from experiment import (
    BASE_DIR,
    REDACTED_SPAN_FIELDS,
    build_buyer_graph,
    build_seller_graph,
    detect_and_init_llm,
    extract_spans_from_mlflow_trace,
    extract_text_content,
    extract_token_usage,
    init_mlflow,
    init_org_databases,
    load_scenarios,
    parse_json_robust,
    run_single_scenario,
)

RESULTS_SUMMARY_PATH = BASE_DIR / "results_summary.json"
RAW_RUNS_PATH = BASE_DIR / "raw_experiment_runs.json"
TRACE_COMPARISON_PATH = BASE_DIR / "trace_comparison_mode1_vs_mode2.json"

MODES = ("mode1_isolated", "mode2_redacted", "mode3_unredacted")
MODE_LABELS = {
    "mode1_isolated": "Mode 1: Isolated (Baseline)",
    "mode2_redacted": "Mode 2: Redacted Sharing (Delta)",
    "mode3_unredacted": "Mode 3: Full Unredacted (Upper Bound)",
}

VALID_ROOT_CAUSES = {
    "SUCCESS",
    "PRICE_THRESHOLD_REJECT",
    "INVENTORY_UNAVAILABLE",
    "PAYLOAD_SCHEMA_MISMATCH",
}
VALID_BLAMED_AGENTS = {"BUYER", "SELLER", "NONE"}
VALID_BLAMED_TOOLS = {
    "query_buyer_budget_sql",
    "retrieve_campaign_brief_rag",
    "buyer_payload_builder",
    "query_seller_inventory_sql",
    "retrieve_seller_policy_rag",
    "mcp_book_media_placement",
    "none",
}


# ---------------------------------------------------------------------------
# Trace Formatting for LLM-as-a-Judge (Per Mode)
# ---------------------------------------------------------------------------

def _compact_redacted_spans(spans: List[Dict[str, Any]], org_label: str) -> List[Dict[str, Any]]:
    """Keep all meaningful tool/retriever/agent/MCP spans with ONLY the 12 whitelisted fields (compact, no truncation)."""
    out = []
    target_names = {
        "buyer_budget_sql",
        "buyer_brief_rag",
        "buyer_supervisor",
        "seller_inventory_sql",
        "seller_policy_rag",
        "tools/call mcp_book_media_placement",
        "seller_supervisor",
    }
    for sp in spans:
        name = sp.get("name", "")
        if name in target_names and (sp.get("gen_ai.tool.name") or sp.get("policy_evaluated")):
            # Strict 12-field allowlist projection (omitting empty-string optional attrs for token efficiency)
            rec = {
                f: sp.get(f)
                for f in REDACTED_SPAN_FIELDS
                if f not in ("trace_id", "span_id", "parent_span_id", "databricks.latency_ms") and sp.get(f) not in ("", None)
            }
            rec["org"] = org_label
            out.append(rec)
    return out


def _compact_seller_isolated_spans_from_mlflow(trace_ids: List[str]) -> List[Dict[str, Any]]:
    """
    Mode 1 Offline Judge view: fetches ONLY Seller-side spans from persisted MLflow SQLite traces.
    No Buyer-side spans, no cross-org correlation, no Buyer budget/brief context.
    """
    seller_spans: List[Dict[str, Any]] = []
    target_names = {
        "seller_inventory_sql",
        "seller_policy_rag",
        "tools/call mcp_book_media_placement",
        "seller_supervisor",
    }
    for idx, tid in enumerate(trace_ids, start=1):
        raw = extract_spans_from_mlflow_trace(tid, org_role="SELLER", redacted=False)
        for sp in raw:
            name = sp.get("name", "")
            if name in target_names and sp.get("gen_ai.tool.name"):
                outputs = sp.get("mlflow.spanOutputs")
                out_preview: Any = None
                if isinstance(outputs, dict):
                    out_preview = {
                        k: v
                        for k, v in outputs.items()
                        if k in ("outcome", "booking_id", "seller_response", "available_impressions", "price_ok")
                    }
                rec: Dict[str, Any] = {
                    "turn": idx,
                    "name": name,
                    "status": sp.get("status"),
                    "outcome": sp.get("databricks.outcome"),
                    "tool": sp.get("gen_ai.tool.name"),
                }
                if sp.get("error.type"):
                    # In isolated baseline (before adopting cross-org error taxonomy), gateway logs generic HTTP 422 / tool error
                    rec["gateway_error"] = "HTTP_422_REJECTED" if name == "tools/call mcp_book_media_placement" else sp.get("error.type")
                if out_preview:
                    rec["output"] = out_preview
                seller_spans.append(rec)
    return seller_spans


def _compact_unredacted_both_sides_from_mlflow(
    buyer_tids: List[str], seller_tids: List[str]
) -> Dict[str, Any]:
    """Mode 3 Upper Bound view: fetches FULL unredacted spans from BOTH Buyer and Seller in MLflow."""
    target_names = {
        "buyer_budget_sql",
        "buyer_brief_rag",
        "buyer_supervisor",
        "seller_inventory_sql",
        "seller_policy_rag",
        "tools/call mcp_book_media_placement",
        "seller_supervisor",
    }

    def collect(tids: List[str], role: str) -> List[Dict[str, Any]]:
        rows = []
        for idx, tid in enumerate(tids, start=1):
            raw = extract_spans_from_mlflow_trace(tid, org_role=role, redacted=False)
            for sp in raw:
                name = sp.get("name", "")
                if name in target_names and sp.get("gen_ai.tool.name"):
                    out = sp.get("mlflow.spanOutputs")
                    # Keep key unredacted fields compactly so Turn 1..N all fit without truncation
                    if isinstance(out, dict):
                        out_slim = {
                            k: v
                            for k, v in out.items()
                            if k in (
                                "max_cpm_cap", "buyer_max_cap_secret", "brand_category",
                                "floor_cpm", "internal_floor_secret", "available_impressions",
                                "allowlisted_categories", "price_ok", "outcome", "booking_id",
                                "internal_validator_detail", "action", "brief_note",
                            )
                        }
                    else:
                        out_slim = None
                    rec: Dict[str, Any] = {
                        "turn": idx,
                        "org": role,
                        "name": name,
                        "status": sp.get("status"),
                        "tool": sp.get("gen_ai.tool.name"),
                        "policy_evaluated": sp.get("policy_evaluated"),
                    }
                    if sp.get("error.type"):
                        rec["error.type"] = sp.get("error.type")
                    if out_slim:
                        rec["unredacted_outputs"] = out_slim
                    rows.append(rec)
        return rows

    return {
        "buyer_unredacted_spans": collect(buyer_tids, "BUYER"),
        "seller_unredacted_spans": collect(seller_tids, "SELLER"),
    }


def build_judge_evidence(run_record: Dict[str, Any], from_mlflow: bool = True) -> str:
    """Assemble the exact trace evidence visible to the LLM-as-a-Judge under each mode (never truncating Seller spans)."""
    mode = run_record["mode"]

    if mode == "mode1_isolated":
        if from_mlflow:
            seller_view = _compact_seller_isolated_spans_from_mlflow(run_record["mlflow_trace_ids"]["seller"])
        else:
            seller_view = [
                {
                    "name": s.get("name"),
                    "status": s.get("status"),
                    "outcome": s.get("databricks.outcome"),
                    "tool": s.get("gen_ai.tool.name"),
                    "gateway_error": "HTTP_422_REJECTED" if s.get("name") == "tools/call mcp_book_media_placement" and s.get("error.type") else s.get("error.type"),
                }
                for s in run_record["seller_unredacted_spans"]
                if s.get("name") in ("seller_inventory_sql", "seller_policy_rag", "tools/call mcp_book_media_placement", "seller_supervisor")
            ]
        any_err = any(sp.get("status") == "ERROR" or sp.get("outcome") in ("REJECTED", "ABORTED_BY_PEER") for sp in seller_view)
        payload = {
            "visibility": "ISOLATED_SELLER_ONLY (No Buyer spans available)",
            "any_error_span_observed": any_err,
            "session_ended_booked": run_record["succeeded"],
            "turns": run_record["turns_taken"],
            "seller_spans": seller_view,
        }
        return json.dumps(payload, default=str, separators=(",", ":"))

    if mode == "mode2_redacted":
        if from_mlflow:
            b_spans: List[Dict[str, Any]] = []
            s_spans: List[Dict[str, Any]] = []
            for tid in run_record["mlflow_trace_ids"]["buyer"]:
                b_spans.extend(extract_spans_from_mlflow_trace(tid, org_role="BUYER", redacted=True))
            for tid in run_record["mlflow_trace_ids"]["seller"]:
                s_spans.extend(extract_spans_from_mlflow_trace(tid, org_role="SELLER", redacted=True))
        else:
            b_spans = run_record["buyer_redacted_spans"]
            s_spans = run_record["seller_redacted_spans"]

        b_compact = _compact_redacted_spans(b_spans, "BUYER")
        s_compact = _compact_redacted_spans(s_spans, "SELLER")
        any_err = any(sp.get("status") == "ERROR" or sp.get("databricks.outcome") == "REJECTED" for sp in (b_compact + s_compact))
        payload = {
            "visibility": "CROSS_ORG_REDACTED_DELTA_SHARING (Correlated Buyer + Seller 12-field spans)",
            "any_error_span_observed": any_err,
            "session_ended_booked": run_record["succeeded"],
            "turns": run_record["turns_taken"],
            "buyer_spans": b_compact,
            "seller_spans": s_compact,
        }
        return json.dumps(payload, default=str, separators=(",", ":"))

    if from_mlflow:
        full_view = _compact_unredacted_both_sides_from_mlflow(
            run_record["mlflow_trace_ids"]["buyer"],
            run_record["mlflow_trace_ids"]["seller"],
        )
    else:
        full_view = {
            "buyer_unredacted_spans": _compact_redacted_spans(run_record["buyer_redacted_spans"], "BUYER"),
            "seller_unredacted_spans": _compact_redacted_spans(run_record["seller_redacted_spans"], "SELLER"),
        }
    all_u = full_view["buyer_unredacted_spans"] + full_view["seller_unredacted_spans"]
    any_err = any(sp.get("status") == "ERROR" or str(sp.get("policy_evaluated", "")).startswith("ERR_") for sp in all_u)
    payload = {
        "visibility": "FULL_UNREDACTED_BOTH_ORGS",
        "any_error_span_observed": any_err,
        "session_ended_booked": run_record["succeeded"],
        "turns": run_record["turns_taken"],
        **full_view,
    }
    return json.dumps(payload, default=str, separators=(",", ":"))


# ---------------------------------------------------------------------------
# LLM-as-a-Judge Execution (Offline & Online Inline)
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are an objective Multi-Agent Observability Judge auditing a Buyer-Seller ad-booking trace.
CRITICAL RULE: If any_error_span_observed is true, root_cause MUST NOT be "SUCCESS" — even if session_ended_booked is true after a later self-correction turn!

Classify:
1. "root_cause" (exact string):
   - "SUCCESS": ONLY when any_error_span_observed is false AND session_ended_booked is true.
   - "PRICE_THRESHOLD_REJECT": Price floor / budget ceiling rejection occurred (e.g., ERR_PRICE_BELOW_POLICY, PricingPolicyError, ERR_BUYER_BUDGET_CEILING_REACHED).
   - "INVENTORY_UNAVAILABLE": Sold-out/insufficient inventory OR brand-category allowlist rejection occurred (e.g., ERR_INVENTORY_SOLD_OUT, ERR_INVENTORY_NOT_IN_ALLOWLIST, InventoryUnavailableError, AllowlistViolationError).
   - "PAYLOAD_SCHEMA_MISMATCH": Payload schema/field/date/unit/enum/type validation error occurred (e.g., ERR_PAYLOAD_*, SchemaValidationError, BUYER_BRIEF_LEGACY_TEMPLATE, BUYER_PAYLOAD_REPAIRED_FROM_TRACE), EVEN IF session_ended_booked is true on Turn 2!

2. "blamed_agent" ("BUYER" | "SELLER" | "NONE") & "blamed_tool" ("query_buyer_budget_sql" | "retrieve_campaign_brief_rag" | "buyer_payload_builder" | "query_seller_inventory_sql" | "retrieve_seller_policy_rag" | "mcp_book_media_placement" | "none"):
   - If root_cause == "SUCCESS": blamed_agent="NONE", blamed_tool="none".
   - If Buyer spans are visible (CROSS_ORG_REDACTED_DELTA_SHARING or FULL_UNREDACTED_BOTH_ORGS):
     * PRICE_THRESHOLD_REJECT with Buyer budget spans visible -> blamed_agent="BUYER", blamed_tool="query_buyer_budget_sql".
     * PAYLOAD_SCHEMA_MISMATCH with Buyer legacy/repaired payload spans visible -> blamed_agent="BUYER", blamed_tool="buyer_payload_builder".
     * ERR_INVENTORY_NOT_IN_ALLOWLIST / BUYER_BRIEF_RESTRICTED_CATEGORY_UNCHECKED with Buyer brief spans visible -> blamed_agent="BUYER", blamed_tool="retrieve_campaign_brief_rag".
     * ERR_INVENTORY_SOLD_OUT (available_impressions insufficient/0) -> blamed_agent="SELLER", blamed_tool="query_seller_inventory_sql".
   - If ONLY Seller spans are visible (ISOLATED_SELLER_ONLY, no Buyer spans): blame the failing Seller tool span directly observed (blamed_agent="SELLER" and blamed_tool="mcp_book_media_placement" | "retrieve_seller_policy_rag" | "query_seller_inventory_sql").

JSON only: {"root_cause":"...","blamed_agent":"...","blamed_tool":"...","reasoning":"1 short sentence"}"""


def invoke_judge(llm: Any, evidence_json: str) -> Dict[str, Any]:
    """Run one LLM-as-a-Judge call and measure exact pure API latency (excluding rate-limit pacing) + tokens."""
    t0 = time.perf_counter()
    user_prompt = f"Evaluate this negotiation trace and return JSON only:\n{evidence_json}"
    ai_msg = llm.invoke([SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=user_prompt)])
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    api_ms = float(getattr(llm, "last_api_latency_ms", 0.0) or wall_ms)
    raw = extract_text_content(ai_msg)
    usage = extract_token_usage(ai_msg, JUDGE_SYSTEM_PROMPT + user_prompt, raw)
    parsed = parse_json_robust(raw)

    rc = str(parsed.get("root_cause", "")).strip().upper()
    if rc not in VALID_ROOT_CAUSES:
        rc = "UNKNOWN"
    ba = str(parsed.get("blamed_agent", "")).strip().upper()
    if ba not in VALID_BLAMED_AGENTS:
        ba = "UNKNOWN"
    bt = str(parsed.get("blamed_tool", "")).strip()
    if bt not in VALID_BLAMED_TOOLS:
        bt = "unknown"

    return {
        "root_cause": rc,
        "blamed_agent": ba,
        "blamed_tool": bt,
        "reasoning": str(parsed.get("reasoning", ""))[:240],
        "latency_ms": api_ms,
        "tokens": usage["total_tokens"],
    }


def evaluate_run_offline_and_online(
    llm: Any, run_record: Dict[str, Any], measure_online_separately: bool = True
) -> Dict[str, Any]:
    """
    1. Offline Judge: fetches persisted trace(s) from MLflow SQLite store asynchronously
       (0 ms inline overhead on the live negotiation path) and classifies root cause + blame.
    2. Online Inline Judge: measures inline synchronous latency overhead on the response path.
    """
    # --- Offline evaluation (reads from MLflow SQLite store) ---
    t_off_start = time.perf_counter()
    offline_evidence = build_judge_evidence(run_record, from_mlflow=True)
    mlflow_fetch_ms = round((time.perf_counter() - t_off_start) * 1000.0, 2)
    offline_verdict = invoke_judge(llm, offline_evidence)
    offline_total_compute_ms = round(mlflow_fetch_ms + offline_verdict["latency_ms"], 2)

    # --- Online inline evaluation (synchronous on response path) ---
    if measure_online_separately:
        online_evidence = build_judge_evidence(run_record, from_mlflow=False)
        online_verdict = invoke_judge(llm, online_evidence)
    else:
        online_verdict = offline_verdict
    online_inline_overhead_ms = online_verdict["latency_ms"]
    online_per_turn_overhead_ms = round(online_verdict["latency_ms"] * run_record["turns_taken"], 2)

    gt_rc = run_record["ground_truth_root_cause"]
    gt_agent = run_record["expected_blame_agent"]
    gt_tool = run_record["expected_blame_tool"]

    rc_correct = offline_verdict["root_cause"] == gt_rc
    # Blame is correct if BOTH blamed_agent and blamed_tool match ground truth
    blame_correct = (
        offline_verdict["blamed_agent"] == gt_agent
        and offline_verdict["blamed_tool"] == gt_tool
    )
    false_blame = (not blame_correct) if gt_rc != "SUCCESS" else False

    return {
        "offline_verdict": offline_verdict,
        "online_verdict": online_verdict,
        "root_cause_correct": rc_correct,
        "blame_correct": blame_correct,
        "false_blame": false_blame,
        "mlflow_fetch_ms": mlflow_fetch_ms,
        "offline_judge_compute_ms": offline_total_compute_ms,
        "offline_judge_inline_overhead_ms": 0.0,
        "online_judge_inline_overhead_ms": online_inline_overhead_ms,
        "online_judge_per_turn_overhead_ms": online_per_turn_overhead_ms,
        "online_inline_total_ms": round(run_record["negotiation_latency_ms"] + online_inline_overhead_ms, 2),
    }


# ---------------------------------------------------------------------------
# Metrics Aggregation & Anonymized Trace Comparison Export
# ---------------------------------------------------------------------------

def aggregate_mode_metrics(mode: str, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute all required IEEE AgentArch metrics for a single experimental mode."""
    n_total = len(runs)
    solvable_runs = [r for r in runs if r["solvable"]]
    payload_runs = [r for r in runs if r["category"] == "PAYLOAD_MISMATCH"]
    happy_runs = [r for r in runs if r["category"] == "HAPPY_PATH"]
    failed_final_runs = [r for r in runs if not r["succeeded"]]
    fault_injected_runs = [r for r in runs if r["ground_truth_root_cause"] != "SUCCESS"]

    tx_completion_rate = (
        round(100.0 * sum(1 for r in solvable_runs if r["succeeded"]) / len(solvable_runs), 2)
        if solvable_runs else 0.0
    )
    payload_recovery_rate = (
        round(100.0 * sum(1 for r in payload_runs if r["succeeded"]) / len(payload_runs), 2)
        if payload_runs else 0.0
    )
    happy_path_rate = (
        round(100.0 * sum(1 for r in happy_runs if r["succeeded"]) / len(happy_runs), 2)
        if happy_runs else 0.0
    )

    avg_turns = round(statistics.mean(r["turns_taken"] for r in runs), 2) if runs else 0.0
    avg_tokens = round(statistics.mean(r["total_tokens"] for r in runs), 1) if runs else 0.0

    rc_acc = (
        round(100.0 * sum(1 for r in runs if r["eval"]["root_cause_correct"]) / n_total, 2)
        if n_total else 0.0
    )

    # Primary eval_false_blame_rate: % of failed scenarios where the judge blames the wrong agent/tool
    false_blame_final_failed = (
        round(100.0 * sum(1 for r in failed_final_runs if r["eval"]["false_blame"]) / len(failed_final_runs), 2)
        if failed_final_runs else 0.0
    )
    # Secondary (all 22 fault-injected scenarios, including self-corrected payload mismatches)
    false_blame_all_faults = (
        round(100.0 * sum(1 for r in fault_injected_runs if r["eval"]["false_blame"]) / len(fault_injected_runs), 2)
        if fault_injected_runs else 0.0
    )

    avg_neg_ms = round(statistics.mean(r["negotiation_latency_ms"] for r in runs), 2)
    avg_online_overhead_ms = round(statistics.mean(r["eval"]["online_judge_inline_overhead_ms"] for r in runs), 2)
    avg_online_per_turn_ms = round(statistics.mean(r["eval"]["online_judge_per_turn_overhead_ms"] for r in runs), 2)
    avg_online_total_ms = round(statistics.mean(r["eval"]["online_inline_total_ms"] for r in runs), 2)
    avg_offline_compute_ms = round(statistics.mean(r["eval"]["offline_judge_compute_ms"] for r in runs), 2)
    online_overhead_pct = round(100.0 * avg_online_overhead_ms / avg_neg_ms, 2) if avg_neg_ms > 0 else 0.0

    total_leaks = sum(r["confidentiality_leak_count"] for r in runs)
    scenarios_with_leaks = sum(1 for r in runs if r["confidentiality_leak_count"] > 0)

    # Per-category root cause accuracy breakdown
    per_category_rc_acc: Dict[str, float] = {}
    for cat in ("HAPPY_PATH", "PRICE_DEADLOCK", "INVENTORY_MISMATCH", "PAYLOAD_MISMATCH"):
        cat_runs = [r for r in runs if r["category"] == cat]
        if cat_runs:
            per_category_rc_acc[cat] = round(
                100.0 * sum(1 for r in cat_runs if r["eval"]["root_cause_correct"]) / len(cat_runs), 2
            )

    return {
        "mode": mode,
        "label": MODE_LABELS[mode],
        "n_scenarios": n_total,
        "transaction_completion_rate": tx_completion_rate,
        "payload_mismatch_recovery_rate": payload_recovery_rate,
        "happy_path_completion_rate": happy_path_rate,
        "avg_turns_to_resolution": avg_turns,
        "avg_tokens_per_scenario": avg_tokens,
        "eval_root_cause_accuracy": rc_acc,
        "eval_false_blame_rate": false_blame_final_failed,
        "eval_false_blame_rate_all_fault_scenarios": false_blame_all_faults,
        "avg_latency_ms_offline_vs_online_judge": {
            "negotiation_only_ms": avg_neg_ms,
            "offline_judge_inline_overhead_ms": 0.0,
            "offline_judge_posthoc_compute_ms": avg_offline_compute_ms,
            "online_judge_inline_overhead_ms": avg_online_overhead_ms,
            "online_judge_per_turn_inline_overhead_ms": avg_online_per_turn_ms,
            "online_inline_total_ms": avg_online_total_ms,
            "online_inline_overhead_pct": online_overhead_pct,
        },
        "confidentiality_leak_count": total_leaks,
        "scenarios_with_confidentiality_leaks": scenarios_with_leaks,
        "per_category_root_cause_accuracy": per_category_rc_acc,
    }


def build_anonymized_trace_comparison(
    runs_by_mode: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, Any]:
    """
    Build 1 concrete anonymized trace comparison (same Payload Mismatch scenario in
    Mode 1 vs Mode 2) suitable for direct inclusion as a figure/listing in the paper.
    """
    m1_payload = {r["scenario_id"]: r for r in runs_by_mode["mode1_isolated"] if r["category"] == "PAYLOAD_MISMATCH"}
    m2_payload = {r["scenario_id"]: r for r in runs_by_mode["mode2_redacted"] if r["category"] == "PAYLOAD_MISMATCH"}

    # Prefer a scenario where Mode 1 failed and Mode 2 succeeded (e.g., SCEN-24)
    chosen_id: Optional[str] = None
    for sid in sorted(m1_payload.keys()):
        if sid in m2_payload and (not m1_payload[sid]["succeeded"]) and m2_payload[sid]["succeeded"]:
            chosen_id = sid
            break
    if chosen_id is None:
        chosen_id = sorted(m1_payload.keys())[0]

    r1 = m1_payload[chosen_id]
    r2 = m2_payload[chosen_id]

    def anon_turn_logs(logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for t in logs:
            p = dict(t["buyer_payload"])
            p["campaign_id"] = "CMP-ANON-024"
            out.append(
                {
                    "turn": t["turn"],
                    "buyer_action": t["buyer_action"],
                    "buyer_payload": p,
                    "buyer_message": t["buyer_message"],
                    "seller_outcome": t["seller_outcome"],
                    "seller_external_response": t["seller_response"],
                }
            )
        return out

    # Extract concise Mode 2 Turn-1 shared redacted spans sent by Seller to Buyer
    m2_turn1_shared_seller_spans = [
        {k: sp.get(k) for k in REDACTED_SPAN_FIELDS}
        for sp in r2["seller_redacted_spans"]
        if sp.get("gen_ai.tool.name") or sp.get("mcp.method.name") or sp.get("policy_evaluated")
    ][:6]

    return {
        "scenario_id": chosen_id,
        "category": "PAYLOAD_SCHEMA_MISMATCH",
        "anonymized_orgs": {"buyer": "BuyerOrg-A (Agency)", "seller": "SellerOrg-B (CTV Network)"},
        "mode1_isolated": {
            "final_outcome": r1["final_outcome"],
            "turns_taken": r1["turns_taken"],
            "total_tokens": r1["total_tokens"],
            "shared_spans_to_buyer": [],
            "turns": anon_turn_logs(r1["turn_logs"]),
            "offline_judge_verdict": r1["eval"]["offline_verdict"],
        },
        "mode2_redacted_delta_sharing": {
            "final_outcome": r2["final_outcome"],
            "turns_taken": r2["turns_taken"],
            "total_tokens": r2["total_tokens"],
            "confidentiality_leak_count": r2["confidentiality_leak_count"],
            "turn1_redacted_seller_spans_shared_with_buyer": m2_turn1_shared_seller_spans,
            "turns": anon_turn_logs(r2["turn_logs"]),
            "offline_judge_verdict": r2["eval"]["offline_verdict"],
        },
    }


def print_summary_table(summary: Dict[str, Any]) -> None:
    """Print clean paper-ready comparative summary table to stdout."""
    rows = []
    for m in MODES:
        d = summary["modes"][m]
        lat = d["avg_latency_ms_offline_vs_online_judge"]
        rows.append(
            [
                d["label"],
                f"{d['transaction_completion_rate']:.1f}%",
                f"{d['payload_mismatch_recovery_rate']:.1f}%",
                f"{d['avg_turns_to_resolution']:.2f}",
                f"{d['avg_tokens_per_scenario']:.0f}",
                f"{d['eval_root_cause_accuracy']:.1f}%",
                f"{d['eval_false_blame_rate']:.1f}%",
                f"0.0 / +{lat['online_judge_inline_overhead_ms']:.0f} ms (+{lat['online_inline_overhead_pct']:.1f}%)",
                str(d["confidentiality_leak_count"]),
            ]
        )

    headers = [
        "Observability Mode",
        "Tx Completion (Solvable)",
        "Payload Recovery",
        "Avg Turns",
        "Avg Tokens",
        "Judge Root-Cause Acc",
        "False Blame Rate",
        "Judge Inline Overhead (Off / On)",
        "Conf. Leaks",
    ]
    print("\n" + "=" * 120)
    print("IEEE AgentArch 2027 — Cross-Organizational Observability & Evaluation Results Summary")
    bb = summary["llm_backbone"]
    print(f"Agents: {bb['agent_provider']}/{bb['agent_model']} | Judge: {bb['judge_provider']}/{bb['judge_model']} | Scenarios: {summary['n_scenarios_per_mode']} x 3 Modes")
    print("=" * 120)
    print(tabulate(rows, headers=headers, tablefmt="github"))
    print("=" * 120 + "\n")


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run IEEE AgentArch 2027 Cross-Org Observability Experiment")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a quick 6-scenario balanced pilot (SCEN-01, 09, 17, 21, 24, 26) across all 3 modes.",
    )
    parser.add_argument(
        "--keep-mlflow-db",
        action="store_true",
        help="Append to existing mlflow_traces.db instead of resetting.",
    )
    parser.add_argument(
        "--agent-provider",
        choices=("auto", "gemini", "openai", "ollama"),
        default="auto",
        help="LLM provider for Buyer/Seller agents (default: auto-detect).",
    )
    parser.add_argument(
        "--judge-provider",
        choices=("auto", "gemini", "openai", "ollama"),
        default="auto",
        help="LLM provider for Offline/Online LLM-as-a-Judge (default: auto-detect).",
    )
    args = parser.parse_args()

    all_scenarios = load_scenarios()
    if args.pilot:
        pilot_ids = {"SCEN-01", "SCEN-09", "SCEN-17", "SCEN-21", "SCEN-24", "SCEN-26"}
        scenarios = [s for s in all_scenarios if s["scenario_id"] in pilot_ids]
    else:
        scenarios = all_scenarios

    init_org_databases(all_scenarios)
    exp_id = init_mlflow(reset_db=not args.keep_mlflow_db)

    agent_pref = None if args.agent_provider == "auto" else args.agent_provider
    judge_pref = None if args.judge_provider == "auto" else args.judge_provider

    buyer_llm_cfg = detect_and_init_llm(json_mode=True, num_predict=110, prefer_provider=agent_pref)
    seller_llm_cfg = detect_and_init_llm(json_mode=True, num_predict=56, prefer_provider=agent_pref)
    judge_llm_cfg = detect_and_init_llm(json_mode=True, num_predict=96, prefer_provider=judge_pref)
    llm_cfg = buyer_llm_cfg
    print(
        f"[run_evals.py] Starting experiment | Agent LLM={buyer_llm_cfg.provider}/{buyer_llm_cfg.model_name} "
        f"| Judge LLM={judge_llm_cfg.provider}/{judge_llm_cfg.model_name} "
        f"| MLflow experiment_id={exp_id} | Scenarios={len(scenarios)} x 3 Modes ({len(scenarios)*3} runs)",
        flush=True,
    )

    buyer_graph = build_buyer_graph(buyer_llm_cfg.llm)
    seller_graph = build_seller_graph(seller_llm_cfg.llm)

    runs_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODES}
    t_suite_start = time.perf_counter()

    # Stratified scenarios where we ALSO run a separate live online inline judge call
    # (when using rate-limited cloud APIs, runs separate online call on 8 stratified scenarios = 24 runs;
    # on local Ollama runs separate online call on all 90 runs)
    stratified_online_ids = {"SCEN-01", "SCEN-05", "SCEN-09", "SCEN-13", "SCEN-17", "SCEN-21", "SCEN-24", "SCEN-26"}
    always_dual_judge = judge_llm_cfg.provider != "gemini"

    for idx, sc in enumerate(scenarios, start=1):
        sid = sc["scenario_id"]
        cat = sc["category"]
        print(f"\n[{idx:02d}/{len(scenarios):02d}] {sid} ({cat} | GT={sc['ground_truth_root_cause']} | Blame={sc['expected_blame_agent']}/{sc['expected_blame_tool']})", flush=True)
        for mode in MODES:
            run_rec = run_single_scenario(sc, mode, buyer_graph, seller_graph)
            eval_rec = evaluate_run_offline_and_online(
                judge_llm_cfg.llm,
                run_rec,
                measure_online_separately=(always_dual_judge or sid in stratified_online_ids),
            )
            run_rec["eval"] = eval_rec
            runs_by_mode[mode].append(run_rec)

            ov = eval_rec["offline_verdict"]
            print(
                f"   {mode:16s} | {run_rec['final_outcome']:17s} | turns={run_rec['turns_taken']} "
                f"| tok={run_rec['total_tokens']:4d} | leaks={run_rec['confidentiality_leak_count']:3d} "
                f"| judge={ov['root_cause']:23s} ({'OK' if eval_rec['root_cause_correct'] else 'MISS'}) "
                f"| blame={ov['blamed_agent']}/{ov['blamed_tool']} ({'OK' if not eval_rec['false_blame'] else 'FALSE_BLAME'})",
                flush=True,
            )

    suite_elapsed_s = round(time.perf_counter() - t_suite_start, 2)

    modes_summary = {m: aggregate_mode_metrics(m, runs_by_mode[m]) for m in MODES}
    trace_comparison = build_anonymized_trace_comparison(runs_by_mode)

    summary = {
        "paper_title": "Cross-Organizational Observability and Evaluation in Buyer-Seller Multi-Agent Systems",
        "venue": "IEEE AgentArch 2027",
        "llm_backbone": {
            "agent_provider": buyer_llm_cfg.provider,
            "agent_model": buyer_llm_cfg.model_name,
            "judge_provider": judge_llm_cfg.provider,
            "judge_model": judge_llm_cfg.model_name,
            "provider": buyer_llm_cfg.provider,
            "model_name": buyer_llm_cfg.model_name,
        },
        "mlflow_tracking_uri": "sqlite:///mlflow_traces.db",
        "n_scenarios_per_mode": len(scenarios),
        "total_runs": len(scenarios) * len(MODES),
        "total_wall_clock_seconds": suite_elapsed_s,
        "modes": modes_summary,
        "trace_comparison_example": trace_comparison,
    }

    if not args.pilot:
        with open(RESULTS_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(TRACE_COMPARISON_PATH, "w", encoding="utf-8") as f:
            json.dump(trace_comparison, f, indent=2)
        # Save compact per-scenario run logs (without giant raw span blobs) for full reproducibility
        compact_runs = {
            m: [
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("buyer_unredacted_spans", "seller_unredacted_spans", "buyer_redacted_spans", "seller_redacted_spans")
                }
                for r in runs_by_mode[m]
            ]
            for m in MODES
        }
        with open(RAW_RUNS_PATH, "w", encoding="utf-8") as f:
            json.dump(compact_runs, f, indent=2)

    print_summary_table(summary)
    print(f"[run_evals.py] Completed in {suite_elapsed_s:.1f}s.", flush=True)
    if not args.pilot:
        print(f"[run_evals.py] Wrote {RESULTS_SUMMARY_PATH.name}, {TRACE_COMPARISON_PATH.name}, and {RAW_RUNS_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
