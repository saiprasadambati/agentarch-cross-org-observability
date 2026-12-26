# Cross-Organizational Observability and Evaluation in Buyer-Seller Multi-Agent Systems

Reproducible Python experiment for the IEEE AgentArch 2027 short paper:
**"Cross-Organizational Observability and Evaluation in Buyer-Seller Multi-Agent Systems"**.

## Overview

This repository simulates a B2B connected-TV (CTV) media-buying interaction between two independent **LangGraph** multi-agent systems instrumented with **MLflow Tracing** (OpenTelemetry span model persisted to a local SQLite store):

- **Buyer Agent (`buyer_org`):** Supervisor LLM + local Budget SQL tool + Campaign Brief RAG tool.
- **Seller Agent (`seller_org`):** Supervisor Gateway + local Inventory SQL tool + Pricing/Policy RAG tool + Mock MCP Booking tool (`mcp.method.name = "tools/call"`).

All **30 deterministic synthetic scenarios** (`scenarios.json`)—8 Happy-Path, 8 Price/Threshold Deadlocks, 7 Inventory/Allowlist Mismatches, and 7 Payload/Schema Mismatches—are evaluated across **3 observability modes** (90 runs total):

1. **Mode 1 — Isolated Traces (Baseline):** Buyer and Seller exchange only external API/natural-language responses; Seller's offline LLM-as-a-Judge inspects only Seller-side spans.
2. **Mode 2 — Redacted Trace Sharing (Delta Sharing Pattern):** After each turn, counterparties share a strict 12-field OpenTelemetry span projection (`trace_id`, `span_id`, `parent_span_id`, `name`, `kind`, `status`, `databricks.outcome`, `databricks.latency_ms`, `error.type`, `mcp.method.name`, `gen_ai.tool.name`, and allowlisted `policy_evaluated` codes), while strictly redacting raw messages, `mlflow.spanInputs`/`mlflow.spanOutputs`, internal floor prices, proprietary codes, and PII.
3. **Mode 3 — Full Unredacted Trace Sharing (Upper Bound):** Both agents and the evaluator inspect full unredacted spans from both organizations (theoretical ceiling; violates enterprise confidentiality).

## Key Results (`results_summary.json`)

Agents: `ollama/qwen2.5:7b` | Offline & Online Judge: `gemini/gemini-3.5-flash-lite` | 30 scenarios × 3 modes (90 runs)

| Observability Mode | Tx Completion (Solvable) | Payload Recovery | Avg Turns | Avg Tokens | Judge Root-Cause Acc | False Blame Rate | Judge Inline Overhead (Off / On) | Conf. Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mode 1: Isolated (Baseline)** | 66.7% | 28.6% | 3.07 | 1,548 | 96.7% | 90.0% | 0.0 / +1,716 ms (+34.7%) | 0 |
| **Mode 2: Redacted Sharing (Delta)** | **100.0%** | **100.0%** | **2.30** | **1,233** | 93.3% | **13.3%** | **0.0 / +1,490 ms (+43.6%)** | **0** |
| **Mode 3: Full Unredacted (Upper Bound)** | 100.0% | 100.0% | 2.13 | 1,401 | 100.0% | 0.0% | 0.0 / +3,121 ms (+8.2%) | 9,478 |

## Repository Structure

- `experiment.py` — LangGraph Buyer/Seller multi-agent systems, SQLite/RAG/Mock MCP tools, MLflow OTel tracing, Mode 2 allowlist projection, and automated regex/literal confidentiality leak scanner.
- `scenarios.json` — 30 deterministic synthetic media-buying scenarios with ground-truth root-cause and blame labels (all brand names, emails, TINs, and margin codes are 100% synthetic test fixtures).
- `run_evals.py` — Full 3-mode evaluation runner with offline (MLflow SQLite readback) and online inline LLM-as-a-Judge latency overhead measurement.
- `results_summary.json` — Exported aggregate metrics and anonymized `SCEN-24` trace comparison.
- `trace_comparison_mode1_vs_mode2.json` — Standalone anonymized Mode 1 vs. Mode 2 comparison for `SCEN-24` (`ERR_PAYLOAD_FIELD_MISSING: campaign_tier`).
- `raw_experiment_runs.json` — Compact per-scenario run logs and judge verdicts for reproducibility.
- `pyproject.toml` — Python 3.11+ project dependencies.

## Quickstart & Reproduction

```bash
# 1. Create virtual environment & install dependencies
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .

# 2. Configure an LLM backend (auto-detected in priority order):
#    GEMINI_API_KEY, OPENAI_API_KEY, or a local Ollama server (http://localhost:11434)
export GEMINI_API_KEY="your-api-key-here"   # or OPENAI_API_KEY, or run local ollama

# 3. Run a 6-scenario quick pilot
.venv/bin/python run_evals.py --pilot

# 4. Run the full 30-scenario x 3-mode (90-run) benchmark
.venv/bin/python run_evals.py
# Or specify independent agent & judge providers (e.g., local Ollama agents + Gemini judge):
.venv/bin/python run_evals.py --agent-provider ollama --judge-provider gemini
```

## Note on Synthetic Data

All company names, campaign briefs, internal `.internal` email addresses, tax IDs (`TIN-XX-XXXXXX`), floor prices, and margin codes in `scenarios.json` are **100% synthetic fixtures** created solely to test automated confidentiality leak detection. No real credentials, API keys, or organizational data are stored in this repository.
