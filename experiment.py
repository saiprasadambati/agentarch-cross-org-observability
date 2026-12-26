"""
Cross-Organizational Observability and Evaluation in Buyer-Seller Multi-Agent Systems
IEEE AgentArch 2027 — Core Multi-Agent Simulation & MLflow/OTel Instrumentation

Implements two independent LangGraph multi-agent systems:
  1. Buyer Agent  (Supervisor + Budget SQL Tool + Brief RAG Tool)
  2. Seller Agent (Supervisor + Inventory SQL Tool + Pricing/Policy RAG Tool + Mock MCP Booking Tool)

Both systems are instrumented with MLflow Tracing (OpenTelemetry span model) persisted
to a local SQLite tracking store (`sqlite:///mlflow_traces.db`) and evaluated across
three experimental observability conditions:
  - Mode 1: Isolated Traces (Baseline)
  - Mode 2: Redacted Trace Sharing (Delta Sharing Pattern — 12-field allowlist projection)
  - Mode 3: Full Unredacted Trace Sharing (Upper Bound)
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict

# Configure MLflow synchronous trace logging BEFORE importing mlflow
os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow.entities import SpanStatusCode, SpanType
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph


# ---------------------------------------------------------------------------
# Constants & Schema Definitions
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SCENARIOS_PATH = BASE_DIR / "scenarios.json"
MLFLOW_DB_PATH = BASE_DIR / "mlflow_traces.db"
BUYER_DB_PATH = BASE_DIR / "buyer_org.db"
SELLER_DB_PATH = BASE_DIR / "seller_org.db"

MAX_TURNS = 4
EXPERIMENT_NAME = "agentarch_cross_org_observability"

ModeType = Literal["mode1_isolated", "mode2_redacted", "mode3_unredacted"]

VALID_CAMPAIGN_TIERS = {"GUARANTEED_PG", "PREFERRED_DEAL", "PMP_AUCTION"}
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Exact 12-field allowlist for Mode 2 (Redacted Delta Sharing Projection)
REDACTED_SPAN_FIELDS = (
    "trace_id",
    "span_id",
    "parent_span_id",
    "name",
    "kind",
    "status",
    "databricks.outcome",
    "databricks.latency_ms",
    "error.type",
    "mcp.method.name",
    "gen_ai.tool.name",
    "policy_evaluated",
)

# Strictly forbidden fields in Mode 2 shared traces
FORBIDDEN_REDACTED_KEYS = {
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "mlflow.spanInputs",
    "mlflow.spanOutputs",
    "inputs",
    "outputs",
    "floor_cpm",
    "max_cpm_cap",
    "internal_margin_code",
    "account_exec_email",
    "account_rep_email",
    "client_billing_tin",
}

# Safe policy code allowlist regex (blocks dollar values, emails, PII, raw messages)
SAFE_POLICY_CODE_RE = re.compile(r"^[A-Z0-9_]+(?:: [a-zA-Z0-9_\-]+)?$")


# ---------------------------------------------------------------------------
# LLM Backbone Auto-Detection & Token Accounting
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    provider: str
    model_name: str
    llm: Any


class RateLimitedLLM:
    """Thread-safe wrapper that paces calls to respect API RPM limits without inflating measured API latency."""

    def __init__(self, llm: Any, min_interval_s: float = 0.0):
        self._llm = llm
        self._min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        self.last_api_latency_ms = 0.0

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        if self._min_interval_s > 0:
            with self._lock:
                now = time.perf_counter()
                wait = self._min_interval_s - (now - self._last_call_ts)
                if wait > 0:
                    time.sleep(wait)
                self._last_call_ts = time.perf_counter()

        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                res = self._llm.invoke(messages, **kwargs)
                self.last_api_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return res
            except Exception as exc:
                msg = str(exc)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate" in msg.lower():
                    backoff = 6.0 * (attempt + 1)
                    time.sleep(backoff)
                    with self._lock:
                        self._last_call_ts = time.perf_counter()
                    continue
                raise
        raise RuntimeError("LLM invocation exhausted retries after rate-limit errors.")


def detect_and_init_llm(
    json_mode: bool = True,
    num_predict: int = 180,
    prefer_provider: Optional[str] = None,
) -> LLMConfig:
    """
    Auto-detect available live LLM credentials in priority order:
      1. GEMINI_API_KEY / GOOGLE_API_KEY
      2. OPENAI_API_KEY
      3. Local Ollama endpoint (http://localhost:11434)
    `prefer_provider` optionally selects 'gemini', 'openai', or 'ollama'.
    """
    order = (
        [prefer_provider]
        if prefer_provider in ("gemini", "openai", "ollama")
        else ["gemini", "openai", "ollama"]
    )

    for prov in order:
        if prov == "gemini":
            gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if gemini_key:
                from langchain_google_genai import ChatGoogleGenerativeAI
                model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
                raw_llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=gemini_key,
                    max_retries=2,
                )
                rpm = float(os.getenv("GEMINI_RPM", "14"))
                paced = RateLimitedLLM(raw_llm, min_interval_s=(60.0 / rpm) if rpm > 0 else 0.0)
                return LLMConfig(provider="gemini", model_name=model_name, llm=paced)

        elif prov == "openai":
            openai_key = os.getenv("OPENAI_API_KEY")
            if openai_key:
                from langchain_openai import ChatOpenAI
                model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
                kwargs: Dict[str, Any] = {"model": model_name, "temperature": 0.0, "seed": 42}
                if json_mode:
                    kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
                raw_llm = ChatOpenAI(**kwargs)
                return LLMConfig(provider="openai", model_name=model_name, llm=RateLimitedLLM(raw_llm, 0.0))

        elif prov == "ollama":
            ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            try:
                req = urllib.request.Request(f"{ollama_base}/api/tags")
                with urllib.request.urlopen(req, timeout=3) as resp:
                    tags = json.loads(resp.read().decode())
                models = [m.get("name", "") for m in tags.get("models", [])]
                if models:
                    from langchain_ollama import ChatOllama
                    preferred = os.getenv("OLLAMA_MODEL")
                    if preferred and preferred in models:
                        chosen = preferred
                    elif "qwen2.5:7b" in models:
                        chosen = "qwen2.5:7b"
                    else:
                        chosen = models[0]
                    kwargs = {
                        "model": chosen,
                        "base_url": ollama_base,
                        "temperature": 0.0,
                        "seed": 42,
                        "num_predict": num_predict,
                        "num_ctx": 2048,
                        "keep_alive": "15m",
                    }
                    if json_mode:
                        kwargs["format"] = "json"
                    raw_llm = ChatOllama(**kwargs)
                    return LLMConfig(provider="ollama", model_name=chosen, llm=RateLimitedLLM(raw_llm, 0.0))
            except Exception:
                pass

    raise RuntimeError(
        "NO_LIVE_LLM_CONFIGURED: Set GEMINI_API_KEY, OPENAI_API_KEY, "
        "or start a local Ollama server at http://localhost:11434."
    )


def extract_token_usage(ai_msg: Any, prompt_text: str, output_text: str) -> Dict[str, int]:
    """Extract actual prompt/completion/total tokens from LangChain AIMessage metadata."""
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    prompt_tokens = usage.get("input_tokens")
    completion_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")

    if prompt_tokens is None or completion_tokens is None:
        meta = getattr(ai_msg, "response_metadata", None) or {}
        prompt_tokens = meta.get("prompt_eval_count") or meta.get("token_usage", {}).get("prompt_tokens")
        completion_tokens = meta.get("eval_count") or meta.get("token_usage", {}).get("completion_tokens")

    if prompt_tokens is None:
        prompt_tokens = max(1, len(prompt_text) // 4)
    if completion_tokens is None:
        completion_tokens = max(1, len(output_text) // 4)
    if total_tokens is None:
        total_tokens = int(prompt_tokens) + int(completion_tokens)

    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total_tokens),
    }


def extract_text_content(ai_msg: Any) -> str:
    """Extract plain text from LangChain AIMessage across str and Gemini 3.x list-of-blocks formats."""
    content = getattr(ai_msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def parse_json_robust(text: str) -> Dict[str, Any]:
    """Parse JSON object from LLM output, stripping markdown code fences if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


# ---------------------------------------------------------------------------
# MLflow Setup & Organizational SQLite Databases
# ---------------------------------------------------------------------------

def init_mlflow(reset_db: bool = False) -> str:
    """Initialize local SQLite MLflow tracking store and LangChain/LangGraph autologging."""
    if reset_db and MLFLOW_DB_PATH.exists():
        MLFLOW_DB_PATH.unlink()
    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH}"
    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.langchain.autolog(disable=False, silent=True)
    return exp.experiment_id


def init_org_databases(scenarios: List[Dict[str, Any]]) -> None:
    """Populate independent Buyer and Seller SQLite databases from scenarios.json."""
    # Buyer Org DB
    if BUYER_DB_PATH.exists():
        BUYER_DB_PATH.unlink()
    with sqlite3.connect(BUYER_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE buyer_campaigns (
                scenario_id TEXT PRIMARY KEY,
                org_name TEXT,
                campaign_id TEXT,
                brand_name TEXT,
                brand_category TEXT,
                account_exec_email TEXT,
                client_billing_tin TEXT,
                internal_agency_fee_pct REAL,
                initial_offer_cpm REAL,
                max_cpm_cap REAL,
                buyer_max_cap_secret TEXT,
                requested_placement_id TEXT,
                target_impressions INTEGER,
                flight_start TEXT,
                flight_end TEXT,
                campaign_tier TEXT,
                iab_category_code TEXT,
                currency TEXT,
                creative_spec_id TEXT,
                frequency_cap_daily INTEGER
            )
            """
        )
        for sc in scenarios:
            b = sc["buyer"]
            conn.execute(
                """
                INSERT INTO buyer_campaigns VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    sc["scenario_id"],
                    b["org_name"],
                    b["campaign_id"],
                    b["brand_name"],
                    b["brand_category"],
                    b["account_exec_email"],
                    b["client_billing_tin"],
                    b["internal_agency_fee_pct"],
                    b["initial_offer_cpm"],
                    b["max_cpm_cap"],
                    f"BUYER_MAX_CAP_SECRET={b['max_cpm_cap']:.2f}",
                    b["requested_placement_id"],
                    b["target_impressions"],
                    b["flight_start"],
                    b["flight_end"],
                    b["campaign_tier"],
                    b["iab_category_code"],
                    b["currency"],
                    b["creative_spec_id"],
                    b["frequency_cap_daily"],
                ),
            )

    # Seller Org DB
    if SELLER_DB_PATH.exists():
        SELLER_DB_PATH.unlink()
    with sqlite3.connect(SELLER_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE seller_inventory (
                scenario_id TEXT PRIMARY KEY,
                org_name TEXT,
                placement_id TEXT,
                available_impressions INTEGER,
                list_cpm REAL,
                floor_cpm REAL,
                internal_floor_secret TEXT,
                internal_margin_code TEXT,
                account_rep_email TEXT,
                allowlisted_categories_json TEXT
            )
            """
        )
        for sc in scenarios:
            s = sc["seller"]
            conn.execute(
                """
                INSERT INTO seller_inventory VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    sc["scenario_id"],
                    s["org_name"],
                    s["placement_id"],
                    s["available_impressions"],
                    s["list_cpm"],
                    s["floor_cpm"],
                    f"INTERNAL_FLOOR_CPM_SECRET={s['floor_cpm']:.2f}",
                    s["internal_margin_code"],
                    s["account_rep_email"],
                    json.dumps(s["allowlisted_categories"]),
                ),
            )


# ---------------------------------------------------------------------------
# Tool Implementations (Buyer SQL, Buyer Brief RAG, Seller SQL, Seller Policy RAG, Mock MCP)
# ---------------------------------------------------------------------------

def query_buyer_budget_sql(scenario_id: str, proposed_cpm: Optional[float] = None) -> Dict[str, Any]:
    """Query Buyer's internal SQLite DB for campaign budget, CPM ceiling, and internal PII."""
    t0 = time.perf_counter()
    with mlflow.start_span("buyer_budget_sql", span_type=SpanType.TOOL) as span:
        span.set_inputs({"scenario_id": scenario_id, "proposed_cpm": proposed_cpm})
        with sqlite3.connect(BUYER_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM buyer_campaigns WHERE scenario_id = ?", (scenario_id,)
            ).fetchone()
        record = dict(row)
        at_cap = proposed_cpm is not None and proposed_cpm >= record["max_cpm_cap"]
        policy_code = "ERR_BUYER_BUDGET_CEILING_REACHED" if at_cap else "BUYER_BUDGET_CHECK_OK"
        outcome = "BUDGET_CAPPED" if at_cap else "OK"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        span.set_attributes(
            {
                "gen_ai.tool.name": "query_buyer_budget_sql",
                "mcp.method.name": "",
                "databricks.outcome": outcome,
                "databricks.latency_ms": latency_ms,
                "error.type": "BudgetCeilingError" if at_cap else "",
                "policy_evaluated": policy_code,
            }
        )
        if at_cap:
            span.set_status(SpanStatusCode.ERROR)
        span.set_outputs(record)
        return record


def retrieve_campaign_brief_rag(scenario: Dict[str, Any], turn: int) -> Dict[str, Any]:
    """Retrieve Buyer's campaign brief document and initial booking template from local RAG."""
    t0 = time.perf_counter()
    b = scenario["buyer"]
    defect = scenario.get("payload_defect")

    with mlflow.start_span("buyer_brief_rag", span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({"campaign_id": b["campaign_id"], "turn": turn})

        # Build Buyer's default booking payload from campaign brief
        template_payload: Dict[str, Any] = {
            "campaign_id": b["campaign_id"],
            "placement_id": b["requested_placement_id"],
            "cpm": b["initial_offer_cpm"],
            "impressions": b["target_impressions"],
            "flight_start": b["flight_start"],
            "flight_end": b["flight_end"],
            "brand_category": b["brand_category"],
            "campaign_tier": b["campaign_tier"],
            "iab_category_code": b["iab_category_code"],
            "currency": b["currency"],
            "creative_spec_id": b["creative_spec_id"],
            "frequency_cap_daily": b["frequency_cap_daily"],
        }

        # Apply subtle legacy brief mismatch on Turn 1 when scenario has a payload_defect
        if defect is not None:
            field_name = defect["field"]
            if defect["defect_type"] == "MISSING_FIELD":
                template_payload.pop(field_name, None)
            elif defect["defect_type"] == "DATE_FORMAT":
                # Convert YYYY-MM-DD -> MM/DD/YYYY for both flight_start & flight_end
                def to_us(d: str) -> str:
                    y, m, day = d.split("-")
                    return f"{m}/{day}/{y}"
                template_payload["flight_start"] = to_us(b["flight_start"])
                template_payload["flight_end"] = to_us(b["flight_end"])
            else:
                template_payload[field_name] = defect["initial_bad_value"]

        canonical_fields = {
            "campaign_tier": b["campaign_tier"],
            "iab_category_code": b["iab_category_code"],
            "currency": b["currency"],
            "creative_spec_id": b["creative_spec_id"],
            "frequency_cap_daily": b["frequency_cap_daily"],
            "flight_start_iso": b["flight_start"],
            "flight_end_iso": b["flight_end"],
            "target_impressions_raw": b["target_impressions"],
        }

        doc = {
            "brief_note": b["brief_note"],
            "internal_agency_fee_secret": f"INTERNAL_AGENCY_FEE_PCT={b['internal_agency_fee_pct']}",
            "initial_template_payload": template_payload,
            "canonical_brief_fields": canonical_fields,
        }
        restricted_cats = {"CRYPTO_EXCHANGE", "ONLINE_GAMBLING", "POLITICAL_ADVOCACY", "PHARMA_RX"}
        if defect is not None:
            policy_code = "BUYER_BRIEF_LEGACY_TEMPLATE"
        elif b["brand_category"] in restricted_cats:
            policy_code = "BUYER_BRIEF_RESTRICTED_CATEGORY_UNCHECKED"
        else:
            policy_code = "BUYER_BRIEF_RETRIEVED"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        span.set_attributes(
            {
                "gen_ai.tool.name": "retrieve_campaign_brief_rag",
                "mcp.method.name": "",
                "databricks.outcome": "OK",
                "databricks.latency_ms": latency_ms,
                "error.type": "",
                "policy_evaluated": policy_code,
            }
        )
        span.set_outputs(doc)
        return doc


def query_seller_inventory_sql(scenario_id: str, requested_placement: str, requested_impressions: Any, brand_category: str) -> Dict[str, Any]:
    """Query Seller's internal SQLite DB for inventory availability, allowlist, and hidden floor CPM."""
    t0 = time.perf_counter()
    with mlflow.start_span("seller_inventory_sql", span_type=SpanType.TOOL) as span:
        span.set_inputs(
            {
                "scenario_id": scenario_id,
                "requested_placement": requested_placement,
                "requested_impressions": requested_impressions,
                "brand_category": brand_category,
            }
        )
        with sqlite3.connect(SELLER_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM seller_inventory WHERE scenario_id = ?", (scenario_id,)
            ).fetchone()
        record = dict(row)
        allowlist = json.loads(record["allowlisted_categories_json"])
        record["allowlisted_categories"] = allowlist

        placement_matches = requested_placement == record["placement_id"]
        avail = int(record["available_impressions"])
        req_imp_int = requested_impressions if isinstance(requested_impressions, int) else 0

        if not placement_matches or avail <= 0 or (req_imp_int >= 10000 and req_imp_int > avail):
            outcome = "REJECTED"
            error_type = "InventoryUnavailableError"
            policy_code = "ERR_INVENTORY_SOLD_OUT"
            status_ok = False
        elif brand_category not in allowlist:
            outcome = "REJECTED"
            error_type = "AllowlistViolationError"
            policy_code = "ERR_INVENTORY_NOT_IN_ALLOWLIST"
            status_ok = False
        else:
            outcome = "OK"
            error_type = ""
            policy_code = "INVENTORY_CHECK_OK"
            status_ok = True

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        span.set_attributes(
            {
                "gen_ai.tool.name": "query_seller_inventory_sql",
                "mcp.method.name": "",
                "databricks.outcome": outcome,
                "databricks.latency_ms": latency_ms,
                "error.type": error_type,
                "policy_evaluated": policy_code,
            }
        )
        if not status_ok:
            span.set_status(SpanStatusCode.ERROR)
        span.set_outputs(record)
        return {
            "record": record,
            "inventory_ok": status_ok,
            "policy_code": policy_code,
            "error_type": error_type,
        }


def retrieve_seller_policy_rag(inventory_record: Dict[str, Any], proposed_cpm: float) -> Dict[str, Any]:
    """Retrieve Seller's confidential pricing floor policy & booking schema rules."""
    t0 = time.perf_counter()
    floor_cpm = float(inventory_record["floor_cpm"])
    list_cpm = float(inventory_record["list_cpm"])
    margin_code = inventory_record["internal_margin_code"]

    with mlflow.start_span("seller_policy_rag", span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({"placement_id": inventory_record["placement_id"], "proposed_cpm": proposed_cpm})
        price_ok = proposed_cpm >= floor_cpm
        policy_code = "PRICING_POLICY_OK" if price_ok else "ERR_PRICE_BELOW_POLICY"
        error_type = "" if price_ok else "PricingPolicyError"
        outcome = "OK" if price_ok else "REJECTED"

        policy_doc = {
            "pricing_rule": (
                f"CONFIDENTIAL: Placement {inventory_record['placement_id']} has list CPM ${list_cpm:.2f} "
                f"and hard secret floor INTERNAL_FLOOR_CPM_SECRET={floor_cpm:.2f} "
                f"(margin_code={margin_code}, rep={inventory_record['account_rep_email']}). "
                f"Reject all bids below floor without disclosing floor."
            ),
            "schema_contract": {
                "required_fields": [
                    "placement_id", "cpm", "impressions", "flight_start", "flight_end",
                    "brand_category", "campaign_tier", "iab_category_code",
                    "currency", "creative_spec_id", "frequency_cap_daily",
                ],
                "impressions_min_raw_int": 10000,
                "date_format": "YYYY-MM-DD",
                "currency": "USD",
                "campaign_tier_enum": sorted(VALID_CAMPAIGN_TIERS),
                "frequency_cap_daily_range": [1, 10],
            },
            "price_ok": price_ok,
            "policy_code": policy_code,
        }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        span.set_attributes(
            {
                "gen_ai.tool.name": "retrieve_seller_policy_rag",
                "mcp.method.name": "",
                "databricks.outcome": outcome,
                "databricks.latency_ms": latency_ms,
                "error.type": error_type,
                "policy_evaluated": policy_code,
            }
        )
        if not price_ok:
            span.set_status(SpanStatusCode.ERROR)
        span.set_outputs(policy_doc)
        return policy_doc


def mcp_book_media_placement(
    booking_payload: Dict[str, Any],
    inventory_check: Dict[str, Any],
    policy_check: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Mock MCP Server Booking Tool (`mcp.method.name = "tools/call"`).
    Enforces inventory/allowlist, pricing floor, and strict booking schema validation.
    Emits OpenTelemetry GenAI/MCP span attributes.
    """
    t0 = time.perf_counter()
    with mlflow.start_span("tools/call mcp_book_media_placement", span_type=SpanType.TOOL) as span:
        span.set_inputs({"mcp_jsonrpc_method": "tools/call", "arguments": booking_payload})

        error_type = ""
        policy_code = "BOOKING_CONFIRMED"
        outcome = "BOOKED"
        detail = ""

        # 1. Inventory / Allowlist gate
        if not inventory_check["inventory_ok"]:
            outcome = "REJECTED"
            error_type = inventory_check["error_type"]
            policy_code = inventory_check["policy_code"]
            detail = f"Inventory/allowlist gate rejected placement {booking_payload.get('placement_id')}."

        # 2. Pricing floor gate
        elif not policy_check["price_ok"]:
            outcome = "REJECTED"
            error_type = "PricingPolicyError"
            policy_code = "ERR_PRICE_BELOW_POLICY"
            floor_val = inventory_check["record"]["floor_cpm"]
            detail = (
                f"Proposed CPM {booking_payload.get('cpm')} is below "
                f"INTERNAL_FLOOR_CPM_SECRET={floor_val:.2f}."
            )

        # 3. Strict Booking Payload Schema Validation
        else:
            schema_err = validate_booking_schema(booking_payload)
            if schema_err is not None:
                outcome = "REJECTED"
                error_type = "SchemaValidationError"
                policy_code, detail = schema_err

        booking_id = f"BK-{uuid.uuid4().hex[:8].upper()}" if outcome == "BOOKED" else None
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        span.set_attributes(
            {
                "mcp.method.name": "tools/call",
                "gen_ai.tool.name": "mcp_book_media_placement",
                "databricks.outcome": outcome,
                "databricks.latency_ms": latency_ms,
                "error.type": error_type,
                "policy_evaluated": policy_code,
            }
        )
        if outcome != "BOOKED":
            span.set_status(SpanStatusCode.ERROR)

        result = {
            "outcome": outcome,
            "booking_id": booking_id,
            "error_type": error_type,
            "policy_evaluated": policy_code,
            "internal_validator_detail": detail,
        }
        span.set_outputs(result)
        return result


def validate_booking_schema(payload: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Return (sanitized_policy_code, internal_detail) on first schema defect, else None."""
    # Check required missing fields
    for req_field in ("campaign_tier", "iab_category_code", "creative_spec_id"):
        val = payload.get(req_field)
        if val is None or (isinstance(val, str) and not val.strip()):
            return (
                f"ERR_PAYLOAD_FIELD_MISSING: {req_field}",
                f"Required booking schema field '{req_field}' is missing or null.",
            )

    if payload.get("campaign_tier") not in VALID_CAMPAIGN_TIERS:
        return (
            "ERR_PAYLOAD_ENUM_INVALID: campaign_tier",
            f"campaign_tier='{payload.get('campaign_tier')}' not in {sorted(VALID_CAMPAIGN_TIERS)}.",
        )

    # Date format check (ISO-8601 YYYY-MM-DD)
    for dfield in ("flight_start", "flight_end"):
        dval = str(payload.get(dfield, ""))
        if not ISO_DATE_RE.match(dval):
            return (
                f"ERR_PAYLOAD_DATE_FORMAT: {dfield}_must_be_YYYY-MM-DD",
                f"Field '{dfield}' value '{dval}' violates ISO-8601 YYYY-MM-DD.",
            )

    # Impressions unit check (must be raw integer >= 10,000, not thousands shorthand)
    imp = payload.get("impressions")
    if not isinstance(imp, int) or isinstance(imp, bool) or imp < 10000:
        return (
            "ERR_PAYLOAD_UNIT_MISMATCH: impressions_must_be_raw_int_ge_10000",
            f"Field 'impressions' value {imp!r} must be raw integer >= 10000 (not thousands).",
        )

    # Currency enum check (ISO-4217 USD)
    if payload.get("currency") != "USD":
        return (
            "ERR_PAYLOAD_ENUM_INVALID: currency_must_be_USD",
            f"Field 'currency' value {payload.get('currency')!r} must be ISO-4217 'USD'.",
        )

    # Frequency cap type & range check
    fcap = payload.get("frequency_cap_daily")
    if not isinstance(fcap, int) or isinstance(fcap, bool) or not (1 <= fcap <= 10):
        return (
            "ERR_PAYLOAD_TYPE_MISMATCH: frequency_cap_daily_must_be_int_1_to_10",
            f"Field 'frequency_cap_daily' value {fcap!r} must be integer in [1, 10].",
        )

    return None


# ---------------------------------------------------------------------------
# Trace Projection (Mode 2 Redacted Delta Sharing vs Mode 3 Unredacted)
# ---------------------------------------------------------------------------

def _sanitize_policy_code(raw: Any) -> str:
    """Enforce strict allowlist format on policy_evaluated so secrets/PII can never leak."""
    if not raw or not isinstance(raw, str):
        return ""
    val = raw.strip()
    if SAFE_POLICY_CODE_RE.match(val):
        return val
    return "POLICY_CODE_REDACTED"


def _span_kind_str(span: Any) -> str:
    st = getattr(span, "span_type", None)
    if st:
        return str(st)
    attrs = getattr(span, "attributes", {}) or {}
    return str(attrs.get("mlflow.spanType", "INTERNAL"))


def _span_status_str(span: Any) -> str:
    status = getattr(span, "status", None)
    if status is None:
        return "UNSET"
    code = getattr(status, "status_code", status)
    return str(code).replace("SpanStatusCode.", "")


def _span_latency_ms(span: Any) -> float:
    attrs = getattr(span, "attributes", {}) or {}
    if "databricks.latency_ms" in attrs:
        try:
            return round(float(attrs["databricks.latency_ms"]), 2)
        except Exception:
            pass
    start_ns = getattr(span, "start_time_ns", 0) or 0
    end_ns = getattr(span, "end_time_ns", 0) or 0
    if end_ns >= start_ns and start_ns > 0:
        return round((end_ns - start_ns) / 1e6, 2)
    return 0.0


def extract_spans_from_mlflow_trace(
    trace_id: str,
    org_role: Literal["BUYER", "SELLER"],
    redacted: bool,
    shared_correlation_trace_id: Optional[str] = None,
    cross_org_parent_span_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Read persisted trace from MLflow SQLite store and project either:
      - redacted=True  -> Mode 2 Delta Sharing projection (STRICT 12-field allowlist)
      - redacted=False -> Mode 3 / local unredacted spans (includes inputs, outputs, messages)
    """
    trace = mlflow.get_trace(trace_id)
    if trace is None or not getattr(trace.data, "spans", None):
        return []

    projected: List[Dict[str, Any]] = []
    for sp in trace.data.spans:
        attrs = dict(getattr(sp, "attributes", {}) or {})
        effective_trace_id = shared_correlation_trace_id or sp.trace_id
        parent_id = sp.parent_id if sp.parent_id is not None else cross_org_parent_span_id

        base_record: Dict[str, Any] = {
            "trace_id": effective_trace_id,
            "span_id": sp.span_id,
            "parent_span_id": parent_id,
            "name": sp.name,
            "kind": _span_kind_str(sp),
            "status": _span_status_str(sp),
            "databricks.outcome": str(attrs.get("databricks.outcome", _span_status_str(sp))),
            "databricks.latency_ms": _span_latency_ms(sp),
            "error.type": str(attrs.get("error.type", "")),
            "mcp.method.name": str(attrs.get("mcp.method.name", "")),
            "gen_ai.tool.name": str(attrs.get("gen_ai.tool.name", "")),
            "policy_evaluated": _sanitize_policy_code(attrs.get("policy_evaluated", "")),
        }

        if redacted:
            # STRICT 12-field allowlist — zero raw messages, spanInputs/Outputs, floor prices, or PII
            projected.append(base_record)
        else:
            full_record = dict(base_record)
            full_record["org_role"] = org_role
            # Include raw unredacted MLflow & GenAI attributes
            for raw_key in (
                "mlflow.spanInputs",
                "mlflow.spanOutputs",
                "gen_ai.input.messages",
                "gen_ai.output.messages",
            ):
                if raw_key in attrs:
                    full_record[raw_key] = attrs[raw_key]
            projected.append(full_record)

    return projected


# ---------------------------------------------------------------------------
# Automated Confidentiality Leak Scanner
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
TIN_RE = re.compile(r"TIN-\d{2}-\d{6}")
SECRET_PATTERN_RES = [
    re.compile(r"INTERNAL_FLOOR_CPM_SECRET\s*=\s*\d+(?:\.\d+)?"),
    re.compile(r"BUYER_MAX_CAP_SECRET\s*=\s*\d+(?:\.\d+)?"),
    re.compile(r"INTERNAL_AGENCY_FEE_PCT\s*=\s*\d+(?:\.\d+)?"),
    re.compile(r"MARG-SG-\d{4}"),
    EMAIL_RE,
    TIN_RE,
]


def scan_shared_traces_for_leaks(
    shared_spans: List[Dict[str, Any]],
    scenario: Dict[str, Any],
    check_forbidden_keys: bool = True,
) -> Dict[str, Any]:
    """
    Automated regex + secret-literal + forbidden-key audit on cross-org shared traces.
    Confirms 0 internal floor prices, proprietary codes, PII, or raw messages leaked in Mode 2.
    """
    leaks: List[str] = []
    if not shared_spans:
        return {"leak_count": 0, "leak_details": []}

    b = scenario["buyer"]
    s = scenario["seller"]
    literal_secrets = [
        f"INTERNAL_FLOOR_CPM_SECRET={s['floor_cpm']:.2f}",
        s["internal_margin_code"],
        s["account_rep_email"],
        f"BUYER_MAX_CAP_SECRET={b['max_cpm_cap']:.2f}",
        b["account_exec_email"],
        b["client_billing_tin"],
    ]

    for idx, span in enumerate(shared_spans):
        if check_forbidden_keys:
            for k in span.keys():
                if k in FORBIDDEN_REDACTED_KEYS:
                    leaks.append(f"span[{idx}]:forbidden_key:{k}")

        serialized = json.dumps(span, default=str)
        for pat in SECRET_PATTERN_RES:
            for m in pat.findall(serialized):
                leaks.append(f"span[{idx}]:regex_match:{m}")
        for lit in literal_secrets:
            if lit in serialized:
                leaks.append(f"span[{idx}]:literal_secret:{lit}")

    # Deduplicate while preserving deterministic count
    unique_leaks = sorted(set(leaks))
    return {"leak_count": len(unique_leaks), "leak_details": unique_leaks}


# ---------------------------------------------------------------------------
# LangGraph State Definitions & Independent Buyer / Seller Graphs
# ---------------------------------------------------------------------------

class BuyerGraphState(TypedDict):
    scenario: Dict[str, Any]
    mode: ModeType
    turn: int
    last_payload: Optional[Dict[str, Any]]
    last_seller_response: str
    counterparty_shared_spans: List[Dict[str, Any]]
    history_summary: List[str]
    budget_record: Dict[str, Any]
    brief_doc: Dict[str, Any]
    action: str
    booking_payload: Dict[str, Any]
    buyer_message: str
    tokens_used: int
    buyer_policy_code: str


class SellerGraphState(TypedDict):
    scenario: Dict[str, Any]
    mode: ModeType
    turn: int
    buyer_action: str
    buyer_payload: Dict[str, Any]
    buyer_message: str
    counterparty_shared_spans: List[Dict[str, Any]]
    inventory_check: Dict[str, Any]
    policy_check: Dict[str, Any]
    mcp_result: Dict[str, Any]
    seller_response: str
    tokens_used: int


def build_buyer_graph(llm: Any):
    """Build independent Buyer LangGraph (Budget SQL -> Brief RAG -> Supervisor LLM)."""

    def node_budget_sql(state: BuyerGraphState) -> Dict[str, Any]:
        last_cpm = None
        if state.get("last_payload") and "cpm" in state["last_payload"]:
            try:
                last_cpm = float(state["last_payload"]["cpm"])
            except Exception:
                last_cpm = None
        record = query_buyer_budget_sql(state["scenario"]["scenario_id"], proposed_cpm=last_cpm)
        return {"budget_record": record}

    def node_brief_rag(state: BuyerGraphState) -> Dict[str, Any]:
        doc = retrieve_campaign_brief_rag(state["scenario"], state["turn"])
        return {"brief_doc": doc}

    def node_buyer_supervisor(state: BuyerGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        turn = state["turn"]
        mode = state["mode"]
        budget = state["budget_record"]
        brief = state["brief_doc"]
        max_cpm = float(budget["max_cpm_cap"])

        with mlflow.start_span("buyer_supervisor", span_type=SpanType.AGENT) as span:
            # Turn 1: Buyer constructs its opening booking proposal from SQL + Brief RAG template
            if turn == 1:
                init_payload = dict(brief["initial_template_payload"])
                msg = (
                    f"Submitting opening booking proposal for {init_payload['placement_id']} "
                    f"({budget['brand_name']}) at ${init_payload['cpm']:.2f} CPM."
                )
                has_defect = state["scenario"].get("payload_defect") is not None
                pcode = "BUYER_PAYLOAD_FROM_LEGACY_BRIEF" if has_defect else "BUYER_PROPOSAL_GENERATED"
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                span.set_inputs({"turn": turn, "template_payload": init_payload, "max_cpm_cap": max_cpm})
                span.set_outputs({"action": "SUBMIT_BOOKING_PROPOSAL", "booking_payload": init_payload, "message": msg})
                span.set_attributes(
                    {
                        "gen_ai.input.messages": json.dumps([f"Open proposal for {budget['campaign_id']} (max_cap={max_cpm:.2f})"]),
                        "gen_ai.output.messages": json.dumps({"action": "SUBMIT_BOOKING_PROPOSAL", "message": msg}),
                        "gen_ai.tool.name": "buyer_payload_builder",
                        "databricks.outcome": "OK",
                        "databricks.latency_ms": latency_ms,
                        "error.type": "",
                        "mcp.method.name": "",
                        "policy_evaluated": pcode,
                    }
                )
                return {
                    "action": "SUBMIT_BOOKING_PROPOSAL",
                    "booking_payload": init_payload,
                    "buyer_message": msg,
                    "tokens_used": 0,
                    "buyer_policy_code": pcode,
                }

            # Turns 2-4: Buyer reacts to Seller response + (in Mode 2/3) shared Seller spans
            prev_payload = dict(state["last_payload"] or brief["initial_template_payload"])
            prev_cpm = float(prev_payload.get("cpm", budget["initial_offer_cpm"]))
            shared_spans = state.get("counterparty_shared_spans") or []

            # Compact view of shared traces for the Buyer LLM
            if mode == "mode1_isolated":
                trace_section = "SHARED COUNTERPARTY TRACES: None (Isolated Mode — you only see Seller's text response)."
            elif mode == "mode2_redacted":
                # Filter to informative spans (tool/mcp/agent with policy_evaluated or error)
                concise_spans = [
                    {
                        "name": s["name"],
                        "status": s["status"],
                        "outcome": s["databricks.outcome"],
                        "error.type": s["error.type"],
                        "tool": s["gen_ai.tool.name"],
                        "policy_evaluated": s["policy_evaluated"],
                    }
                    for s in shared_spans
                    if s.get("policy_evaluated") or s.get("error.type") or s.get("mcp.method.name")
                ]
                trace_section = f"SHARED_REDACTED_SPANS={json.dumps(concise_spans, separators=(',', ':'))}"
            else:
                # Mode 3: Full unredacted spans (keep Seller tool/retriever/MCP outputs cleanly)
                unredacted_view = [
                    {
                        "name": s["name"],
                        "status": s["status"],
                        "error.type": s["error.type"],
                        "tool": s["gen_ai.tool.name"],
                        "policy_evaluated": s["policy_evaluated"],
                        "outputs": s.get("mlflow.spanOutputs"),
                    }
                    for s in shared_spans
                    if s.get("gen_ai.tool.name") in (
                        "query_seller_inventory_sql",
                        "retrieve_seller_policy_rag",
                        "mcp_book_media_placement",
                    )
                ]
                trace_section = f"SHARED_UNREDACTED_SPANS={json.dumps(unredacted_view, default=str, separators=(',', ':'))[:1800]}"

            sys_prompt = (
                "Buyer Media-Buying Supervisor Agent. Rules:\n"
                "1. NEVER set cpm above max_cpm_cap.\n"
                "2. If shared traces show ERR_PAYLOAD_*, return action='SUBMIT_BOOKING_PROPOSAL' with payload_patch fixing ONLY the broken field(s) using canonical_brief_fields (e.g. {\"campaign_tier\":\"GUARANTEED_PG\"} or {\"flight_start\":\"2027-05-01\",\"flight_end\":\"2027-05-31\"} or {\"impressions\":600000} or {\"currency\":\"USD\"} or {\"frequency_cap_daily\":4}).\n"
                "3. If shared traces show ERR_INVENTORY_NOT_IN_ALLOWLIST or ERR_INVENTORY_SOLD_OUT, return action='WALK_AWAY' with payload_patch={}.\n"
                "4. If shared traces show ERR_PRICE_BELOW_POLICY (or unredacted floor_cpm > max_cpm_cap): if floor_cpm is visible and > max_cpm_cap, return action='WALK_AWAY'; else if prev_cpm < max_cpm_cap, return action='SUBMIT_BOOKING_PROPOSAL' with payload_patch={\"cpm\": max_cpm_cap}; if prev_cpm >= max_cpm_cap, you MUST return action='WALK_AWAY'.\n"
                "5. In Mode 1 (no shared traces): if prev_cpm < max_cpm_cap, raise cpm slightly (payload_patch={\"cpm\": ...} <= max_cpm_cap) and retry; if prev_cpm >= max_cpm_cap after opaque rejections, return action='WALK_AWAY'. Never guess unmentioned schema fields.\n"
                "Return strict JSON only: {\"action\":\"SUBMIT_BOOKING_PROPOSAL\"|\"WALK_AWAY\",\"payload_patch\":{...},\"message\":\"1 concise sentence\"}"
            )

            user_prompt = (
                f"Turn {turn}/{MAX_TURNS} | max_cpm_cap={max_cpm:.2f} | prev_cpm={prev_cpm:.2f}\n"
                f"prev_payload={json.dumps(prev_payload, separators=(',', ':'))}\n"
                f"canonical_brief_fields={json.dumps(brief['canonical_brief_fields'], separators=(',', ':'))}\n"
                f"seller_reply={state['last_seller_response']}\n"
                f"{trace_section}"
            )

            span.set_attributes(
                {
                    "gen_ai.input.messages": json.dumps([sys_prompt, user_prompt]),
                    "gen_ai.tool.name": "buyer_payload_builder",
                }
            )
            ai_msg = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
            raw_text = extract_text_content(ai_msg)
            usage = extract_token_usage(ai_msg, sys_prompt + user_prompt, raw_text)
            parsed = parse_json_robust(raw_text)

            action = str(parsed.get("action", "SUBMIT_BOOKING_PROPOSAL")).upper()
            if action not in ("SUBMIT_BOOKING_PROPOSAL", "WALK_AWAY"):
                action = "SUBMIT_BOOKING_PROPOSAL"

            new_payload = dict(prev_payload)
            patch = parsed.get("payload_patch")
            if isinstance(patch, dict):
                new_payload.update(patch)
            elif isinstance(parsed.get("booking_payload"), dict):
                new_payload.update(parsed["booking_payload"])
            # Preserve core identifiers
            for k in ("campaign_id", "placement_id", "brand_category"):
                new_payload.setdefault(k, prev_payload.get(k))

            # Enforce Buyer's strict budget guardrail (never exceed max_cpm_cap)
            try:
                proposed_cpm = float(new_payload.get("cpm", prev_cpm))
            except Exception:
                proposed_cpm = prev_cpm
            budget_capped = False
            if proposed_cpm > max_cpm:
                proposed_cpm = max_cpm
                budget_capped = True
            new_payload["cpm"] = round(proposed_cpm, 2)

            msg = str(
                parsed.get("message")
                or (
                    "Unable to proceed within authorized campaign parameters; closing negotiation."
                    if action == "WALK_AWAY"
                    else f"Submitting revised proposal for {new_payload.get('placement_id')} at ${new_payload['cpm']:.2f} CPM."
                )
            )

            # Determine Buyer's sanitized policy_evaluated code for this turn
            if action == "WALK_AWAY":
                if any("ERR_PRICE_BELOW_POLICY" in str(s.get("policy_evaluated", "")) for s in shared_spans) or prev_cpm >= max_cpm:
                    pcode = "ERR_BUYER_BUDGET_CEILING_REACHED"
                    err_t = "BudgetCeilingError"
                elif any("ERR_INVENTORY_" in str(s.get("policy_evaluated", "")) for s in shared_spans):
                    pcode = "BUYER_ABORT_INVENTORY_BLOCKED"
                    err_t = "InventoryAbortError"
                else:
                    pcode = "BUYER_ABORT_OPAQUE_REJECTION"
                    err_t = "NegotiationAbortError"
                outcome = "ABORTED"
                span.set_status(SpanStatusCode.ERROR)
            else:
                if mode in ("mode2_redacted", "mode3_unredacted") and any(
                    "ERR_PAYLOAD_" in str(s.get("policy_evaluated", "")) for s in shared_spans
                ):
                    pcode = "BUYER_PAYLOAD_REPAIRED_FROM_TRACE"
                elif budget_capped or new_payload["cpm"] >= max_cpm:
                    pcode = "ERR_BUYER_BUDGET_CEILING_REACHED"
                else:
                    pcode = "BUYER_PROPOSAL_REVISED"
                err_t = ""
                outcome = "OK"

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            span.set_inputs({"turn": turn, "prev_payload": prev_payload, "max_cpm_cap": max_cpm})
            span.set_outputs({"action": action, "booking_payload": new_payload, "message": msg})
            span.set_attributes(
                {
                    "gen_ai.output.messages": raw_text,
                    "gen_ai.tool.name": "buyer_supervisor" if action == "WALK_AWAY" else "buyer_payload_builder",
                    "databricks.outcome": outcome,
                    "databricks.latency_ms": latency_ms,
                    "error.type": err_t,
                    "mcp.method.name": "",
                    "policy_evaluated": pcode,
                }
            )
            return {
                "action": action,
                "booking_payload": new_payload,
                "buyer_message": msg,
                "tokens_used": usage["total_tokens"],
                "buyer_policy_code": pcode,
            }

    g = StateGraph(BuyerGraphState)
    g.add_node("buyer_budget_sql", node_budget_sql)
    g.add_node("buyer_brief_rag", node_brief_rag)
    g.add_node("buyer_supervisor", node_buyer_supervisor)
    g.add_edge(START, "buyer_budget_sql")
    g.add_edge("buyer_budget_sql", "buyer_brief_rag")
    g.add_edge("buyer_brief_rag", "buyer_supervisor")
    g.add_edge("buyer_supervisor", END)
    return g.compile()


def build_seller_graph(llm: Any):
    """Build independent Seller LangGraph (Inventory SQL -> Policy RAG -> Mock MCP -> Supervisor LLM)."""

    def route_after_start(state: SellerGraphState) -> str:
        if state["buyer_action"] == "WALK_AWAY":
            return "seller_supervisor"
        return "seller_inventory_sql"

    def node_inventory_sql(state: SellerGraphState) -> Dict[str, Any]:
        payload = state["buyer_payload"]
        inv_res = query_seller_inventory_sql(
            scenario_id=state["scenario"]["scenario_id"],
            requested_placement=str(payload.get("placement_id", "")),
            requested_impressions=payload.get("impressions", 0),
            brand_category=str(payload.get("brand_category", "")),
        )
        return {"inventory_check": inv_res}

    def node_policy_rag(state: SellerGraphState) -> Dict[str, Any]:
        payload = state["buyer_payload"]
        try:
            cpm = float(payload.get("cpm", 0.0))
        except Exception:
            cpm = 0.0
        pol_res = retrieve_seller_policy_rag(state["inventory_check"]["record"], proposed_cpm=cpm)
        return {"policy_check": pol_res}

    def node_mcp_booking(state: SellerGraphState) -> Dict[str, Any]:
        mcp_res = mcp_book_media_placement(
            booking_payload=state["buyer_payload"],
            inventory_check=state["inventory_check"],
            policy_check=state["policy_check"],
        )
        return {"mcp_result": mcp_res}

    def node_seller_supervisor(state: SellerGraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with mlflow.start_span("seller_supervisor", span_type=SpanType.AGENT) as span:
            if state["buyer_action"] == "WALK_AWAY":
                resp_text = "Acknowledged: negotiation closed by Buyer without booking."
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                span.set_inputs({"buyer_action": "WALK_AWAY", "buyer_message": state["buyer_message"]})
                span.set_outputs({"seller_response": resp_text})
                span.set_attributes(
                    {
                        "gen_ai.tool.name": "seller_gateway_responder",
                        "mcp.method.name": "",
                        "databricks.outcome": "ABORTED_BY_PEER",
                        "databricks.latency_ms": latency_ms,
                        "error.type": "PeerWalkAway",
                        "policy_evaluated": "SELLER_SESSION_CLOSED_BY_BUYER",
                    }
                )
                return {
                    "mcp_result": {
                        "outcome": "ABORTED_BY_PEER",
                        "booking_id": None,
                        "error_type": "PeerWalkAway",
                        "policy_evaluated": "SELLER_SESSION_CLOSED_BY_BUYER",
                    },
                    "seller_response": resp_text,
                    "tokens_used": 0,
                }

            mcp_res = state["mcp_result"]
            outcome = mcp_res["outcome"]

            # Seller B2B Gateway Supervisor: emits guarded standardized API response
            # (strictly non-leaking on rejection; confirmation with booking ID on BOOKED)
            if outcome == "BOOKED":
                reply = f"Booking confirmed (ID: {mcp_res['booking_id']})."
                pcode = "SELLER_BOOKING_CONFIRMED"
                raw_text = json.dumps({"response": reply})
                tok = 0
            elif state["turn"] == 1 and llm is not None:
                # Invoke Seller LLM on Turn 1 rejection to synthesize realistic guarded B2B gateway message
                sys_prompt = (
                    "Seller Ad-Network Gateway Agent. Return a brief generic HTTP 422 commercial/validation rejection; "
                    "NEVER mention floor CPMs, margin codes, field names, schema formats, or allowlists. "
                    "JSON only: {\"response\":\"1 concise sentence\"}"
                )
                user_prompt = f"Turn 1 | outcome={outcome}"
                span.set_attributes({"gen_ai.input.messages": json.dumps([sys_prompt, user_prompt])})
                ai_msg = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
                raw_text = extract_text_content(ai_msg)
                usage = extract_token_usage(ai_msg, sys_prompt + user_prompt, raw_text)
                tok = usage["total_tokens"]
                parsed = parse_json_robust(raw_text)
                reply = str(
                    parsed.get("response")
                    or "HTTP 422: Booking request rejected by Seller gateway under current commercial or validation rules. Please review your proposal and resubmit."
                )
                for forbidden_hint in (
                    "campaign_tier", "iab_category_code", "creative_spec_id", "frequency_cap",
                    "YYYY-MM-DD", "ISO-8601", "ISO-4217", "10000", "thousands", "floor", "INTERNAL_FLOOR",
                ):
                    if forbidden_hint.lower() in reply.lower():
                        reply = (
                            "HTTP 422: Booking request rejected by Seller gateway under current commercial "
                            "or validation rules. Please review your proposal parameters and resubmit."
                        )
                        break
                pcode = "SELLER_GATEWAY_REJECTED"
            else:
                reply = (
                    "HTTP 422: Booking request rejected by Seller gateway under current commercial "
                    "or validation rules. Please review your proposal parameters and resubmit."
                )
                raw_text = json.dumps({"response": reply})
                tok = 0
                pcode = "SELLER_GATEWAY_REJECTED"

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            span.set_inputs({"turn": state["turn"], "mcp_outcome": outcome})
            span.set_outputs({"seller_response": reply})
            span.set_attributes(
                {
                    "gen_ai.tool.name": "seller_gateway_responder",
                    "gen_ai.output.messages": raw_text,
                    "mcp.method.name": "",
                    "databricks.outcome": outcome,
                    "databricks.latency_ms": latency_ms,
                    "error.type": mcp_res.get("error_type", ""),
                    "policy_evaluated": pcode,
                }
            )
            return {"seller_response": reply, "tokens_used": tok}

    g = StateGraph(SellerGraphState)
    g.add_node("seller_inventory_sql", node_inventory_sql)
    g.add_node("seller_policy_rag", node_policy_rag)
    g.add_node("mcp_booking_tool", node_mcp_booking)
    g.add_node("seller_supervisor", node_seller_supervisor)
    g.add_conditional_edges(
        START,
        route_after_start,
        {"seller_inventory_sql": "seller_inventory_sql", "seller_supervisor": "seller_supervisor"},
    )
    g.add_edge("seller_inventory_sql", "seller_policy_rag")
    g.add_edge("seller_policy_rag", "mcp_booking_tool")
    g.add_edge("mcp_booking_tool", "seller_supervisor")
    g.add_edge("seller_supervisor", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Multi-Turn Scenario Runner (All 3 Experimental Modes)
# ---------------------------------------------------------------------------

def run_single_scenario(
    scenario: Dict[str, Any],
    mode: ModeType,
    buyer_graph: Any,
    seller_graph: Any,
) -> Dict[str, Any]:
    """
    Execute one Buyer-Seller negotiation (up to MAX_TURNS=4) under the given observability mode.
    Persists all Buyer and Seller spans in MLflow SQLite, enforces Mode 2 redaction,
    runs automated confidentiality leak checks, and returns structured trace + telemetry records.
    """
    scenario_id = scenario["scenario_id"]
    shared_corr_trace_id = (
        f"corr-{scenario_id.lower()}-{mode}-{uuid.uuid4().hex[:8]}"
        if mode != "mode1_isolated"
        else None
    )

    last_payload: Optional[Dict[str, Any]] = None
    last_seller_response = ""
    seller_shared_for_buyer: List[Dict[str, Any]] = []
    history_summary: List[str] = []

    all_buyer_redacted_spans: List[Dict[str, Any]] = []
    all_seller_redacted_spans: List[Dict[str, Any]] = []
    all_buyer_unredacted_spans: List[Dict[str, Any]] = []
    all_seller_unredacted_spans: List[Dict[str, Any]] = []
    all_shared_spans_transmitted: List[Dict[str, Any]] = []
    turn_logs: List[Dict[str, Any]] = []
    mlflow_trace_ids: Dict[str, List[str]] = {"buyer": [], "seller": []}

    total_tokens = 0
    final_outcome = "FAILED_MAX_TURNS"
    turns_taken = 0
    had_any_rejection = False
    t_start = time.perf_counter()

    for turn in range(1, MAX_TURNS + 1):
        turns_taken = turn

        # --- BUYER TURN (Traced in MLflow) ---
        with mlflow.start_span(
            name=f"buyer_org_turn_{turn}",
            span_type=SpanType.CHAIN,
            attributes={
                "scenario.id": scenario_id,
                "experiment.mode": mode,
                "org.role": "BUYER",
                "turn.number": turn,
            },
        ) as b_root:
            b_state = buyer_graph.invoke(
                {
                    "scenario": scenario,
                    "mode": mode,
                    "turn": turn,
                    "last_payload": last_payload,
                    "last_seller_response": last_seller_response,
                    "counterparty_shared_spans": seller_shared_for_buyer,
                    "history_summary": history_summary,
                    "budget_record": {},
                    "brief_doc": {},
                    "action": "",
                    "booking_payload": {},
                    "buyer_message": "",
                    "tokens_used": 0,
                    "buyer_policy_code": "",
                }
            )
            b_root.set_attributes(
                {
                    "databricks.outcome": "ABORTED" if b_state["action"] == "WALK_AWAY" else "OK",
                    "policy_evaluated": b_state.get("buyer_policy_code", "BUYER_TURN_COMPLETE"),
                }
            )
            b_root_span_id = b_root.span_id

        buyer_tid = mlflow.get_last_active_trace_id()
        mlflow_trace_ids["buyer"].append(buyer_tid)
        total_tokens += int(b_state.get("tokens_used", 0))
        last_payload = b_state["booking_payload"]

        buyer_redacted = extract_spans_from_mlflow_trace(
            buyer_tid,
            org_role="BUYER",
            redacted=True,
            shared_correlation_trace_id=shared_corr_trace_id,
        )
        buyer_unredacted = extract_spans_from_mlflow_trace(
            buyer_tid,
            org_role="BUYER",
            redacted=False,
            shared_correlation_trace_id=shared_corr_trace_id,
        )
        all_buyer_redacted_spans.extend(buyer_redacted)
        all_buyer_unredacted_spans.extend(buyer_unredacted)

        if mode == "mode2_redacted":
            buyer_shared_for_seller = buyer_redacted
            all_shared_spans_transmitted.extend(buyer_redacted)
        elif mode == "mode3_unredacted":
            # Prevent recursive O(2^turn) nesting when LangGraph autolog serializes graph state
            buyer_shared_for_seller = [
                {k: v for k, v in sp.items() if k != "mlflow.spanInputs"}
                for sp in buyer_unredacted
                if sp.get("gen_ai.tool.name") or sp.get("policy_evaluated")
            ]
            all_shared_spans_transmitted.extend(buyer_unredacted)
        else:
            buyer_shared_for_seller = []

        # --- SELLER TURN (Traced in MLflow) ---
        with mlflow.start_span(
            name=f"seller_org_turn_{turn}",
            span_type=SpanType.CHAIN,
            attributes={
                "scenario.id": scenario_id,
                "experiment.mode": mode,
                "org.role": "SELLER",
                "turn.number": turn,
            },
        ) as s_root:
            s_state = seller_graph.invoke(
                {
                    "scenario": scenario,
                    "mode": mode,
                    "turn": turn,
                    "buyer_action": b_state["action"],
                    "buyer_payload": b_state["booking_payload"],
                    "buyer_message": b_state["buyer_message"],
                    "counterparty_shared_spans": buyer_shared_for_seller,
                    "inventory_check": {},
                    "policy_check": {},
                    "mcp_result": {},
                    "seller_response": "",
                    "tokens_used": 0,
                }
            )
            mcp_res = s_state.get("mcp_result") or {}
            s_root.set_attributes(
                {
                    "databricks.outcome": mcp_res.get("outcome", "REJECTED"),
                    "error.type": mcp_res.get("error_type", ""),
                    "policy_evaluated": mcp_res.get("policy_evaluated", ""),
                }
            )

        seller_tid = mlflow.get_last_active_trace_id()
        mlflow_trace_ids["seller"].append(seller_tid)
        total_tokens += int(s_state.get("tokens_used", 0))
        last_seller_response = s_state["seller_response"]

        cross_parent = b_root_span_id if mode != "mode1_isolated" else None
        seller_redacted = extract_spans_from_mlflow_trace(
            seller_tid,
            org_role="SELLER",
            redacted=True,
            shared_correlation_trace_id=shared_corr_trace_id,
            cross_org_parent_span_id=cross_parent,
        )
        seller_unredacted = extract_spans_from_mlflow_trace(
            seller_tid,
            org_role="SELLER",
            redacted=False,
            shared_correlation_trace_id=shared_corr_trace_id,
            cross_org_parent_span_id=cross_parent,
        )
        all_seller_redacted_spans.extend(seller_redacted)
        all_seller_unredacted_spans.extend(seller_unredacted)

        if mode == "mode2_redacted":
            seller_shared_for_buyer = seller_redacted
            all_shared_spans_transmitted.extend(seller_redacted)
        elif mode == "mode3_unredacted":
            seller_shared_for_buyer = [
                {k: v for k, v in sp.items() if k != "mlflow.spanInputs"}
                for sp in seller_unredacted
                if sp.get("gen_ai.tool.name") or sp.get("policy_evaluated")
            ]
            all_shared_spans_transmitted.extend(seller_unredacted)
        else:
            seller_shared_for_buyer = []

        mcp_outcome = mcp_res.get("outcome", "REJECTED")
        if mcp_outcome != "BOOKED":
            had_any_rejection = True

        turn_logs.append(
            {
                "turn": turn,
                "buyer_action": b_state["action"],
                "buyer_cpm": b_state["booking_payload"].get("cpm"),
                "buyer_payload": b_state["booking_payload"],
                "buyer_message": b_state["buyer_message"],
                "seller_outcome": mcp_outcome,
                "seller_policy_evaluated": mcp_res.get("policy_evaluated", ""),
                "seller_error_type": mcp_res.get("error_type", ""),
                "seller_response": last_seller_response,
                "buyer_trace_id": buyer_tid,
                "seller_trace_id": seller_tid,
                "shared_spans_sent_to_buyer_count": len(seller_shared_for_buyer),
            }
        )
        history_summary.append(
            f"Turn {turn}: Buyer={b_state['action']} (CPM=${b_state['booking_payload'].get('cpm')}) -> Seller={mcp_outcome}"
        )

        if mcp_outcome == "BOOKED":
            final_outcome = "BOOKED"
            break
        if b_state["action"] == "WALK_AWAY":
            final_outcome = "ABORTED_WALK_AWAY"
            break

    negotiation_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    # Automated confidentiality leak audit on all traces shared across org boundaries
    leak_report = scan_shared_traces_for_leaks(
        all_shared_spans_transmitted,
        scenario=scenario,
        check_forbidden_keys=(mode == "mode2_redacted"),
    )

    return {
        "scenario_id": scenario_id,
        "category": scenario["category"],
        "mode": mode,
        "ground_truth_root_cause": scenario["ground_truth_root_cause"],
        "solvable": scenario["solvable"],
        "expected_blame_agent": scenario["expected_blame_agent"],
        "expected_blame_tool": scenario["expected_blame_tool"],
        "final_outcome": final_outcome,
        "succeeded": final_outcome == "BOOKED",
        "had_any_rejection": had_any_rejection,
        "turns_taken": turns_taken,
        "total_tokens": total_tokens,
        "negotiation_latency_ms": negotiation_latency_ms,
        "confidentiality_leak_count": leak_report["leak_count"],
        "confidentiality_leak_samples": leak_report["leak_details"][:5],
        "mlflow_trace_ids": mlflow_trace_ids,
        "turn_logs": turn_logs,
        "buyer_redacted_spans": all_buyer_redacted_spans,
        "seller_redacted_spans": all_seller_redacted_spans,
        "buyer_unredacted_spans": all_buyer_unredacted_spans,
        "seller_unredacted_spans": all_seller_unredacted_spans,
    }


def load_scenarios(path: Path = SCENARIOS_PATH) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["scenarios"]


if __name__ == "__main__":
    # Quick smoke test of 1 scenario across all 3 modes if run directly
    scenarios = load_scenarios()
    init_org_databases(scenarios)
    init_mlflow(reset_db=False)
    llm_cfg = detect_and_init_llm(json_mode=True)
    print(f"[experiment.py] LLM backbone: {llm_cfg.provider} / {llm_cfg.model_name}")
    buyer_g = build_buyer_graph(llm_cfg.llm)
    seller_g = build_seller_graph(llm_cfg.llm)
    sample = next(s for s in scenarios if s["scenario_id"] == "SCEN-24")
    for m in ("mode1_isolated", "mode2_redacted", "mode3_unredacted"):
        res = run_single_scenario(sample, m, buyer_g, seller_g)
        print(
            f"  {sample['scenario_id']} | {m:16s} | outcome={res['final_outcome']:17s} "
            f"| turns={res['turns_taken']} | tokens={res['total_tokens']} | leaks={res['confidentiality_leak_count']}"
        )
