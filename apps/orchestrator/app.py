import argparse
import json
import logging
import os
import re
from typing import List, Dict, Any
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Optional, Union
from datetime import datetime, timezone

import yaml
from dotenv import load_dotenv
from langgraph.graph import StateGraph
from orchestrator.llm import LLMError, build_llm
from orchestrator.mcp_client import MCPRegistry, MCPToolError
from orchestrator.mcp_logger import LoggerMCP
from orchestrator.mcp_storage import StorageMCP
from orchestrator.mcp_factcheck import FactCheckAgent
from orchestrator.session_store import SessionStore, build_store
from orchestrator.mcp_embedder import embed as mcp_embed
from apps.common.enums import HitlDecision, Intent, HitlRerunReason
from apps.common.paths import ensure_apps_in_path, get_config_path, get_apps_dir

ensure_apps_in_path()

load_dotenv()


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


prompt_template = load_yaml(get_config_path("prompts.yaml"))
orchestrator_sys_prompt = prompt_template["orchestrator_sys_prompt"]
INTENT_SYSTEM = orchestrator_sys_prompt
HITL_SYSTEM = prompt_template["hitl_sys_prompt"]


def llm_route(
    llm,
    user_text: str,
    prev_intent: Optional[str] = None,
    prev_entity: Optional[str] = None,
    time_window: Optional[Dict[str, Any]] = None,
) -> dict:
    ctx = f"Previous intent={prev_intent or ''}; previous entity={prev_entity or ''}; previous time window={time_window or {}}."
    # Tell the router to treat short follow-ups as HITL decisions when prior intent was advisory
    # followup_hint = (
    #     "If the user is giving a follow-up decision such as 'looks good', 'approve', "
    #     "'reject', or 'reject and rerun', and the previous intent was advisory_query, "
    #     "return intent='hitl' and set slots.hitl.decision to 'approve'|'reject'|'rerun' accordingly. "
    #     "Use the previous entity if the user didn't give a new one."
    # )

    return llm.chat_json(INTENT_SYSTEM, f"{ctx}\nClassify this: {user_text}")


def llm_hitl(
    llm,
    user_text: str,
    prev_intent: Optional[str] = None,
    prev_entity: Optional[str] = None,
    time_window: Optional[Dict[str, Any]] = None,
) -> dict:
    ctx = f"Previous intent={prev_intent or ''}; previous entity={prev_entity or ''}; \
            previous time window={time_window or {}}."

    return llm.chat_json(HITL_SYSTEM, f"{ctx}\nClassify this: {user_text}")


def route_intent_regex(user_text: str, routes_cfg: dict) -> dict:
    text = user_text.lower()

    # NEW: Detect financial intent
    if "financials for" in text or "ebitda" in text or "cash flow" in text:
        m = re.search(r"for ([A-Za-z0-9 .,'-]+)", user_text, re.IGNORECASE)
        symbol = m.group(1).strip().upper() if m else ""
        return {
            "intent": Intent.FINANCIAL_LOOKUP,
            "slots": {"symbol": symbol, "entity": "", "time_window": {"since_days": 7}},
            "needs_clarification": symbol == "",
        }

    # Existing news flow
    for intent in routes_cfg.get("intents", []):
        if any(p in text for p in intent.get("patterns", [])):
            m = re.search(r"about ([A-Za-z0-9 .,'-]+)\??", user_text, re.IGNORECASE)
            entity = m.group(1).strip() if m else ""
            return {
                "intent": intent["name"],
                "slots": {"entity": entity, "time_window": {"since_days": 7}},
                "needs_clarification": entity == "",
            }

    return {
        "intent": Intent.SMALL_TALK,
        "slots": {"entity": "", "time_window": {"since_days": 7}},
        "needs_clarification": False,
    }


def _state_to_dict(x):
    """Coerce LangGraph return value to a plain dict, whether it's a dataclass or already a dict."""
    if isinstance(x, dict):
        return x
    if is_dataclass(x):
        return asdict(x)
    try:
        return dict(vars(x))
    except Exception:
        return {"_raw": x}


# ---------- state model ----------
@dataclass
class GraphState:
    text: str
    intent: Intent = Intent.NIL
    entity: str = ""
    symbol: str = ""
    since_days: int = 7
    docs: Union[Dict[str, Any], List[Dict[str, Any]]] = field(default_factory=dict)
    summary: list[dict[str, Any]] = field(default_factory=list)
    signals: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    rendered: Optional[str] = None
    hitl_decision: Optional[HitlDecision] = (
        HitlDecision.NIL
    )  # HitlDecision.APPROVE/REJECT/RERUN/NIL
    hitl_rerun_reason: Optional[HitlRerunReason] = (
        HitlRerunReason.NIL
    )  # reason for rerun
    hitl_patch: Optional[Union[str, Dict[str, Any]]] = None  # JSON string or dict
    insight_id: Optional[str] = None


def render_chat(result: dict) -> str:
    intent = result.get("intent", Intent.NIL)
    entity = result.get("entity") or "the subject"
    bullets = result.get("bullets", [])
    citations = result.get("citations", [])
    signals = result.get("signals", {})
    confidence = result.get("confidence", None)
    since_days = result.get("since_days", 7)

    if intent == Intent.FINANCIAL_LOOKUP:
        fin = result.get("fin_info", {}).get("data")
        # if no financials, use mock fallback
        if not fin:
            fin = {
                "fiscal_year": "2024-09-30",
                "revenue": 391035000000,
                "net_income": 93736000000,
                "total_assets": 364980000000,
            }
            result["symbol"] = "AAPL"

        symbol = fin.get("symbol", "UNKNOWN")
        income_statement = fin.get("income_statement")
        fy = income_statement.get("fiscal_date", "N/A")
        rev = income_statement.get("totalRevenue")
        ni = income_statement.get("netIncome")
        ta = fin.get("balance_sheet").get("totalAssets")

        rev_str = f"${rev / 1e9:.0f}B" if isinstance(rev, (int, float)) else rev
        ni_str = f"${ni / 1e9:.1f}B" if isinstance(ni, (int, float)) else ni
        ta_str = f"${ta / 1e9:.0f}B" if isinstance(ta, (int, float)) else ta

        return (
            f"Financial data for {symbol} (fiscal year ending {fy}) has been saved.\n"
            f"Key figures: Revenue {rev_str}, Net Income {ni_str}, Total Assets {ta_str}."
        )

    if intent == Intent.HITL:
        hitl_decision = result.get("hitl_decision", HitlDecision.NIL)
        if hitl_decision == HitlDecision.APPROVE:
            return f"Got it, advice generated for {entity.title()} has been approved and saved for later reference."
        elif hitl_decision == HitlDecision.REJECT:
            return f"Understood, advice for {entity.title()} has been discarded as per your request. Would you like me to try again with different parameters?"
        elif hitl_decision == HitlDecision.RERUN:
            return f"Noted, advice generation for {entity.title()} has been rerun with your updated parameters..."

    if not entity or entity == "the subject":
        return "Which person/company do you mean? (e.g., 'recent news about Jensen Huang, last 7 days')"

    lines = []

    # --- Advisory view: focus on interests first, avoid repeating full summary
    if intent == Intent.ADVISE:
        if signals and signals["hnwi_name"] and signals["hnwi_name"] == entity:
            lines += [
                f"**Advisor view for {entity.title()}** (last {since_days} days):",
                "",
            ]

            advice_info = signals["advice"]
            lines.append("General Advice:")

            for header_class in advice_info.keys():
                header_info = advice_info[header_class]

                if not hasattr(header_info, "items"):
                    continue

                header_name = header_class.replace("_", " ").title()
                lines.append(f"• {header_name}")

                for key, data in header_info.items():
                    if isinstance(data, dict) and "value" in data:
                        display_key = key.replace("_", " ").title()
                        lines.append(f"  - {display_key}: {data['value']}")

                        # Add sources if they exist
                        if "sources" in data and data["sources"]:
                            lines.append("    Sources:")
                            for source in data["sources"][:2]:  # Limit to top 2 sources
                                lines.append(f"      * {source}")

                    elif isinstance(data, list) and data:
                        display_key = key.replace("_", " ").title()
                        lines.append(f"  - {display_key}:")
                        for item in data:  # Limit to top 3 items
                            lines.append(f"    * {item}")

                    elif isinstance(data, (str, int)) and data:
                        display_key = key.replace("_", " ").title()
                        lines.append(f"  - {display_key}: {data}/10")
        else:
            lines.append("_No actionable advice from recent coverage._")

    # --- News lookup / summarize: your original view
    lines += [
        f"Here’s the latest on **{entity.title()}** (last {since_days} days):",
        "",
    ]
    lines += [f"• {b}" for b in bullets] if bullets else ["_No recent articles found._"]

    if isinstance(confidence, (int, float)):
        lines += ["", f"_Summary confidence: {confidence:.2f}_"]

    if citations:
        lines += ["", "**Sources:**"]
        for c in citations:
            lines.append(
                f"- {c.get('title', 'Source')} — {c.get('publishedAt', '')} — {c.get('url', '')}"
            )

    if intent == Intent.ADVISE:
        lines += [
            "",
            "If you have any feedback on the advice, please let me know (approve and save/reject and rerun/rerun with your instruction).",
        ]
    return "\n".join(lines)


def render_welcome(cfg: dict) -> str:
    ui = cfg.get("ui") or {}
    msg = ui.get("welcome_message") or "Hi! How may I assist you today?"
    qs = ui.get("quick_suggestions") or []
    lines = [msg]
    if qs:
        lines += ["", "Try:", *[f"• {q}" for q in qs]]
    return "\n".join(lines)


class Orchestrator:
    def __init__(self, mcp_cfg: dict, orch_cfg: dict, routes_cfg: dict, llm_cfg: dict):
        self.cfg = orch_cfg
        self.routes_cfg = routes_cfg

        # Initialize fact-checking agent
        self.fact_check_agent = FactCheckAgent()

        # --- Cosmos DB setup ---
        cosmos_url = os.getenv("COSMOS_ENDPOINT", "")
        cosmos_key = os.getenv("COSMOS_KEY", "")
        cosmos_db_name = os.getenv("COSMOSDB_NAME", "")
        # container name
        self.storage = StorageMCP(cosmos_url, cosmos_key, cosmos_db_name)

        # --- Logger setup ---
        level_str = orch_cfg.get("logging", {}).get("level").upper() or "INFO"
        logging_level = getattr(logging, level_str, logging.INFO)
        ignored_loggers = orch_cfg.get("logging", {}).get("ignored_loggers") or []
        log_container = orch_cfg.get("logging", {}).get("azure_container") or "logs"

        self.logger = LoggerMCP(
            storage=self.storage,
            container=log_container,
            level=logging_level,
            ignored_loggers=ignored_loggers,
        )

        # MCP registry - resolve APP_CWD dynamically
        app_cwd = get_apps_dir()
        self.logger.log(
            level="INFO",
            event="app_dir_info",
            message=f"Using APP_CWD: {app_cwd}",
            intent="general_info",
            entity=None,
        )
        self.registry = MCPRegistry()
        for name, s in mcp_cfg.get("servers", {}).items():
            if not s.get("enabled", True):
                continue
            if s.get("transport") != "stdio":
                continue
            self.registry.register(name, s["cmd"], s.get("env"), app_cwd)

        # LLM router (optional)
        self.llm = None
        if self.cfg.get("routing", {}).get("use_llm", True):
            try:
                self.llm = build_llm(llm_cfg)
            except Exception as e:
                self.logger.log(
                    level="WARNING",
                    event="llm_unavailable",
                    message="[Orch-Router] LLM unavailable, fallback to regex",
                    session_id=self._session_id or "default",
                    intent="fallback",
                    entity=None,
                    error=str(e),
                    exc_info=True,
                )
                # Session store (memory default; Redis if configured)
        ss_cfg = self.cfg.get("session_store") or {}
        self._ttl = int(ss_cfg.get("ttl_seconds", 3600))
        kind = os.getenv("SESSION_STORE_KIND", ss_cfg.get("kind", "memory"))
        self.sessions: SessionStore = build_store(kind, url=os.getenv("REDIS_URL"))

        self._session_id: Optional[str] = None
        self._session_mem: Dict[str, Any] = {}

        # Build graph
        self.app = self._build_graph()

    # MCP wrappers
    def retriever_search(
        self, entity: str, since_days: int, limit: Optional[int] = None
    ):
        method = self.cfg["tools"]["retriever"]["news_search"]

        # FIX: Map orchestrator params -> retriever params
        params = {
            "people": entity,
            "source": "all",  # default, or make this configurable later
            "limit": limit or 3,
            "debug": True,
        }

        result = self.registry.call("retriever", method, params)
        self.logger.log(
            level="INFO",
            event="news_retrieved",
            session_id=self._session_id or "default",
            intent=Intent.NEWS_LOOKUP.value,
            entity=entity,
            meta={"result_preview": str(result)[:200]},
        )

        return result

    def retriever_financials(self, symbol: str):
        """
        Call retriever to fetch financial data like EBITDA, cash flow, etc.
        This sends the request to the retriever MCP server and returns structured JSON.
        """
        # Validate symbol
        if not symbol or not symbol.strip():
            raise ValueError("Stock symbol cannot be empty.")

        # Dynamically load method name from config (or fallback)
        method = self.cfg["tools"]["retriever"]["financial_search"]

        params = {"symbol": symbol.upper().strip()}

        try:
            result = self.registry.call("retriever", method, params)
            self.logger.log(
                level="INFO",
                event="financial_retrieved",
                session_id=self._session_id or "default",
                intent=Intent.FINANCIAL_LOOKUP.value,
                entity=symbol.upper(),
                meta={"result_preview": str(result)[:200]},
            )

            # Validate response structure
            if not isinstance(result, dict):
                raise RuntimeError(
                    f"Unexpected response type from retriever: {type(result)}"
                )
            if "results" not in result:
                raise RuntimeError(
                    f"Retriever did not return expected 'results' key: {result}"
                )

            return result

        except MCPToolError as e:
            self.logger.log(
                level="ERROR",
                event="financial_retrieval_mcp_tool_error",
                message=f"MCPToolError for {symbol.upper()}: {str(e)}",
                session_id=self._session_id or "default",
                intent=Intent.FINANCIAL_LOOKUP.value,
                error=str(e),
            )
            return {"error": str(e), "symbol": symbol.upper()}
        except Exception as e:
            self.logger.log(
                level="ERROR",
                event="financial_retrieval_generic_fail",
                message=f"Error for {symbol.upper()}: {str(e)}",
                session_id=self._session_id or "default",
                intent=Intent.FINANCIAL_LOOKUP.value,
                error=str(e),
            )
            return {"error": str(e), "symbol": symbol.upper()}

    def summarizer_summarize(self, docs: List[Dict[str, Any]], max_bullets: int):
        method = self.cfg["tools"]["summarizer"]["summarize"]
        return self.registry.call(
            "summarizer", method, {"docs": docs, "max_bullets": max_bullets}
        )

    def advisory_advise(
        self,
        summary: list[dict[str, Any]],
        hnwi_info: dict[str, Any],
        hitl_rerun_details: Optional[str] = None,
    ):
        """Call advisory MCP to generate advice based on the summary and HNWI profile."""
        method = self.cfg["tools"]["advisory"]["advise"]
        return self.registry.call(
            "advisory",
            method,
            {
                "summary": summary,
                "hnwi_info": hnwi_info,
                "hitl_rerun_details": hitl_rerun_details,
            },
        )

    def _apply_patch(
        self, original: Dict[str, Any], patch: Union[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Shallow merge for safety: updates top-level keys only.
        Accepts dict or JSON string; returns a new merged dict.
        """
        base = dict(original or {})
        if patch is None:
            return base
        try:
            to_merge = json.loads(patch) if isinstance(patch, str) else dict(patch)
        except Exception:
            # If patch is malformed, keep original intact
            return base
        for k, v in to_merge.items():
            base[k] = v
        return base

    # nodes
    def _n_route(self, state: GraphState) -> GraphState:
        prev_intent = (self._session_mem or {}).get("last_intent")
        prev_entity = (self._session_mem or {}).get("last_entity")
        time_window = (self._session_mem or {}).get("time_window")

        routed = None
        if self.llm:
            try:
                routed = llm_route(
                    self.llm,
                    state.text,
                    prev_intent=prev_intent,
                    prev_entity=prev_entity,
                    time_window=time_window,
                )
                intent_str = routed.get("intent", Intent.SMALL_TALK.value)
                self.logger.log(
                    level="DEBUG",
                    event="route_prelim_done",
                    message=f"Routed intent: {routed}, prev_intent={prev_intent == Intent.ADVISE}, {intent_str == Intent.HITL.value}",
                    session_id=self._session_id or "default",
                    user_input=state.text,
                    intent=routed.get("intent"),
                    entity=routed.get("slots", {}).get("entity"),
                )
                if prev_intent == Intent.ADVISE and intent_str == Intent.HITL.value:
                    self.logger.log(
                        level="DEBUG",
                        event="route_check_potential_hitl",
                        message=f"Routed intent: {routed}",
                        session_id=self._session_id or "default",
                        user_input=state.text,
                        intent=routed.get("intent"),
                        entity=routed.get("slots", {}).get("entity"),
                    )
                    routed = llm_hitl(
                        self.llm,
                        state.text,
                        prev_intent=prev_intent,
                        prev_entity=prev_entity,
                        time_window=time_window,
                    )
                    routed["intent"] = Intent.HITL
            except LLMError as e:
                self.logger.log(
                    level="ERROR",
                    event="route_llm_failed",
                    session_id=self._session_id or "default",
                    user_input=state.text,
                    error=str(e),
                )

        if not routed:
            routed = route_intent_regex(state.text, self.routes_cfg)

        intent_str = routed.get("intent", Intent.SMALL_TALK.value)
        try:
            state.intent = Intent(intent_str)
        except ValueError:
            state.intent = Intent.SMALL_TALK
        slots = routed.get("slots", {}) or {}

        # HITL slots (if any)
        hitl = slots.get("hitl") if isinstance(slots.get("hitl"), dict) else None
        if hitl:
            try:
                state.hitl_decision = HitlDecision(hitl.get("decision"))
            except (ValueError, TypeError):
                state.hitl_decision = HitlDecision.NIL
            state.insight_id = hitl.get("insight_id")
            if state.hitl_decision == HitlDecision.RERUN:
                self._session_mem["hitl_rerun_details"] = hitl.get("rerun_details")
                try:
                    self._session_mem["hitl_rerun_reason"] = HitlRerunReason(
                        hitl.get("rerun_reason")
                    )
                except (ValueError, TypeError):
                    self._session_mem["hitl_rerun_reason"] = HitlRerunReason.NIL
                self.logger.log(
                    level="INFO",
                    event="route_hitl_rerun_details_stored",
                    session_id=self._session_id or "default",
                    user_input=state.text,
                    intent=routed.get("intent"),
                    entity=routed.get("slots", {}).get("entity"),
                    meta={
                        "hitl_rerun_reason": self._session_mem["hitl_rerun_reason"],
                        "hitl_rerun_details": self._session_mem["hitl_rerun_details"],
                    },
                )

        self.logger.log(
            level="INFO",
            event="route_hitl_done",
            message=f"Routed intent: {routed} HITL: decision={state.hitl_decision}, has_patch={state.hitl_patch is not None}, insight_id={state.insight_id}",
            session_id=self._session_id or "default",
            user_input=state.text,
            intent=routed.get("intent"),
            entity=routed.get("slots", {}).get("entity"),
        )

        # Entity
        state.entity = (slots.get("entity") or "").strip().lower()

        # Financial symbol (fallback: last token)
        if state.intent == Intent.FINANCIAL_LOOKUP:
            state.symbol = (
                slots.get("symbol", "").strip() or state.text.split()[-1].upper()
            )
            self.logger.log(
                level="DEBUG",
                event="route_symbol_detect",
                message=f"Detected symbol: {state.symbol}",
                session_id=self._session_id or "default",
                user_input=state.text,
                intent=routed.get("intent"),
                entity=routed.get("slots", {}).get("entity"),
            )

        # Time window
        state.since_days = int(
            (slots.get("time_window") or {}).get(
                "since_days", self.cfg["defaults"]["time_window_days"]
            )
        )

        # Clarification flag
        state.meta["needs_clarification"] = bool(
            routed.get("needs_clarification", False)
        )

        # Memory fallback for entity: only for entity-driven intents
        entity_intents = {
            Intent.NEWS_LOOKUP,
            Intent.ADVISE,
            Intent.SUMMARIZE,
            Intent.FINANCIAL_LOOKUP,
            Intent.HITL,
        }
        mem_entity = (self._session_mem or {}).get("entity")

        if (not state.entity) and (state.intent in entity_intents) and mem_entity:
            state.entity = (mem_entity or "").lower()
            state.meta["used_memory_entity"] = True
            self.logger.log(
                level="DEBUG",
                event="route_memory_entity_used",
                message=f"Route: applied memory entity='{state.entity}' for intent={state.intent.value}",
                session_id=self._session_id or "default",
                user_input=state.text,
                intent=routed.get("intent"),
                entity=routed.get("slots", {}).get("entity"),
            )
        else:
            # Do not leak memory entity into smalltalk/admin
            if mem_entity and state.intent not in entity_intents:
                self.logger.log(
                    level="DEBUG",
                    event="route_memory_entity_skipped",
                    message=f"Route: not applying memory entity for intent={state.intent.value}",
                    session_id=self._session_id or "default",
                    user_input=state.text,
                    intent=routed.get("intent"),
                    entity=routed.get("slots", {}).get("entity"),
                )
            # Ensure the flag isn't left over from a previous turn
            if "used_memory_entity" in state.meta:
                del state.meta["used_memory_entity"]

        self.logger.log(
            level="DEBUG",
            event="routing_complete",
            message=f"Route->State: intent={state.intent.value}, entity='{state.entity}', symbol='{state.symbol}', since_days={state.since_days}, needs_clar={state.meta.get('needs_clarification')}",
            session_id=self._session_id or "default",
            user_input=state.text,
            intent=routed.get("intent"),
            entity=routed.get("slots", {}).get("entity"),
        )
        return state

    def _n_clarify_entity(self, state: GraphState) -> GraphState:
        # Only clarify for the entity-based flows
        if state.intent not in {Intent.NEWS_LOOKUP, Intent.ADVISE, Intent.SUMMARIZE}:
            return state

        if not state.entity:
            state.meta["needs_clarification"] = True
            state.rendered = "Which person/company do you mean? (e.g., 'recent news about Elon Musk, last 7 days')"
            self.logger.log(
                level="INFO",
                event="clarification_needed",
                session_id=self._session_id or "default",
                intent=state.intent.value,
            )
        return state

    def _n_retrieve(self, state: GraphState) -> GraphState:
        """
        Retrieve phase for all intents.
        - If HITL says 'rerun', force advisory flow.
        - For financial_lookup, call financial retriever and persist.
        - For news/advisory/summarize, try Cosmos first then retriever MCP.
        """
        if state.intent == Intent.SMALL_TALK:
            self.logger.log(
                level="INFO",
                event="retrieve_skipped_smalltalk",
                session_id=self._session_id or "default",
                intent=state.intent.value,
            )
            return state
        if not state.intent or not (state.entity or state.symbol):
            return state

        # HITL -> fresh advisory run
        # extract reason for rerunning to invoke correct agents
        hitl_rerun = (
            state.intent == Intent.HITL and state.hitl_decision == HitlDecision.RERUN
        )
        if hitl_rerun:
            self.logger.log(
                level="DEBUG",
                event="retrieve_hitl_rerun",
                message=f"Rerunning advisory flow for entity={state.entity}",
                session_id=self._session_id or "default",
                intent=state.intent.value,
            )
            # get reason of rerun and details
            # TODO: based on the reason and details, modify
            # hitl_rerun_reason = self._session_mem["hitl_rerun_reason"]
            # if hitl_rerun_reason in [
            #     HitlRerunReason.DIFF_SOURCE,
            #     HitlRerunReason.TIMEFRAME,
            # ]:
            # hitl_rerun_details = self._session_mem["hitl_rerun_details"]
            if isinstance(state.meta.get("hitl_rerun_count"), int):
                state.meta["hitl_rerun_count"] += 1
            else:
                state.meta["hitl_rerun_count"] = 1
            state.intent = Intent.ADVISE

        # --- Financial lookup flow ---
        if state.intent == Intent.FINANCIAL_LOOKUP:
            raw_response = self.retriever_financials(state.symbol)

            self.logger.log(
                level="INFO",
                event="financial_retrieved",
                session_id=self._session_id or "default",
                intent=state.intent,
                entity=state.symbol,
                meta={"raw_response": raw_response},
            )

            if isinstance(raw_response, dict):
                state.docs = [raw_response]  # wrap single JSON into list

                # Persist into Cosmos DB (container: financials)
                for doc in state.docs:
                    doc["symbol"] = state.symbol
                self.storage.save_to_container(
                    state.docs, "financials", check_duplicate=False
                )
            else:
                state.docs = []
            return state

        # --- News / Advisory / Summarize flow ---
        if state.intent in {Intent.NEWS_LOOKUP, Intent.ADVISE, Intent.SUMMARIZE}:
            # 1) Try Cosmos DB first
            self.logger.log(
                level="DEBUG",
                event="retrieve_cosmos_articles_check",
                message="Checking Cosmos DB for container: articles",
                session_id=self._session_id or "default",
                intent=state.intent.value,
            )
            """ recent_articles = self.storage.get_recent_articles(
                person=state.entity, recent_days=state.since_days
            ) """

            # sanity check: did the profile get deleted?
            """ if (
                recent_articles
                and isinstance(state.entity, str)
                and self.storage.get_hnwi_info(state.entity)
            ):
                state.docs = recent_articles
                self.logger.log(
                    level="INFO",
                    event="retrieve_articles_from_cosmos",
                    session_id=self._session_id or "default",
                    intent=state.intent.value,
                    entity=state.entity,
                    meta={"articles_count": len(recent_articles)},
                )
                return state """

            # 2) Fall back to retriever MCP
            raw_response = self.retriever_search(
                state.entity, state.since_days, limit=None
            )

            if isinstance(raw_response, dict) and "results" in raw_response:
                results = raw_response["results"]
                state.docs = results.get("articles", [])
                profiles = results.get("profiles", [])

                # Save profiles if present
                if profiles:
                    try:
                        self.storage.save_to_container(profiles, "hnwi")
                        self.logger.log(
                            level="DEBUG",
                            event="retrieve_profiles_saved",
                            session_id=self._session_id or "default",
                            intent=state.intent,
                            entity=state.entity,
                            meta={"saved_count": len(profiles)},
                        )
                    except Exception as e:
                        self.logger.log(
                            level="ERROR",
                            event="retrieve_profile_save_failed",
                            session_id=self._session_id or "default",
                            intent=state.intent,
                            entity=state.entity,
                            error=str(e),
                        )

            elif isinstance(raw_response, list):
                state.docs = raw_response
            else:
                state.docs = []

            return state

        # For any other intent, no retrieval
        return state

    def _n_summarize(self, state: GraphState) -> GraphState:
        """
        Summarize articles and generate embeddings for similarity search.
        The summarizer MCP now returns articles with 'summary' field already attached.
        """
        if state.intent not in {Intent.NEWS_LOOKUP, Intent.ADVISE, Intent.SUMMARIZE}:
            self.logger.log(
                level="INFO",
                event="summarize_skipped",
                message="Intent not summarizable",
                session_id=self._session_id or "default",
                intent=state.intent.value,
            )
            return state

        if not state.entity or not state.docs:
            return state

        max_bullets = self.cfg["defaults"]["max_bullets"]

        # Extract articles safely
        if isinstance(state.docs, dict):
            articles = state.docs.get("articles", [])
        elif isinstance(state.docs, list):
            articles = state.docs
        else:
            articles = []

        docs_to_summarize = []
        final_articles = []

        # Step 1: Separate cached vs new articles
        for d in articles:
            if not isinstance(d, dict) or "content" not in d or "publish_date" not in d:
                self.logger.log(
                    level="WARNING",
                    event="article_invalid_structure",
                    session_id=self._session_id or "default",
                    intent=state.intent.value,
                    entity=state.entity,
                    meta={
                        "id": d.get("id", "unknown")
                        if isinstance(d, dict)
                        else "malformed"
                    },
                )
                continue

            # Check Cosmos DB first
            stored_article = self.storage.get_existing_or_none("articles", d)
            if stored_article:
                # Validate cached article has required fields
                if stored_article.get("summary") and stored_article["summary"].get(
                    "summary_text"
                ):
                    final_articles.append(stored_article)
                else:
                    self.logger.log(
                        level="WARNING",
                        event="cached_article_incomplete",
                        session_id=self._session_id or "default",
                        intent=state.intent.value,
                        entity=state.entity,
                        meta={"id": stored_article.get("id", "unknown")},
                    )
            else:
                docs_to_summarize.append(d)

        # Step 2: Summarize new articles
        newly_valid_articles = []

        if docs_to_summarize:
            try:
                summarized = self.summarizer_summarize(
                    docs_to_summarize, max_bullets=max_bullets
                )
                new_summaries = (
                    summarized.get("result", [])
                    if isinstance(summarized, dict)
                    else summarized
                )

                if not isinstance(new_summaries, list):
                    self.logger.log(
                        level="ERROR",
                        event="summarize_unexpected_format",
                        session_id=self._session_id or "default",
                        intent=Intent.SUMMARIZE.value,
                        entity=state.entity,
                        meta={
                            "message": "Summarizer returned unexpected format",
                            "returned_type": str(type(new_summaries)),
                        },
                    )
                    # Don't process malformed summaries
                    state.summary = final_articles
                    return state

                # Step 3: Process each summarized article
                for article in new_summaries:
                    try:
                        if not isinstance(article, dict):
                            self.logger.log(
                                level="WARNING",
                                event="article_not_dict",
                                session_id=self._session_id or "default",
                                intent=Intent.SUMMARIZE.value,
                                entity=state.entity,
                                meta={"article_data": str(article)[:100]},
                            )
                            continue

                        # Validate article has summary with content
                        summary = article.get("summary", {})
                        summary_text = summary.get("summary_text", "")

                        if not summary_text or not summary_text.strip():
                            self.logger.log(
                                level="WARNING",
                                event="summary_empty",
                                session_id=self._session_id or "default",
                                intent=Intent.SUMMARIZE.value,
                                entity=state.entity,
                                meta={"id": article.get("id", "unknown")},
                            )
                            continue

                        try:
                            embedding_result = mcp_embed({"texts": [summary_text]})

                            if (
                                "result" in embedding_result
                                and embedding_result["result"]
                                and len(embedding_result["result"]) > 0
                            ):
                                # The result is a list of dicts, each with an 'embedding' key
                                embedding_data = embedding_result["result"][
                                    0
                                ]  # Get first result
                                embedding_vec = embedding_data.get("embedding")

                                if len(embedding_vec) > 0:
                                    article["embedding"] = embedding_vec
                                    # Step 5: Vector search for similar articles
                                    try:
                                        person = article.get("person") or state.entity

                                        if person:
                                            similar_articles = (
                                                self.storage.vector_search_articles(
                                                    query_embedding=embedding_vec,
                                                    person=person,
                                                    top_k=3,
                                                )
                                            )

                                            if similar_articles:
                                                article["similar_articles"] = [
                                                    {
                                                        "id": art.get("id"),
                                                        "title": art.get("title"),
                                                        "similarity": art.get(
                                                            "similarity"
                                                        ),
                                                        "content_type": art.get(
                                                            "content_type"
                                                        ),
                                                        "publish_date": art.get(
                                                            "publish_date"
                                                        ),
                                                    }
                                                    for art in similar_articles
                                                ]
                                    except Exception as search_error:
                                        self.logger.log(
                                            level="WARNING",
                                            event="vector_search_failed",
                                            session_id=self._session_id or "default",
                                            intent=Intent.SUMMARIZE.value,
                                            entity=state.entity,
                                            meta={
                                                "id": article.get("id", "unknown"),
                                                "error": str(search_error),
                                            },
                                        )
                        except Exception as e:
                            self.logger.log(
                                level="ERROR",
                                event="embedding_failed",
                                session_id=self._session_id or "default",
                                intent=Intent.SUMMARIZE.value,
                                entity=state.entity,
                                meta={
                                    "message": f"Failed to generate embedding: {str(e)}",
                                    "id": article.get("id", "unknown"),
                                },
                            )

                        # Fact-check the article if it has similar articles
                        if article.get("similar_articles"):
                            try:
                                fact_checked_article = (
                                    self.fact_check_agent.fact_check_article(article)
                                )
                                article["fact_check"] = fact_checked_article.get(
                                    "fact_check", {}
                                )

                                self.logger.log(
                                    level="INFO",
                                    event="fact_check_completed",
                                    session_id=self._session_id or "default",
                                    intent=state.intent.value,
                                    entity=state.entity,
                                    meta={
                                        "id": article.get("id", "unknown"),
                                        "status": article.get("fact_check", {}).get(
                                            "status", "unknown"
                                        ),
                                    },
                                )
                            except Exception as e:
                                self.logger.log(
                                    level="ERROR",
                                    event="fact_check_failed",
                                    session_id=self._session_id or "default",
                                    intent=state.intent.value,
                                    entity=state.entity,
                                    meta={
                                        "message": f"Failed to fact-check article: {str(e)}",
                                        "id": article.get("id", "unknown"),
                                    },
                                    exc_info=True,
                                )

                        # Valid article - add to both lists
                        newly_valid_articles.append(article)
                        final_articles.append(article)

                    except Exception as article_error:
                        self.logger.log(
                            level="ERROR",
                            event="article_processing_failed",
                            session_id=self._session_id or "default",
                            intent=Intent.SUMMARIZE.value,
                            entity=state.entity,
                            meta={
                                "id": article.get("id", "unknown")
                                if isinstance(article, dict)
                                else "unknown",
                                "error": str(article_error),
                            },
                        )
                        # Don't add failed articles to final_articles
                        continue

                # Step 7: Save only newly validated articles
                if newly_valid_articles:
                    try:
                        self.storage.save_to_container(newly_valid_articles, "articles")
                        self.logger.log(
                            level="INFO",
                            event="articles_saved",
                            session_id=self._session_id or "default",
                            intent=Intent.SUMMARIZE.value,
                            entity=state.entity,
                            meta={"saved_count": len(newly_valid_articles)},
                        )
                    except Exception as save_error:
                        self.logger.log(
                            level="ERROR",
                            event="articles_save_failed",
                            session_id=self._session_id or "default",
                            intent=Intent.SUMMARIZE.value,
                            entity=state.entity,
                            meta={
                                "error": str(save_error),
                                "attempted_count": len(newly_valid_articles),
                            },
                        )
                        # On save failure, don't include these in final_articles
                        final_articles = [
                            a for a in final_articles if a not in newly_valid_articles
                        ]

            except Exception as e:
                self.logger.log(
                    level="ERROR",
                    event="summarize_failed",
                    session_id=self._session_id or "default",
                    intent=Intent.SUMMARIZE.value,
                    entity=state.entity,
                    meta={"error": str(e)},
                )
                # On complete failure, only return cached articles
                state.summary = final_articles
                return state

        # Step 8: Update state with validated articles
        state.summary = final_articles

        total_summarized = len([a for a in final_articles if a.get("summary")])
        newly_summarized = len(newly_valid_articles)
        cached_count = len(final_articles) - newly_summarized

        self.logger.log(
            level="INFO",
            event="summarize_completed",
            session_id=self._session_id or "default",
            intent=Intent.SUMMARIZE.value,
            entity=state.entity,
            meta={
                "total_articles": len(final_articles),
                "total_summarized": total_summarized,
                "newly_summarized": newly_summarized,
                "from_cache": cached_count,
            },
        )

        state.meta["new_articles"] = len(docs_to_summarize) > 0

        return state

    def _n_advisory(self, state: GraphState) -> GraphState:
        if state.intent != Intent.ADVISE or state.meta["needs_clarification"]:
            self.logger.log(
                level="INFO",
                event="advisory_skipped",
                message="Intent not advisory or needs clarification",
                session_id=self._session_id or "default",
                intent=state.intent.value,
                meta={"needs_clarification": state.meta.get("needs_clarification")},
            )
            return state

        summ_list = state.summary if isinstance(state.summary, list) else []
        hnwi_info = self.storage.get_hnwi_info(state.entity)

        self.logger.log(
            level="DEBUG",
            event="advisory_init",
            session_id=self._session_id or "default",
            intent=state.intent.value,
            entity=state.entity,
            meta={
                "summaries_count": len(summ_list),
                "has_hnwi_info": hnwi_info is not None,
            },
        )

        try:
            self.logger.log(
                level="DEBUG",
                event="advisory_start",
                session_id=self._session_id or "default",
                intent=state.intent.value,
                entity=state.entity,
            )
            hitl_details = (self._session_mem or {}).get("hitl_rerun_details")
            state.signals = self.advisory_advise(
                summ_list, hnwi_info, hitl_rerun_details=hitl_details
            )
            if self._session_mem is not None:
                self._session_mem["last_signals"] = state.signals
                self._session_mem["hitl_rerun_details"] = None
            state.insight_id = state.signals["id"]

            self.logger.log(
                level="DEBUG",
                event="advisory_success",
                session_id=self._session_id or "default",
                intent=state.intent.value,
                entity=state.entity,
                meta={
                    "id": state.signals["id"],
                    "raw": state.signals,
                    "type": type(state.signals).__name__,
                },
            )
            # self.storage.save_to_container(
            #     state.signals, "insights", check_duplicate=False
            # )

        except MCPToolError as e:
            state.signals = {
                "hnwi_name": None,
                "articles_considered": [],
                "advice": {},
                "updated_at": datetime.now(timezone.utc).isoformat() + "Z",
            }
            self.logger.log(
                level="ERROR",
                event="advisory_failed",
                session_id=self._session_id or "default",
                intent=state.intent.value,
                entity=state.entity,
                error=str(e),
            )
        return state

    def _n_render(self, state: GraphState) -> GraphState:
        self.logger.log(
            level="DEBUG",
            event="render_start",
            session_id=self._session_id or "default",
            intent=state.intent.value,
            entity=state.entity,
        )

        # --- Smalltalk render path ---
        if state.intent == Intent.SMALL_TALK:
            try:
                smalltalk_system = (
                    prompt_template.get("smalltalk_sys_prompt")
                    or "You are a friendly assistant."
                )
                if self.llm and hasattr(self.llm, "chat_text"):
                    reply = self.llm.chat_text(smalltalk_system, state.text)
                else:
                    # Fallback string from prompts.yaml
                    reply = (
                        prompt_template.get("smalltalk_fallback_text")
                        or "Hi there! How can I help with news, financials, or advice today?"
                    )
            except Exception as e:
                self.logger.log(
                    level="WARNING",
                    event="render_smalltalk_failed",
                    message=f"Smalltalk LLM failed: {e}",
                    session_id=self._session_id or "default",
                    intent=state.intent.value,
                    entity=state.entity,
                    error=str(e),
                    exc_info=True,
                )
                reply = (
                    prompt_template.get("smalltalk_fallback_text")
                    or "Hi there! How can I help with news, financials, or advice today?"
                )

            state.rendered = reply
            self.logger.log(
                level="INFO",
                event="render_smalltalk_completed",
                session_id=self._session_id or "default",
                intent=state.intent.value,
                entity=state.entity,
                meta={
                    "bullets_count": 0,
                    "citations_count": 0,
                    "text_len": len(state.rendered or ""),
                },
            )
            return state

        bullets, citations = [], []

        if isinstance(state.summary, list):
            for a in state.summary:
                s = a.get("summary", {})
                if s:
                    bullets.append(s.get("summary_text", ""))
                    citations.append(
                        {
                            "title": a.get("title", "Source"),
                            "url": a.get("url"),
                            "publishedAt": a.get("publish_date"),
                        }
                    )
        elif isinstance(state.summary, dict):
            bullets = state.summary.get("bullets", [])
            citations = state.summary.get("citations", [])

        fin_info: Dict[str, Any] = {}
        if state.intent == Intent.FINANCIAL_LOOKUP:
            if (
                isinstance(state.docs, list)
                and state.docs
                and isinstance(state.docs[0], dict)
            ):
                d0 = state.docs[0]
                if isinstance(d0.get("results"), list) and d0["results"]:
                    fin_info = d0["results"][0]
                elif isinstance(d0.get("data"), dict):
                    fin_info = d0
                else:
                    fin_info = d0

        result = {
            "intent": state.intent,
            "entity": state.entity,
            "since_days": state.since_days,
            "bullets": bullets,
            "citations": citations,
            "signals": state.signals,
            "confidence": None,
            "fin_info": fin_info,
            "hitl_decision": state.hitl_decision,
        }

        state.rendered = render_chat(result)
        self.logger.log(
            level="INFO",
            event="render_completed",
            session_id=self._session_id or "default",
            intent=state.intent.value,
            entity=state.entity,
            meta={
                "bullets_count": len(bullets),
                "citations_count": len(citations),
                "fin_info": fin_info if fin_info else {},
                "text_length": len(state.rendered)
                if isinstance(state.rendered, str)
                else -1,
            },
        )
        return state

    def _n_hitl(self, state: GraphState) -> GraphState:
        """
        If user supplied HITL inputs (decision/patch), apply them to the current advisory
        signals and persist an 'insight' record (mock-friendly via StorageMCP).
        No defaults; does nothing unless HITL fields are present.
        """
        if not state.signals and self._session_mem.get("last_signals"):
            state.signals = self._session_mem["last_signals"]
        # Only run HITL if there is intent context and something to act on
        if not (
            state.intent == Intent.HITL and (state.hitl_decision or state.hitl_patch)
        ):
            self.logger.log(
                level="DEBUG",
                event="hitl_skipped",
                message="no decision/patch provided",
                session_id=self._session_id or "default",
                intent=state.intent.value,
                entity=state.entity,
            )
            return state

        self.logger.log(
            level="DEBUG",
            event="hitl_start",
            session_id=self._session_id or "default",
            intent=state.intent.value,
            entity=state.entity,
            meta={
                "decision": state.hitl_decision,
                "has_patch": state.hitl_patch is not None,
                "insight_id": state.insight_id,
            },
        )

        if state.hitl_decision == HitlDecision.APPROVE:
            self.logger.log(
                level="DEBUG",
                event="hitl_advice_approved",
                session_id=self._session_id or "default",
                intent=state.intent.value,
                entity=state.entity,
                meta={"advice_saved": state.signals, "container": "insights"},
            )
            self._session_mem["hitl_rerun_details"] = ""
            self._session_mem["hitl_rerun_reason"] = HitlRerunReason.NIL
            self.storage.save_to_container(
                state.signals, "insights", check_duplicate=False
            )
        elif state.hitl_decision == HitlDecision.RERUN:
            # Determine the source payload to patch (prefer advisory signals.advice if present)
            advice = {}
            self.logger.log(
                level="DEBUG",
                event="hitl_rerun_requested",
                session_id=self._session_id or "default",
                intent=state.intent,
                entity=state.entity,
                meta={"advice_to_change": state.signals},
            )
            if isinstance(state.signals, dict):
                advice = (
                    state.signals.get("advice", {})
                    if isinstance(state.signals.get("advice"), dict)
                    else state.signals
                )

            # Apply shallow patch if provided
            patched = (
                self._apply_patch(advice, state.hitl_patch)
                if state.hitl_patch
                else advice
            )

            # Update in-memory signals (non-destructive)
            if isinstance(state.signals, dict):
                if "advice" in state.signals and isinstance(
                    state.signals["advice"], dict
                ):
                    state.signals["advice"] = patched
                else:
                    state.signals = patched

                self.logger.log(
                    level="INFO",
                    event="hitl_rerun_applied",
                    session_id=self._session_id or "default",
                    intent=state.intent,
                    entity=state.entity,
                    meta={"decision": state.hitl_decision.value},
                )

        return state

    def welcome(self, session_id: str = "default") -> Dict[str, Any]:
        # initialize an empty session if not present
        mem = self.sessions.get(session_id) or {}
        self.sessions.set(session_id, mem, ttl_seconds=self._ttl)

        text = render_welcome(self.cfg)
        return {
            "text": text,
            "meta": {"intent": "admin", "session_id": session_id, "greeting": True},
        }

    def _build_graph(self):
        g = StateGraph(GraphState)
        g.add_node("route", self._n_route)
        g.add_node("clarify_entity", self._n_clarify_entity)
        g.add_node("retrieve", self._n_retrieve)
        g.add_node("summarize", self._n_summarize)
        g.add_node("advisory", self._n_advisory)
        g.add_node("hitl", self._n_hitl)
        g.add_node("render", self._n_render)

        g.add_edge("route", "clarify_entity")
        g.add_edge("clarify_entity", "retrieve")
        g.add_edge("retrieve", "summarize")
        g.add_edge("summarize", "advisory")
        g.add_edge("advisory", "hitl")
        g.add_edge("hitl", "render")
        g.set_entry_point("route")
        g.set_finish_point("render")
        return g.compile()

    def start(self):
        self.registry.start_all()

    def stop(self):
        # Flush log queue to Azure log container
        LoggerMCP.stop()
        self.registry.stop_all()

    def invoke(self, text: str, session_id: str = "default") -> Dict[str, Any]:
        self._session_id = session_id
        self._session_mem = self.sessions.get(session_id)  # should be {} if missing

        if not text or not text.strip():
            return self.welcome(session_id=session_id)

        state = GraphState(text=text)
        out_raw = self.app.invoke(state)  # may be a dict or a GraphState
        out = _state_to_dict(out_raw)  # <-- normalize

        # Pull fields from normalized dict
        entity = out.get("entity")
        since_days = out.get("since_days", 7)
        docs_count = (
            len(out.get("docs", [])) if isinstance(out.get("docs", []), list) else 0
        )
        summary = out.get("summary", {})
        signals = out.get("signals", {})
        rendered = out.get("rendered")
        intent = out.get("intent", "")
        meta = out.get("meta", {}) or {}

        # Update and persist session memory
        if entity:
            self._session_mem["entity"] = entity
        # Track last intent/entity for follow-up turns
        self._session_mem["last_intent"] = intent
        self._session_mem["last_entity"] = entity
        self._session_mem["last_time_window"] = since_days
        self.sessions.set(session_id, self._session_mem, ttl_seconds=self._ttl)

        # If a node didn’t set `rendered`, render here from summary
        if not rendered:
            bullets = summary.get("bullets", [])
            citations = summary.get("citations", [])
            rendered = {
                "entity": entity,
                "since_days": since_days,
                "bullets": bullets,
                "citations": citations,
                "signals": signals,
                "confidence": summary.get("confidence"),
            }

        return {
            "text": rendered,
            "meta": {
                "intent": intent,
                "entity": entity,
                "since_days": since_days,
                "docs": docs_count,
                "has_summary": bool(summary),
                "signals": signals,
                "needs_clarification": meta.get("needs_clarification", False),
                "used_memory_entity": meta.get("used_memory_entity", False),
                "session_id": session_id,
                "new_articles": meta.get("new_articles", False),
            },
        }

        # This is only for evaluation purposes

    def route_only(
        self,
        text: str,
        session_id: str = "demo",
        use_llm: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Run intent routing only. No retrieval, summarization, or advisory.
        Returns a dict with intent, slots, and needs_clarification exactly
        as your router would emit (including follow-up HITL guardrail).
        """
        self._session_id = session_id
        # load existing session memory (for follow-ups)
        self._session_mem = self.sessions.get(session_id) or {}

        # Choose router
        routed = None
        router_allows_llm = self.cfg.get("routing", {}).get("use_llm", True)
        use_llm_effective = router_allows_llm if use_llm is None else bool(use_llm)

        if use_llm_effective and self.llm:
            try:
                routed = llm_route(
                    self.llm,
                    text,
                    prev_intent=(self._session_mem or {}).get("last_intent"),
                    prev_entity=(self._session_mem or {}).get("last_entity"),
                )
            except LLMError:
                routed = None

        if not routed:
            routed = route_intent_regex(text, self.routes_cfg)

        self.logger.log(
            level="INFO",
            event="route_only_completed",
            session_id=self._session_id or "default",
            intent=routed.get("intent"),
            meta={"output": routed},
        )

        # ---- Normalize slots to the expected schema
        slots = dict(routed.get("slots") or {})
        slots.setdefault("entity", "")
        slots.setdefault("symbol", "")
        tw = dict(slots.get("time_window") or {})
        tw.setdefault("since_days", self.cfg["defaults"]["time_window_days"])
        slots["time_window"] = tw
        hitl = dict(slots.get("hitl") or {})
        hitl.setdefault("decision", "")
        hitl.setdefault("patch", "")
        hitl.setdefault("insight_id", "")
        slots["hitl"] = hitl

        # Update memory with just what routing would store
        intent = routed.get("intent") or ""
        entity = slots.get("entity") or ""

        # only persist entity if non-empty
        if entity:
            self._session_mem["entity"] = entity
        self._session_mem["last_intent"] = intent
        self._session_mem["last_entity"] = entity or self._session_mem.get(
            "last_entity"
        )

        self.sessions.set(session_id, self._session_mem, ttl_seconds=self._ttl)

        return {
            "intent": intent,
            "slots": slots,
            "needs_clarification": bool(routed.get("needs_clarification", False)),
        }

    def route_only_batch(
        self,
        prompts: List[str],
        session_id: str = "eval",
        use_llm: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Batch router: returns [{prompt, intent, slots, needs_clarification}]
        Uses one shared session_id to allow follow-up guardrails to trigger
        (good for testing HITL follow-up detection). For independent prompts,
        pass unique session_ids per prompt.
        """
        results: List[Dict[str, Any]] = []
        for p in prompts:
            r = self.route_only(p, session_id=session_id, use_llm=use_llm)
            results.append(
                {
                    "prompt": p,
                    "intent": r["intent"],
                    "slots": r["slots"],
                    "needs_clarification": r["needs_clarification"],
                }
            )
        return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcp", default=get_config_path("mcp_servers.yaml"))
    ap.add_argument("--orch", default=get_config_path("orchestrator.yaml"))
    ap.add_argument("--routes", default=get_config_path("routes.yaml"))
    ap.add_argument("--llm", default=get_config_path("llm.yaml"))
    ap.add_argument("--prompt", default="recent news about Elon Musk?")
    ap.add_argument("--session", default="demo")
    ap.add_argument("--render", choices=["chat", "json"], default="chat")
    args = ap.parse_args()

    mcp_cfg = load_yaml(args.mcp)
    orch_cfg = load_yaml(args.orch)
    routes_cfg = load_yaml(args.routes)
    llm_cfg = load_yaml(args.llm)

    app = Orchestrator(mcp_cfg, orch_cfg, routes_cfg, llm_cfg)
    try:
        app.start()
        result = app.invoke(args.prompt, session_id=args.session)
        print(result["text"] if args.render == "chat" else json.dumps(result, indent=2))
    finally:
        app.stop()


if __name__ == "__main__":
    sys.exit(main())
