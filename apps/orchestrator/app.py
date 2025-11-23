import argparse
import json
import logging
import os
from typing import List, Dict, Any
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Optional, Union
from datetime import datetime, timezone
import re
import copy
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
from apps.common.enums import HitlDecision, Intent, HitlRerunReason, Node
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
    clarification: Optional[str] = None,
    multi_entities: Optional[str] = None,
) -> dict:
    # ctx = f"Previous intent={prev_intent or ''}; previous entity={prev_entity or ''}; previous time window={time_window or {}}."
    system_prompt = INTENT_SYSTEM.format(
        prev_intent=prev_intent or "",
        clarification=clarification or "",
        multi_entities=multi_entities or "",
        time_window=time_window or "",
        prev_entity=prev_entity or "",
    )
    return llm.chat_json(system_prompt, f"{user_text}")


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
    rendered: Optional[Union[str, Dict[str, Any]]] = None
    hitl_decision: Optional[HitlDecision] = (
        HitlDecision.NIL
    )  # HitlDecision.APPROVE/REJECT/RERUN/NIL
    hitl_rerun_reason: Optional[HitlRerunReason] = (
        HitlRerunReason.NIL
    )  # reason for rerun
    hitl_patch: Optional[Union[str, Dict[str, Any]]] = None  # JSON string or dict
    insight_id: Optional[str] = None


def _needs_clarification(state: GraphState) -> bool:
    return bool(state.meta.get("needs_clarification"))


def clean_source(src):
    """Normalize each source entry to a printable string."""
    # src_string = ""
    # if isinstance(src, list):
    #     for s in src:
    #         src_string += " - " + str(s) + "\n"
    return re.sub(r"\[|\]", "", src)


def parse_advice(
    full_advice: dict, verbose: bool = True, entity_idx: int = -1
) -> dict[str, Any]:
    """Parse advice data into a structured JSON format.

    Args:
        full_advice: Dictionary containing the advice data
        verbose: If True, includes additional details like justifications and sources
        entity_idx: Optional index of the entity in a list

    Returns:
        dict: Structured JSON containing the parsed advice data
    """
    result: dict[str, Any] = {}
    entity_name = full_advice.get("hnwi_name", "")
    advice_info = full_advice.get("advice", {})

    if entity_idx != -1:
        result["entity_index"] = entity_idx
    if entity_name:
        result["entity_name"] = entity_name.title()

    advice_data: dict[str, dict[str, Any]] = {}
    for header_class, header_info in advice_info.items():
        if not hasattr(header_info, "items"):
            continue

        header_name = header_class.replace("_", " ").title()
        section_data: dict[str, Any] = {}

        for subkey, subdata in header_info.items():
            display_key = subkey.replace("_", " ").title()

            # Handle different types of subdata
            if isinstance(subdata, dict):
                if "value" in subdata:
                    item = {"value": subdata["value"]}
                    if verbose and "sources" in subdata:
                        item["sources"] = subdata["sources"]
                    section_data[display_key] = item
                elif "rating" in subdata:
                    item = {"rating": subdata["rating"]}
                    if verbose and "justification" in subdata:
                        item["justification"] = subdata["justification"]
                    section_data[display_key] = item
            elif isinstance(subdata, list):
                section_data[display_key] = subdata
            else:
                section_data[display_key] = subdata

        if section_data:  # Only add non-empty sections
            advice_data[header_name] = section_data

    result["advice"] = advice_data
    return result


def render_chat(result: dict, storage=None) -> Union[dict[str, Any], str]:
    intent = result.get("intent", Intent.NIL)
    entity = result.get("entity") or "the subject"
    signals = result.get("signals", {})
    confidence = result.get("confidence", None)
    since_days = result.get("since_days", 7)
    all_advice = result.get("all_advice", [])

    response = {
        "intent": intent.value if hasattr(intent, "value") else str(intent),
        "entity": entity,
        "since_days": since_days,
        "articles": [],
        "meta": {
            "confidence": confidence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    }

    if intent == Intent.NEWS_LOOKUP:
        if storage and entity != "the subject":
            try:
                result = storage.get_recent_articles(
                    person=entity, recent_days=since_days, last_scrape_hours=24
                )

                # Check if we got the new format (dictionary with items)
                if isinstance(result, dict) and "items" in result:
                    articles = result["items"]
                    are_recent = result.get("are_recent", True)
                    response["meta"]["are_articles_recent"] = are_recent

                    if not are_recent and articles:
                        response["meta"]["message"] = (
                            f"No recent news found for {entity} in the last {since_days} days. "
                            "Showing older articles instead."
                        )
                else:
                    # Fallback for old format (just a list)
                    articles = result or []
                    response["meta"]["are_articles_recent"] = bool(articles)

                if articles:
                    response["articles"] = [
                        {
                            "title": article.get("title", ""),
                            "summary": article.get("summary", ""),
                            "url": article.get("url", ""),
                            "publish_date": article.get("publish_date", ""),
                            "source": article.get("source", ""),
                            "similar_articles": article.get("similar_articles", ""),
                            "fact_check": article.get("fact_check", ""),
                            "is_recent": article.get("is_recent", True),
                        }
                        for article in articles
                    ]
                    response["meta"]["data_source"] = "mcp_storage"
                else:
                    # No articles found at all
                    response["articles"] = []
                    response["meta"]["data_source"] = "mcp_storage"
                    response["meta"]["are_articles_recent"] = False
                    response["message"] = f"No news found for {entity}."

                return response

            except Exception as e:
                logging.error(f"Error in NEWS_LOOKUP: {str(e)}")
                response["message"] = "An error occurred while fetching news."
                return response

            except Exception as e:
                logging.error(f"Error fetching articles: {str(e)}")
                response["articles"] = []
                response["meta"]["error"] = str(e)
                response["data_source"] = "mcp_storage"
                return response

        # If no data is available
        response["message"] = (
            f"No recent news found for {entity} in the last {since_days} days."
        )
        return response
    if intent == Intent.FINANCIAL_LOOKUP:
        fin = result.get("fin_info") or {}
        if "data" in fin and isinstance(fin["data"], dict):
            fin = fin["data"]

        # Try to normalize common shapes
        symbol = fin.get("symbol") or result.get("symbol") or "UNKNOWN"
        income = fin.get("income_statement") or {}
        balance = fin.get("balance_sheet") or {}

        # Extract financial data
        fiscal_year = (
            income.get("fiscal_date") or income.get("fiscalDateEnding") or "N/A"
        )
        revenue = income.get("totalRevenue")
        net_income = income.get("netIncome")
        total_assets = balance.get("totalAssets")

        # Prepare response
        response = {
            "intent": "financial_lookup",
            "financial_data": {
                "symbol": symbol,
                "fiscal_year": fiscal_year,
                "financials": {
                    "revenue": revenue,
                    "net_income": net_income,
                    "total_assets": total_assets,
                },
                "formatted": {
                    "revenue": f"${revenue / 1e9:.0f}B"
                    if isinstance(revenue, (int, float))
                    else "N/A",
                    "net_income": f"${net_income / 1e9:.0f}B"
                    if isinstance(net_income, (int, float))
                    else "N/A",
                    "total_assets": f"${total_assets / 1e9:.0f}B"
                    if isinstance(total_assets, (int, float))
                    else "N/A",
                },
                "meta": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "currency": "USD",
                },
            },
        }

        return response

    if intent == Intent.HITL:
        hitl_decision = result.get("hitl_decision", HitlDecision.NIL)
        if hitl_decision == HitlDecision.APPROVE:
            return f"Got it, advice generated for {entity.title()} has been approved and saved for later reference."
        elif hitl_decision == HitlDecision.REJECT:
            return f"Understood, advice for {entity.title()} has been discarded as per your request. Would you like me to try again with different parameters?"
        elif hitl_decision == HitlDecision.RERUN:
            return f"Noted, advice generation for {entity.title()} has been rerun with your updated parameters..."

    lines: list[str] = []
    if intent == Intent.OVERVIEW:
        overview_data: dict[str, Any] = {
            "intent": "overview",
            "entity": entity,
            "advice_list": [],
            "meta": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "count": len(all_advice),
            },
        }

        for i, advice in enumerate(all_advice, start=1):
            overview_data["advice_list"].append(
                parse_advice(advice, verbose=False, entity_idx=i)
            )

        return overview_data

    if not entity or entity == "the subject":
        return "Which person/company do you mean? (e.g., 'recent news about Jensen Huang, last 7 days')"

    # --- Advisory view: focus on interests first, avoid repeating full summary
    if intent == Intent.ADVISE:
        if signals and signals.get("hnwi_name") == entity:
            # Get the structured advice
            advice_json = parse_advice(signals)

            # Build the response as a dictionary
            response = {
                "intent": "advise",
                "entity": entity,
                "since_days": since_days,
                "advice": advice_json,
                "meta": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "message": "Advisory data generated successfully",
                },
            }
            return response
        else:
            return {
                "intent": "advise",
                "entity": entity,
                "message": "No actionable advice from recent coverage.",
                "meta": {"timestamp": datetime.now(timezone.utc).isoformat()},
            }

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
        self._session_id: Optional[str] = "demo"
        self._session_mem: Dict[str, Any] = {}

        self.cfg = orch_cfg
        self.routes_cfg = routes_cfg

        # Initialize fact-checking agent
        self.fact_check_agent = FactCheckAgent()

        # --- Cosmos DB setup ---
        cosmos_url = os.getenv("COSMOS_ENDPOINT", "")
        cosmos_key = os.getenv("COSMOS_KEY", "")
        cosmos_db_name = os.getenv("COSMOSDB_NAME", "")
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

        # LLM router
        self.llm = None
        if self.cfg.get("routing", {}).get("use_llm", True):
            try:
                self.llm = build_llm(llm_cfg)
            except Exception as e:
                self.logger.log(
                    level="WARNING",
                    event="llm_unavailable",
                    message="[Orch-Router] LLM unavailable, fallback to regex",
                    session_id=self._session_id or "demo",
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

        # Build graph
        self.app = self._build_graph()

    # --------------------------
    # MCP wrappers
    # --------------------------
    def retriever_search(
        self, entity: str, since_days: int, limit: Optional[int] = None
    ):
        method = self.cfg["tools"]["retriever"]["news_search"]
        params = {
            "people": entity,
            "source": "all",
            "limit": limit or 3,
            "since_days": since_days,  # NEW: pass timeframe through
            "debug": True,
        }

        result = self.registry.call("retriever", method, params)
        self.logger.log(
            level="INFO",
            event="news_retrieved",
            session_id=self._session_id or "demo",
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
                session_id=self._session_id or "demo",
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
                session_id=self._session_id or "demo",
                intent=Intent.FINANCIAL_LOOKUP.value,
                error=str(e),
            )
            return {"error": str(e), "symbol": symbol.upper()}
        except Exception as e:
            self.logger.log(
                level="ERROR",
                event="financial_retrieval_generic_fail",
                message=f"Error for {symbol.upper()}: {str(e)}",
                session_id=self._session_id or "demo",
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

    # --------------------------
    # Utilities
    # --------------------------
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

    # --------------------------
    # Graph nodes
    # --------------------------
    def _n_route(self, state: GraphState) -> GraphState:
        prev_intent = (self._session_mem or {}).get("last_intent")
        prev_entity = (self._session_mem or {}).get("last_entity")
        time_window = (self._session_mem or {}).get("time_window")
        prev_needs_clarification = (self._session_mem or {}).get("needs_clarification")
        prev_multiple_entities = (self._session_mem or {}).get("multiple_entities")

        routed: Dict[str, Any] = {}

        # Try LLM routing first
        if self.llm:
            try:
                routed = llm_route(
                    self.llm,
                    state.text,
                    prev_intent=prev_intent,
                    prev_entity=prev_entity,
                    time_window=time_window,
                    clarification=prev_needs_clarification,
                    multi_entities=prev_multiple_entities,
                )

                # Normalize into state
                intent_raw = routed.get("intent", Intent.SMALL_TALK.value)
                try:
                    state.intent = Intent(intent_raw)  # type: ignore[arg-type]
                except ValueError:
                    state.intent = Intent.SMALL_TALK

                self.logger.log(
                    level="DEBUG",
                    event="route_prelim_done",
                    message=f"Routed intent: {routed}, prev_intent={prev_intent == Intent.ADVISE}, curr_intent={state.intent == Intent.HITL}",
                    session_id=self._session_id or "demo",
                    user_input=state.text,
                    intent=intent_raw,
                    entity=state.entity,
                )
                if prev_intent == Intent.ADVISE and state.intent == Intent.HITL:
                    self.logger.log(
                        level="DEBUG",
                        event="route_check_potential_hitl",
                        message=f"Routed intent: {routed}",
                        session_id=self._session_id or "demo",
                        user_input=state.text,
                        intent=intent_raw,
                        entity=state.entity,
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
                    session_id=self._session_id or "demo",
                    user_input=state.text,
                    error=str(e),
                )

        slots = routed.get("slots", {}) or {}
        # Entity
        state.entity = (slots.get("entity") or "").strip().lower()

        # HITL slots (if any)
        hitl = slots.get("hitl") if isinstance(slots.get("hitl"), dict) else None
        if hitl:
            try:
                state.hitl_decision = HitlDecision(hitl.get("decision"))  # type: ignore[arg-type]
            except (ValueError, TypeError):
                state.hitl_decision = HitlDecision.NIL
            state.insight_id = hitl.get("insight_id")
            if state.hitl_decision == HitlDecision.RERUN:
                self._session_mem["hitl_rerun_details"] = hitl.get("rerun_details")
                try:
                    self._session_mem["hitl_rerun_reason"] = HitlRerunReason(
                        hitl.get("rerun_reason")
                    )  # type: ignore[arg-type]
                except (ValueError, TypeError):
                    self._session_mem["hitl_rerun_reason"] = HitlRerunReason.NIL
                self.logger.log(
                    level="INFO",
                    event="route_hitl_rerun_details_stored",
                    session_id=self._session_id or "demo",
                    user_input=state.text,
                    intent=intent_raw,
                    entity=state.entity,
                    meta={
                        "hitl_rerun_reason": str(
                            self._session_mem["hitl_rerun_reason"]
                        ),
                        "hitl_rerun_details": self._session_mem["hitl_rerun_details"],
                    },
                )

        self.logger.log(
            level="INFO",
            event="route_hitl_done",
            message=(
                f"Routed intent: {routed} HITL: decision={state.hitl_decision}, "
                f"has_patch={state.hitl_patch is not None}, insight_id={state.insight_id}"
            ),
            session_id=self._session_id or "demo",
            user_input=state.text,
            intent=intent_raw,
            entity=state.entity,
        )

        # Financial symbol (fallback: last token)
        if state.intent == Intent.FINANCIAL_LOOKUP:
            state.symbol = (
                str(slots.get("symbol") or "").strip() or state.text.split()[-1].upper()
            )
            self.logger.log(
                level="DEBUG",
                event="route_symbol_detect",
                message=f"Detected symbol: {state.symbol}",
                session_id=self._session_id or "demo",
                user_input=state.text,
                intent=intent_raw,
                entity=state.entity,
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
                session_id=self._session_id or "demo",
                user_input=state.text,
                intent=intent_raw,
                entity=state.entity,
            )
        else:
            # Do not leak memory entity into smalltalk/admin
            if mem_entity and state.intent not in entity_intents:
                self.logger.log(
                    level="DEBUG",
                    event="route_memory_entity_skipped",
                    message=f"Route: not applying memory entity for intent={state.intent.value}",
                    session_id=self._session_id or "demo",
                    user_input=state.text,
                    intent=intent_raw,
                    entity=state.entity,
                )
            # Ensure the flag isn't left over from a previous turn
            if "used_memory_entity" in state.meta:
                del state.meta["used_memory_entity"]

        self.logger.log(
            level="DEBUG",
            event="routing_complete",
            message=f"Route->State: intent={state.intent.value}, entity='{state.entity}', symbol='{state.symbol}', since_days={state.since_days}, needs_clar={state.meta.get('needs_clarification')}",
            session_id=self._session_id or "demo",
            user_input=state.text,
            intent=intent_raw,
            entity=state.entity,
        )
        return state

    def _n_clarify_entity(self, state: GraphState) -> GraphState:
        # Clarify when needed for entity-based AND symbol-based flows
        if not _needs_clarification(state):
            return state

        if state.intent == Intent.FINANCIAL_LOOKUP and not state.symbol:
            state.rendered = (
                "Which ticker symbol do you mean? (e.g., 'financials for AAPL')"
            )
        else:
            state.rendered = "Which person/company do you mean? (e.g., 'recent news about Elon Musk, last 7 days')"

        self.logger.log(
            level="INFO",
            event="clarification_needed",
            session_id=self._session_id or "demo",
            intent=state.intent.value
            if isinstance(state.intent, Intent)
            else state.intent,
        )
        return state

    def _n_overview(self, state: GraphState) -> GraphState:
        if state.intent != Intent.OVERVIEW:
            self.logger.log(
                level="INFO",
                event="overview_invalid_intent",
                message="completely unintended behaviour",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
            )
        else:
            self.logger.log(
                level="INFO",
                event="overview_init",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
            )
            result = self.storage.get_all_saved_advice(self._session_id)
            self.logger.log(
                level="INFO",
                event="overview_results",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                meta={"result": result},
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
                session_id=self._session_id or "demo",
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
                session_id=self._session_id or "demo",
                intent=state.intent.value,
            )
            # TODO: based on the reason and details, modify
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
                session_id=self._session_id or "demo",
                intent=state.intent.value,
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
                session_id=self._session_id or "demo",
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
                    session_id=self._session_id or "demo",
                    intent=state.intent.value,
                    entity=state.entity,
                    meta={"articles_count": len(recent_articles)},
                )
                return state """

            # 2) Fall back to retriever MCP
            raw_response = self.retriever_search(
                state.entity, state.since_days, limit=None
            )

            self.logger.log(
                level="DEBUG",
                event="retrieved_raw_resp",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={"articles": raw_response},
            )

            if isinstance(raw_response, dict) and "results" in raw_response:
                results = raw_response["results"]
                state.docs = results.get("articles", [])
                profiles = results.get("combined_profiles", [])
                self.logger.log(
                    level="DEBUG",
                    event="retrieved_items",
                    session_id=self._session_id or "demo",
                    intent=state.intent.value,
                    entity=state.entity,
                    meta={"articles": state.docs, "profiles": profiles},
                )

                # Save profiles if present
                if profiles:
                    try:
                        self.storage.save_to_container(profiles, "hnwi")
                        self.logger.log(
                            level="DEBUG",
                            event="retrieve_profiles_saved",
                            session_id=self._session_id or "demo",
                            intent=state.intent.value,
                            entity=state.entity,
                            meta={"saved_count": len(profiles)},
                        )
                    except Exception as e:
                        self.logger.log(
                            level="ERROR",
                            event="retrieve_profile_save_failed",
                            session_id=self._session_id or "demo",
                            intent=state.intent.value,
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
                session_id=self._session_id or "demo",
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
                    session_id=self._session_id or "demo",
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
                        session_id=self._session_id or "demo",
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
                        session_id=self._session_id or "demo",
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
                                session_id=self._session_id or "demo",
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
                                session_id=self._session_id or "demo",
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
                                                        "url": art.get("url"),
                                                    }
                                                    for art in similar_articles
                                                ]
                                    except Exception as search_error:
                                        self.logger.log(
                                            level="WARNING",
                                            event="vector_search_failed",
                                            session_id=self._session_id or "demo",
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
                                session_id=self._session_id or "demo",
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
                                    session_id=self._session_id or "demo",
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
                                    session_id=self._session_id or "demo",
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
                            session_id=self._session_id or "demo",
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
                            session_id=self._session_id or "demo",
                            intent=Intent.SUMMARIZE.value,
                            entity=state.entity,
                            meta={"saved_count": len(newly_valid_articles)},
                        )
                    except Exception as save_error:
                        self.logger.log(
                            level="ERROR",
                            event="articles_save_failed",
                            session_id=self._session_id or "demo",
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
                    session_id=self._session_id or "demo",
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
            session_id=self._session_id or "demo",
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
        if state.intent != Intent.ADVISE or state.meta.get("needs_clarification"):
            self.logger.log(
                level="INFO",
                event="advisory_skipped",
                message="Intent not advisory or needs clarification",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                meta={"needs_clarification": state.meta.get("needs_clarification")},
            )
            return state

        summ_list = state.summary if isinstance(state.summary, list) else []
        hnwi_info = self.storage.get_hnwi_info(state.entity)

        self.logger.log(
            level="DEBUG",
            event="advisory_init",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
            meta={
                "summaries_count": len(summ_list),
                "has_hnwi_info": hnwi_info,
            },
        )

        try:
            self.logger.log(
                level="DEBUG",
                event="advisory_start",
                session_id=self._session_id or "demo",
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
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={
                    "id": state.signals["id"],
                    "raw": state.signals,
                    "type": type(state.signals).__name__,
                },
            )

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
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                error=str(e),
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
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
            )
            return state

        self.logger.log(
            level="DEBUG",
            event="hitl_start",
            session_id=self._session_id or "demo",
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
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={"advice_saved": state.signals, "container": "insights"},
            )
            self._session_mem["hitl_rerun_details"] = ""
            self._session_mem["hitl_rerun_reason"] = HitlRerunReason.NIL
            recorded_signals = copy.deepcopy(state.signals)
            recorded_signals["session_id"] = self._session_id
            self.storage.save_to_container(
                recorded_signals, "insights", check_duplicate=False
            )
        elif state.hitl_decision == HitlDecision.RERUN:
            # Determine the source payload to patch (prefer advisory signals.advice if present)
            advice = {}
            self.logger.log(
                level="DEBUG",
                event="hitl_rerun_requested",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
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
                    session_id=self._session_id or "demo",
                    intent=state.intent.value,
                    entity=state.entity,
                    meta={"decision": state.hitl_decision.value},
                )

        return state

    def _n_render(self, state: GraphState) -> GraphState:
        self.logger.log(
            level="DEBUG",
            event="render_start",
            session_id=self._session_id or "demo",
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
                    session_id=self._session_id or "demo",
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
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={
                    "bullets_count": 0,
                    "citations_count": 0,
                    "text_len": len(state.rendered or ""),
                },
            )
            return state

        # Build bullets/citations from summaries
        bullets, citations = [], []
        if isinstance(state.summary, list):
            for a in state.summary:
                s = a.get("summary", {})
                if isinstance(s, dict):
                    bullets.append(s.get("summary_text", ""))
                elif isinstance(s, str):
                    bullets.append(s)
                citations.append(
                    {
                        "title": a.get("title", "Source"),
                        "url": a.get("url"),
                        "publishedAt": a.get("publish_date") or a.get("publishedAt"),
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

        all_advice = []
        if state.intent == Intent.OVERVIEW:
            all_advice = self.storage.get_all_saved_advice(self._session_id)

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
            "all_advice": all_advice,
        }

        self.logger.log(
            level="INFO",
            event="render_input",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
            meta={
                "result": result,
            },
        )
        state.rendered = render_chat(result, self.storage)
        self.logger.log(
            level="INFO",
            event="render_completed",
            session_id=self._session_id or "demo",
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

    def _decide_pathing(self, state: GraphState) -> str:
        if state.intent == Intent.OVERVIEW:
            return "overview"
        elif state.intent == Intent.HITL:
            return "hitl"
        elif state.intent in {
            Intent.NEWS_LOOKUP,
            Intent.FINANCIAL_LOOKUP,
            Intent.ADVISE,
            Intent.SUMMARIZE,
        } and state.meta.get("needs_clarification"):
            return "clarify_entity"

        return "normal_route"

    def _decide_hitl(self, state: GraphState) -> str:
        return "render"

    def _terminate_at_retrieve(self, state: GraphState) -> bool:
        self.logger.log(
            level="DEBUG",
            event="router_decide_retrieve_term",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
        )
        return True if state.intent == Intent.FINANCIAL_LOOKUP else False

    def _terminate_at_summarize(self, state: GraphState) -> bool:
        return True if state.intent in {Intent.NEWS_LOOKUP, Intent.SUMMARIZE} else False

    # --------------------------
    # Public API
    # --------------------------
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
        g.add_node(Node.ROUTE.value, self._n_route)
        g.add_node(Node.CLARIFY.value, self._n_clarify_entity)
        g.add_node(Node.OVERVIEW.value, self._n_overview)
        g.add_node(Node.RETRIEVE.value, self._n_retrieve)
        g.add_node(Node.SUMMARIZE.value, self._n_summarize)
        g.add_node(Node.ADVISORY.value, self._n_advisory)
        g.add_node(Node.HITL.value, self._n_hitl)
        g.add_node(Node.RENDER.value, self._n_render)

        g.set_entry_point(Node.ROUTE.value)
        g.set_finish_point(Node.RENDER.value)
        g.add_conditional_edges(
            Node.ROUTE.value,
            self._decide_pathing,
            {
                "normal_route": Node.RETRIEVE.value,
                "advise_source_go_ahead": Node.ADVISORY.value,
                "clarify_entity": Node.CLARIFY.value,
                "overview": Node.OVERVIEW.value,
                "hitl": Node.HITL.value,
            },
        )
        g.add_edge(Node.OVERVIEW.value, Node.RENDER.value)
        g.add_conditional_edges(
            Node.RETRIEVE.value,  # current node
            self._terminate_at_retrieve,  # routing function
            {True: Node.RENDER.value, False: Node.SUMMARIZE.value},
        )
        g.add_conditional_edges(
            Node.SUMMARIZE.value,  # current node
            self._terminate_at_summarize,  # routing function
            {True: Node.RENDER.value, False: Node.ADVISORY.value},
        )
        g.add_edge(Node.ADVISORY.value, Node.HITL.value)
        g.add_conditional_edges(
            Node.HITL.value,
            self._decide_hitl,
            {
                "rerun_retriever": Node.RETRIEVE.value,
                "rerun_summarizer": Node.SUMMARIZE.value,
                "rerun_advisory": Node.ADVISORY.value,
                "render": Node.RENDER.value,
            },
        )

        return g.compile()

    def start(self):
        self.registry.start_all()

    def stop(self):
        # Flush log queue to Azure log container
        LoggerMCP.stop()
        self.registry.stop_all()

    def invoke(self, text: str, session_id: str = "default") -> Dict[str, Any]:
        self._session_id = session_id
        self._session_mem = self.sessions.get(session_id) or {}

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

        self.logger.log(
            level="DEBUG",
            event="session_mem_before",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
            meta={"sm": self._session_mem},
        )
        # Track last intent/entity for follow-up turns
        self._session_mem["last_intent"] = intent.value
        self._session_mem["last_entity"] = entity
        self._session_mem["last_time_window"] = since_days
        if signals:
            self._session_mem["last_signals"] = signals
        self.logger.log(
            level="DEBUG",
            event="session_mem_after",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
            meta={"sm": self._session_mem},
        )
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

    # ---- Eval helpers ----
    # def route_only(
    #     self,
    #     text: str,
    #     session_id: str = "demo",
    #     use_llm: Optional[bool] = None,
    # ) -> Dict[str, Any]:
    #     """
    #     Run intent routing only. No retrieval, summarization, or advisory.
    #     Returns a dict with intent, slots, and needs_clarification exactly
    #     as your router would emit (including follow-up HITL guardrail).
    #     """
    #     self._session_id = session_id
    #     # load existing session memory (for follow-ups)
    #     self._session_mem = self.sessions.get(session_id) or {}

    #     # Choose router
    #     routed = None
    #     router_allows_llm = self.cfg.get("routing", {}).get("use_llm", True)
    #     use_llm_effective = router_allows_llm if use_llm is None else bool(use_llm)

    #     if use_llm_effective and self.llm:
    #         try:
    #             routed = llm_route(
    #                 self.llm,
    #                 text,
    #                 prev_intent=(self._session_mem or {}).get("last_intent"),
    #                 prev_entity=(self._session_mem or {}).get("last_entity"),
    #             )
    #         except LLMError:
    #             routed = None

    #     self.logger.log(
    #         level="INFO",
    #         event="route_only_completed",
    #         session_id=self._session_id or "demo",
    #         intent=routed.get("intent", Intent.NIL.value),
    #         meta={"output": routed},
    #     )

    #     # ---- Normalize slots to the expected schema
    #     slots = dict(routed.get("slots") or {})
    #     slots.setdefault("entity", "")
    #     slots.setdefault("symbol", "")
    #     tw = dict(slots.get("time_window") or {})
    #     tw.setdefault("since_days", self.cfg["defaults"]["time_window_days"])
    #     slots["time_window"] = tw
    #     hitl = dict(slots.get("hitl") or {})
    #     hitl.setdefault("decision", "")
    #     hitl.setdefault("patch", "")
    #     hitl.setdefault("insight_id", "")
    #     slots["hitl"] = hitl

    #     # Update memory with just what routing would store
    #     intent = routed.get("intent") or ""
    #     entity = slots.get("entity") or ""

    #     # only persist entity if non-empty
    #     if entity:
    #         self._session_mem["entity"] = entity
    #     self._session_mem["last_intent"] = intent.value
    #     self._session_mem["last_entity"] = entity or self._session_mem.get(
    #         "last_entity"
    #     )

    #     self.sessions.set(session_id, self._session_mem, ttl_seconds=self._ttl)

    #     return {
    #         "intent": intent,
    #         "slots": slots,
    #         "needs_clarification": bool(routed.get("needs_clarification", False)),
    #     }

    # def route_only_batch(
    #     self,
    #     prompts: List[str],
    #     session_id: str = "eval",
    #     use_llm: Optional[bool] = None,
    # ) -> List[Dict[str, Any]]:
    #     """
    #     Batch router: returns [{prompt, intent, slots, needs_clarification}]
    #     Uses one shared session_id to allow follow-up guardrails to trigger
    #     (good for testing HITL follow-up detection). For independent prompts,
    #     pass unique session_ids per prompt.
    #     """
    #     results: List[Dict[str, Any]] = []
    #     for p in prompts:
    #         r = self.route_only(p, session_id=session_id, use_llm=use_llm)
    #         results.append(
    #             {
    #                 "prompt": p,
    #                 "intent": r["intent"],
    #                 "slots": r["slots"],
    #                 "needs_clarification": r["needs_clarification"],
    #             }
    #         )
    #     return results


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
