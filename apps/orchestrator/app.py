import argparse
import json
import logging
import os
from typing import List, Dict, Any
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Optional, Union
from datetime import datetime, timezone, timedelta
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
from apps.common.yaml_config import prompt_cfg, mcp_cfg, orch_cfg, routes_cfg, llm_cfg
from apps.common.log_tools import truncate_log_payload
import pathlib

ensure_apps_in_path()
env_path = pathlib.Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


orchestrator_sys_prompt = prompt_cfg["orchestrator_sys_prompt"]
INTENT_SYSTEM = orchestrator_sys_prompt
HITL_SYSTEM = prompt_cfg["hitl_sys_prompt"]


def llm_route(llm, user_text: str, prev_context: Dict[str, Any]) -> dict:
    # Safely replace just the exact placeholder string
    context_str = str(prev_context) if prev_context else ""
    system_prompt = INTENT_SYSTEM.replace("{prev_context}", context_str)
    
    return llm.chat_json(system_prompt, f"{user_text}")


def llm_hitl(llm, hitl_instructions: str, previous_advice: Dict[str, Any]) -> dict:
    # I need:
    # - Old advice
    # - User specification

    return llm.chat_json(
        HITL_SYSTEM,
        f"User instruction: {hitl_instructions}, advice to improve on: {previous_advice}",
    )


def find_target_advice(advice_list, advice_id):
    matches = [sig for sig in advice_list if sig.get("id", "") == advice_id]
    return matches[0] if len(matches) == 1 else None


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
    summary: List[Dict[str, Any]] = field(default_factory=list)
    unsaved_signals: List[Dict[str, Any]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    rendered: Optional[Union[str, Dict[str, Any]]] = None
    hitl_decision: Optional[HitlDecision] = (
        HitlDecision.NIL
    )  # HitlDecision.SAVE/EDIT/NIL
    hitl_rerun_reason: Optional[HitlRerunReason] = (
        HitlRerunReason.NIL
    )  # HitlDecision.SUMMARIZER/ADVISORY_PHRASING/NIL
    hitl_rerun_details: str = ""
    target_insight_id: str = ""


def _needs_clarification(state: GraphState) -> bool:
    return bool(state.meta.get("needs_clarification"))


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

    result["id"] = full_advice.get("id", "")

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
    needs_clarification = result.get("needs_clarification", True)
    symbol = result.get("symbol", "")
    entity = result.get("entity", "")
    signals_list = result.get("unsaved_signals", [])
    target_insight_id = result.get("target_insight_id")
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
    if needs_clarification:
        if intent == Intent.FINANCIAL_LOOKUP and not symbol:
            return "Which ticker symbol do you mean? (e.g., 'financials for AAPL')"
        else:
            return "Which person/company do you mean? (e.g., 'recent news about Elon Musk, last 7 days')"

    if intent == Intent.NEWS_LOOKUP:
        if storage and entity != "the subject":
            try:
                result = storage.get_recent_articles(
                    person=entity, recent_days=since_days, last_scrape_hours=24
                )

                # article recentness check
                are_recent = True

                # Check if we got the new format (dictionary with items)
                if isinstance(result, dict) and "items" in result:
                    articles = result["items"]
                    cutoff_date = datetime.now(timezone.utc) - timedelta(days=7)
                    for a in articles:
                        pub_date_str = a.get("publish_date")
    
                        if pub_date_str:
                            try:
                                # Parse the string into a datetime object
                                pub_date = datetime.fromisoformat(pub_date_str)
                                
                                # Ensure the parsed date is timezone-aware before comparing
                                if pub_date.tzinfo is None:
                                    pub_date = pub_date.replace(tzinfo=timezone.utc)
                                    
                                # 3. If even ONE article is older than the cutoff, flip the flag and break
                                if pub_date < cutoff_date:
                                    are_recent = False
                                    break
                                    
                            except (ValueError, TypeError):
                                # If the date string is malformed or missing, just skip it 
                                # (or set are_recent = False depending on how strict you want to be)
                                are_recent = False
                                continue

                    response["meta"]["are_articles_recent"] = are_recent
                    if not are_recent and articles:
                        response["meta"]["message"] = (
                            f"No recent news found for {entity} in the last {since_days} days. "
                            "Showing older articles instead."
                        )
                else:
                    # Fallback for old format (just a list)
                    articles = result or []
                    response["meta"]["are_articles_recent"] = False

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
                print(f"Error in NEWS_LOOKUP: {str(e)}")
                response["message"] = "An error occurred while fetching news."
                return response

            except Exception as e:
                print(f"Error fetching articles: {str(e)}")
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
        if hitl_decision == HitlDecision.SAVE:
            return f"Got it, advice generated for {entity.title()} has been saved for later reference."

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
    if intent == Intent.ADVISE or hitl_decision == HitlDecision.RERUN:
        # if hitl_decision == HitlDecision.RERUN:
        #     f"Noted, advice generation for {entity.title()} has been rerun with your updated parameters..."
        if signals_list:
            target_advice = find_target_advice(signals_list, target_insight_id)
            if target_advice:
                # Get the structured advice
                advice_json = parse_advice(target_advice)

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

    if not lines:
        return "No output has been generated, possibly due to agent failure(s)/invalid intent. Try another query."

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
            if not s.get("enabled", False):
                continue
            if s.get("transport") == "http":
                # Create HTTP client
                env_url = os.getenv(f"MCP_{name.upper()}_URL")
                url = env_url if env_url else s.get("url")
                if url:
                    self.registry.register_http(name, url)

            elif s.get("transport") == "stdio":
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
        self,
        entity: str,
        since_days: int,
        hitl_search_terms: str = "",
        limit: Optional[int] = None,
    ):
        method = self.cfg["tools"]["retriever"]["news_search"]
        params = {
            "people": entity,
            "source": "all",
            "limit": limit or 3,
            "hitl_search_terms": hitl_search_terms,
            "since_days": since_days,  # NEW: pass timeframe through
            "debug": True,
        }

        timeout = mcp_cfg["servers"]["retriever"]["timeout_sec"]

        result = self.registry.call("retriever", method, params, timeout=timeout)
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
            timeout = mcp_cfg["servers"]["retriever"]["timeout_sec"]
            result = self.registry.call("retriever", method, params, timeout=timeout)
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

    def summarizer_summarize(
        self, docs: List[Dict[str, Any]], hitl_instructions: str, max_bullets: int
    ):
        timeout = mcp_cfg["servers"]["summarizer"]["timeout_sec"]
        method = self.cfg["tools"]["summarizer"]["summarize"]
        return self.registry.call(
            "summarizer",
            method,
            {
                "docs": docs,
                "hitl_instructions": hitl_instructions,
                "max_bullets": max_bullets,
            },
            timeout=timeout,
        )

    def advisory_advise(
        self,
        summary: list[dict[str, Any]],
        hnwi_info: dict[str, Any],
        hitl_rerun_details: Optional[str] = None,
    ):
        """Call advisory MCP to generate advice based on the summary and HNWI profile."""
        method = self.cfg["tools"]["advisory"]["advise"]
        timeout = mcp_cfg["servers"]["advisory"]["timeout_sec"]
        return self.registry.call(
            "advisory",
            method,
            {
                "summary": summary,
                "hnwi_info": hnwi_info,
                "hitl_rerun_details": hitl_rerun_details,
            },
            timeout=timeout,
        )

    # --------------------------
    # Graph nodes
    # --------------------------
    def _n_route(self, state: GraphState) -> GraphState:
        previous_context: Dict[str, Any] = {}
        previous_ctx_keys = [
            # "last_intent",
            "last_entity",
            "time_window",
            "needs_clarification",
            "multiple_entities",
        ]
        if self._session_mem:
            for key in previous_ctx_keys:
                previous_context[key] = self._session_mem.get(key, "")

        # dont need to store previous intent, retrieve the target advice according to id
        # prev_intent = previous_context.get("last_intent", "")
        # prev_entity = previous_context.get("last_entity", "")
        # time_window = previous_context.get("time_window", "")

        routed: Dict[str, Any] = {}
        intent_raw: str = state.intent.value

        # Try LLM routing first
        if self.llm:
            try:
                if state.intent == Intent.NIL:
                    routed = llm_route(self.llm, state.text, prev_context=previous_context)

                    _intent_raw = routed.get("intent", Intent.SMALL_TALK.value)
                    intent_raw = _intent_raw
                    try:
                        state.intent = Intent(intent_raw)  # type: ignore[arg-type]
                    except ValueError:
                        state.intent = Intent.SMALL_TALK

                elif state.intent == Intent.HITL:
                    if state.hitl_decision == HitlDecision.RERUN:
                        intent_raw = routed.get("intent", Intent.SMALL_TALK.value)
                        self.logger.log(
                            level="DEBUG",
                            event="route_refine_hitl_reason",
                            message=f"Routed intent: {routed}",
                            session_id=self._session_id or "demo",
                            user_input=state.text,
                            intent=intent_raw,
                            entity=state.entity,
                        )
                        routed = llm_hitl(
                            self.llm,
                            hitl_instructions=state.hitl_rerun_details,
                            previous_advice=find_target_advice(
                                state.unsaved_signals, state.target_insight_id
                            ),
                        )
                        routed["intent"] = Intent.HITL.value

                self.logger.log(
                    level="DEBUG",
                    event="route_prelim_done",
                    message=f"Routed intent: {routed}",
                    session_id=self._session_id or "demo",
                    user_input=state.text,
                    intent=intent_raw,
                    entity=state.entity,
                )

            except Exception as e: 
                self.logger.log(
                    level="ERROR",
                    event="route_llm_failed",
                    session_id=self._session_id or "demo",
                    user_input=state.text,
                    error=str(e),
                )
                # FALLBACK so it doesn't get stuck in a NIL loop
                state.intent = Intent.SMALL_TALK
                
                # FIX: Explicitly bind intent_raw in the fallback state
                intent_raw = Intent.SMALL_TALK.value  
        else:
            # FALLBACK if the LLM failed to initialize at startup
            state.intent = Intent.SMALL_TALK
            
            # FIX: Explicitly bind intent_raw in the fallback state
            intent_raw = Intent.SMALL_TALK.value

        slots = routed.get("slots", {}) or {}
        # Entity
        state.entity = (slots.get("entity") or "").strip().lower()

        # HITL slots (if any)
        hitl = slots.get("hitl") if isinstance(slots.get("hitl"), dict) else None
        if hitl:
            self.logger.log(
                level="DEBUG",
                event="route_hitl_found",
                session_id=self._session_id or "demo",
                user_input=state.text,
                intent=intent_raw,
                entity=state.entity,
                meta={
                    "hitl": hitl,
                },
            )

            state.target_insight_id = hitl.get("insight_id")
            if state.hitl_decision == HitlDecision.RERUN:
                state.hitl_rerun_details = hitl.get("rerun_details")
                try:
                    state.hitl_rerun_reason = HitlRerunReason(
                        hitl.get("rerun_reason", "")
                    )
                except (ValueError, TypeError):
                    state.hitl_rerun_reason = HitlRerunReason.NIL
                self.logger.log(
                    level="INFO",
                    event="route_hitl_rerun_details_stored",
                    session_id=self._session_id or "demo",
                    user_input=state.text,
                    intent=intent_raw,
                    entity=state.entity,
                    meta={
                        "reason": state.hitl_rerun_reason.value,
                        "hitl_rerun_details": state.hitl_rerun_details,
                    },
                )

        self.logger.log(
            level="INFO",
            event="route_hitl_done",
            message=(
                f"Routed intent: {routed} HITL: decision={state.hitl_decision}, insight_id={state.target_insight_id}"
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

    def _n_retrieve(self, state: GraphState) -> GraphState:
        """
        Retrieve phase for all intents.
        - If HITL says 'rerun', force advisory flow.
        - For financial_lookup, call financial retriever and persist.
        - For news/advisory/summarize, try Cosmos first then retriever MCP.
        """
        intent = state.intent
        if intent == Intent.SMALL_TALK:
            self.logger.log(
                level="INFO",
                event="retrieve_skipped_smalltalk",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
            )
            return state
        if not intent or not (state.entity or state.symbol):
            return state

        # --- Financial lookup flow ---
        if intent == Intent.FINANCIAL_LOOKUP:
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

        # --- News / Advisory flow ---
        hitl_decision = state.hitl_decision
        hitl_reason = state.hitl_rerun_reason
        if intent in {Intent.NEWS_LOOKUP, Intent.ADVISE} or (
            intent == Intent.HITL
            and hitl_decision == HitlDecision.RERUN
            and hitl_reason == HitlRerunReason.RETRIEVER
        ):
            # 1) Try Cosmos DB first
            self.logger.log(
                level="DEBUG",
                event="retrieve_invoke_search",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
            )
            """ recent_articles = self.storage.get_recent_articles(
                person=state.entity, recent_days=state.since_days
            ) """

            # 2) Fall back to retriever MCP
            hitl_search_terms = ""
            if intent == Intent.HITL:
                hitl_search_terms = state.hitl_rerun_details
            raw_response = self.retriever_search(
                state.entity,
                state.since_days,
                hitl_search_terms=hitl_search_terms,
                limit=None,
            )

            self.logger.log(
                level="DEBUG",
                event="retrieved_raw_resp",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta=truncate_log_payload(
                    {"articles": raw_response}, max_str_len=100, max_list_len=3
                ),
            )

            if isinstance(raw_response, dict) and "results" in raw_response:
                results = raw_response["results"]
                state.docs = results.get("articles", [])
                profiles = results.get("combined_profile", [])
                self.logger.log(
                    level="DEBUG",
                    event="retrieved_items",
                    session_id=self._session_id or "demo",
                    intent=state.intent.value,
                    entity=state.entity,
                    meta=truncate_log_payload(
                        {"articles": state.docs, "profiles": profiles},
                        max_str_len=100,
                        max_list_len=3,
                    ),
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

                # for hitl reference
                self._session_mem["last_docs"] = state.docs
                self._session_mem["last_profile"] = profiles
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
        hitl_reason = state.hitl_rerun_reason
        intent = state.intent
        if intent not in {
            Intent.NEWS_LOOKUP,
            Intent.ADVISE,
        } and not (
            intent == Intent.HITL
            and state.hitl_decision == HitlDecision.RERUN
            and hitl_reason
            in {HitlRerunReason.SUMMARIZER_PHRASING, HitlRerunReason.RETRIEVER}
        ):
            self.logger.log(
                level="INFO",
                event="summarize_skipped",
                message="Intent not summarizable",
                session_id=self._session_id or "demo",
                intent=intent.value,
            )
            return state

        self.logger.log(
            level="DEBUG",
            event="summarize_init",
            session_id=self._session_id or "demo",
            intent=intent.value,
            entity=state.entity,
        )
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

        if (
            state.intent == Intent.HITL
            and state.hitl_rerun_reason != HitlRerunReason.RETRIEVER
        ):
            if self._session_mem:
                docs_to_summarize = self._session_mem.get("last_docs", [])

        # Step 1: Separate cached vs new articles
        for d in articles:
            if not isinstance(d, dict) or "content" not in d or "publish_date" not in d:
                self.logger.log(
                    level="WARNING",
                    event="article_invalid_structure",
                    session_id=self._session_id or "demo",
                    intent=intent.value,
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
                hitl_instructions = state.hitl_rerun_details
                summarized = self.summarizer_summarize(
                    docs_to_summarize, hitl_instructions, max_bullets=max_bullets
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
                        intent=intent.value,
                        entity=state.entity,
                        meta={
                            "message": "Summarizer returned unexpected format",
                            "returned_type": str(type(new_summaries)),
                        },
                    )
                    # Don't process malformed summaries
                    state.summary = final_articles
                    return state

                self.logger.log(
                    level="DEBUG",
                    event="summarize_summary_count",
                    session_id=self._session_id or "demo",
                    intent=intent.value,
                    entity=state.entity,
                    meta={
                        "": str(type(new_summaries)),
                    },
                )

                # Step 3: Process each summarized article
                for article in new_summaries:
                    try:
                        if not isinstance(article, dict):
                            self.logger.log(
                                level="WARNING",
                                event="article_not_dict",
                                session_id=self._session_id or "demo",
                                intent=intent.value,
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
                                intent=intent.value,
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
                                            intent=intent.value,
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
                                intent=intent.value,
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
                            intent=intent.value,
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
                            intent=intent.value,
                            entity=state.entity,
                            meta={"saved_count": len(newly_valid_articles)},
                        )
                    except Exception as save_error:
                        self.logger.log(
                            level="ERROR",
                            event="articles_save_failed",
                            session_id=self._session_id or "demo",
                            intent=intent.value,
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
                    intent=intent.value,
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
            intent=intent.value,
            entity=state.entity,
            meta={
                "total_articles": len(final_articles),
                "total_summarized": total_summarized,
                "newly_summarized": newly_summarized,
                "from_cache": cached_count,
            },
        )

        state.meta["new_articles"] = len(docs_to_summarize) > 0
        self._session_mem["last_summaries"] = state.summary

        return state

    def _n_advisory(self, state: GraphState) -> GraphState:
        if state.intent not in {Intent.ADVISE, Intent.HITL} or _needs_clarification(
            state
        ):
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

        if state.intent == Intent.HITL:
            if state.hitl_rerun_reason != HitlRerunReason.RETRIEVER:
                summ_list = self._session_mem.get("last_summaries", "")
            else:
                summ_list = state.summary
            if not summ_list:
                self.logger.log(
                    level="ERROR",
                    event="advisory_hitl_missing_summaries",
                    session_id=self._session_id or "demo",
                    intent=state.intent.value,
                    meta={"summaries": summ_list},
                )
                return state

        try:
            self.logger.log(
                level="DEBUG",
                event="advisory_start",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={
                    "summaries_count": len(summ_list),
                    "has_hnwi_info": hnwi_info is not None,
                },
            )
            hitl_details = state.hitl_rerun_details
            generated_signal = self.advisory_advise(
                summ_list, hnwi_info, hitl_rerun_details=hitl_details
            )
            state.target_insight_id = generated_signal["id"]
            state.unsaved_signals = [generated_signal]
            if "unsaved_signals" not in self._session_mem:
                self._session_mem["unsaved_signals"] = [generated_signal]
            else:
                self._session_mem["unsaved_signals"].append(generated_signal)
            state.hitl_rerun_details = ""

            self.logger.log(
                level="DEBUG",
                event="advisory_success",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={
                    "id": state.target_insight_id,
                    "type": type(generated_signal).__name__,
                },
            )

        except MCPToolError as e:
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
        If user supplied HITL inputs (decision), apply them to the current advisory
        signals and persist an 'insight' record (mock-friendly via StorageMCP).
        No defaults; does nothing unless HITL fields are present.
        """

        # Only run HITL if there is intent context and something to act on
        if not (state.intent == Intent.HITL and (state.hitl_decision)):
            self.logger.log(
                level="DEBUG",
                event="hitl_skipped",
                message="no decision provided",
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
                "rerun_reason": state.hitl_rerun_reason,
                "rerun_details": state.hitl_rerun_details,
                "insight_id": state.target_insight_id,
            },
        )

        if state.hitl_decision == HitlDecision.SAVE:
            target_advice = find_target_advice(
                state.unsaved_signals, state.target_insight_id
            )
            if not target_advice:
                self.logger.log(
                    level="ERROR",
                    event="hitl_save_target_error",
                    session_id=self._session_id or "demo",
                    intent=state.intent.value,
                    entity=state.entity,
                    meta={
                        "len_unsaved": len(state.unsaved_signals),
                        "match result": target_advice,
                    },
                )
                return state
            target_advice["session_id"] = self._session_id
            self.storage.save_to_container(
                target_advice, "insights", check_duplicate=False
            )
            self.logger.log(
                level="DEBUG",
                event="hitl_saved_advice",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={"signal_saved": target_advice},
            )

        elif (
            state.hitl_decision == HitlDecision.RERUN
            and state.hitl_rerun_reason != HitlRerunReason.NIL
        ):
            self.logger.log(
                level="DEBUG",
                event="hitl_rerun_requested",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
                meta={"reason": state.hitl_rerun_reason},
            )
            # ensure the rerun has the necessary inputs to regenerate
            # Alias for cleaner reading
            mem = self._session_mem
            missing = []

            # 1. Always check profile
            if not mem.get("last_profile"):
                missing.append("last_profile")

            # 2. Handle HITL Reruns
            reason = state.hitl_rerun_reason
            has_docs = bool(mem.get("last_docs"))

            if reason == HitlRerunReason.SUMMARIZER_PHRASING:
                if not has_docs:
                    missing.append("last_docs")

            elif reason == HitlRerunReason.ADVISORY_PHRASING:
                # If summaries are missing, decide fallback based on doc availability
                if not mem.get("last_summaries"):
                    # If we have docs, we ask for summaries; if not, we need docs first
                    missing.append("last_summaries" if has_docs else "last_docs")

            # Assign back to state
            mem["missing_inputs"] = missing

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
                    prompt_cfg.get("smalltalk_sys_prompt")
                    or "You are a friendly assistant."
                )
                if self.llm and hasattr(self.llm, "chat_text"):
                    reply = self.llm.chat_text(smalltalk_system, state.text)
                else:
                    # Fallback string from prompts.yaml
                    reply = (
                        prompt_cfg.get("smalltalk_fallback_text")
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
                    prompt_cfg.get("smalltalk_fallback_text")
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

        all_overview_advice = []
        if state.intent == Intent.OVERVIEW:
            all_overview_advice = self.storage.get_all_saved_advice(self._session_id)

        result = {
            "intent": state.intent,
            "needs_clarification": _needs_clarification(state),
            "symbol": state.symbol,
            "entity": state.entity,
            "since_days": state.since_days,
            "bullets": bullets,
            "citations": citations,
            "unsaved_signals": state.unsaved_signals,
            "target_insight_id": state.target_insight_id,
            "confidence": None,
            "fin_info": fin_info,
            "hitl_decision": state.hitl_decision,
            "all_advice": all_overview_advice,
        }
        state.rendered = render_chat(result, self.storage)
        # self.logger.log(
        #     level="INFO",
        #     event="render_completed",
        #     session_id=self._session_id or "demo",
        #     intent=state.intent.value,
        #     entity=state.entity,
        #     meta={
        #         "bullets_count": len(bullets),
        #         "citations_count": len(citations),
        #         "fin_info": fin_info if fin_info else {},
        #         "text_length": len(state.rendered)
        #         if isinstance(state.rendered, str)
        #         else -1,
        #     },
        # )
        self.logger.log(
            level="INFO",
            event="render_completed",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
            meta={"advice": state.rendered},
        )
        # wipe this
        state.hitl_rerun_details = ""
        return state

    def _decide_pathing(self, state: GraphState) -> str:
        if state.intent == Intent.HITL:
            self.logger.log(
                level="DEBUG",
                event="router_decided_hitl",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
            )
            return "hitl"
        elif (
            state.intent
            in {
                Intent.NEWS_LOOKUP,
                Intent.FINANCIAL_LOOKUP,
                Intent.ADVISE,
            }
            and _needs_clarification(state)
        ) or state.intent == Intent.NIL:
            self.logger.log(
                level="DEBUG",
                event="router_decided_clarify",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
            )
            return "render"

        self.logger.log(
            level="DEBUG",
            event="router_decided_normal",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
        )
        return "normal_route"

    def _decide_hitl(self, state: GraphState) -> str:
        """
        Check state's HitlDecision to direct to the appropriate node.
        """
        reason = state.hitl_rerun_reason
        missing = self._session_mem.get("missing_inputs", None)
        if state.hitl_decision == HitlDecision.RERUN and reason != HitlRerunReason.NIL:
            if missing and isinstance(missing, list):
                if set(missing).intersection({"last_docs", "last_profile"}):
                    return "rerun_retriever"
                elif "last_summaries" in missing:
                    return "rerun_summarizer"

            if reason == HitlRerunReason.RETRIEVER:
                return "rerun_retriever"
            if reason == HitlRerunReason.SUMMARIZER_PHRASING:
                return "rerun_summarizer"
            elif reason == HitlRerunReason.ADVISORY_PHRASING:
                return "rerun_advisory"

        return "render"

    def _terminate_at_retrieve(self, state: GraphState) -> bool:
        """
        Terminate at retriever node if intent is financial lookup.
        """
        if state.intent == Intent.FINANCIAL_LOOKUP:
            self.logger.log(
                level="DEBUG",
                event="router_decided_retrieve_term",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
            )
            return True

        self.logger.log(
            level="DEBUG",
            event="router_decided_retrieve_continue",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
        )
        return False

    def _terminate_at_summarize(self, state: GraphState) -> bool:
        if state.intent == Intent.NEWS_LOOKUP:
            self.logger.log(
                level="DEBUG",
                event="router_decided_summarize_term",
                session_id=self._session_id or "demo",
                intent=state.intent.value,
                entity=state.entity,
            )
            return True
        self.logger.log(
            level="DEBUG",
            event="router_decide_summarize_continue",
            session_id=self._session_id or "demo",
            intent=state.intent.value,
            entity=state.entity,
        )
        return False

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
        # g.add_node(Node.OVERVIEW.value, self._n_overview)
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
                "render": Node.RENDER.value,
                "hitl": Node.HITL.value,
            },
        )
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
        g.add_edge(Node.ADVISORY.value, Node.RENDER.value)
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

    def invoke(
        self,
        text: str,
        session_id: str = "default",
        hitl_decision: str = "",
        hitl_instruction: str = "",
        target_insight_id: str = "",
    ) -> Dict[str, Any]:
        self._session_id = session_id
        self._session_mem = self.sessions.get(session_id) or {}

        try:
            hitl_enum = HitlDecision(hitl_decision)
        except (ValueError, TypeError):
            hitl_enum = HitlDecision.NIL

        if not text or not text.strip():
            return self.welcome(session_id=session_id)

        initial_intent = Intent.HITL if hitl_enum != HitlDecision.NIL else Intent.NIL

        state = GraphState(text=text, hitl_decision=hitl_enum, intent=initial_intent)

        # print(, file=sys.stderr)

        if "unsaved_signals" in self._session_mem:
            unsaved_sig = self._session_mem["unsaved_signals"]
            state.unsaved_signals = unsaved_sig
            # print("hello", file=sys.stderr)
            # print(len(unsaved_sig), file=sys.stderr)

        # check state's unsaved signals if hitldecision.save
        if hitl_enum == HitlDecision.SAVE:
            target_advice = find_target_advice(unsaved_sig, target_insight_id)
            if target_advice:
                try:
                    # self.logger.log(
                    #     level="INFO",
                    #     event="target_save_found",
                    #     session_id=self._session_id or "demo",
                    #     intent=state.intent.value,
                    #     entity=state.entity,
                    #     meta={
                    #         "advice": target_advice,
                    #         "id_match": target_insight_id == target_advice["id"]
                    #     },
                    # )
                    # print("check", file=sys.stderr)
                    # print(target_insight_id == target_advice["id"], file=sys.stderr)
                    match_to_save = target_advice
                    self.storage.save_to_container(
                        match_to_save, "insights", check_duplicate=False
                    )
                    state.unsaved_signals.remove(match_to_save)
                    self.logger.log(
                        level="INFO",
                        event="target_save_success",
                        session_id=self._session_id or "demo",
                        intent=state.intent.value,
                        entity=state.entity,
                        meta={
                            "unsaved": len(state.unsaved_signals),
                        },
                    )
                    return {"status": "success", "advice_id": target_insight_id}
                except Exception as e:
                    print("failed to save advice to storage: " + str(e))
                    return {
                        "status": "failed",
                        "reason": "cosmos failure",
                        "advice_id": target_insight_id,
                        "error_message": str(e),
                    }
            else:
                return {
                    "status": "failed",
                    "reason": "missing/too many matches",
                    "advice_id": target_insight_id,
                }
        elif hitl_enum == HitlDecision.RERUN:
            print("hit", file=sys.stderr)
            if not hitl_instruction.strip():
                return {
                    "status": "failed",
                    "reason": "[backend] no instructions when hitl.edit",
                    "advice_id": target_insight_id,
                }
            target_advice = find_target_advice(unsaved_sig, target_insight_id)
            if target_advice:
                state.hitl_rerun_details = hitl_instruction
                state.target_insight_id = target_insight_id
                print("hit2", file=sys.stderr)
            else:
                return {
                    "status": "failed",
                    "reason": "missing/too many matches (edit)",
                    "advice_id": target_insight_id,
                }

        out_raw = self.app.invoke(state)  # may be a dict or a GraphState
        out = _state_to_dict(out_raw)  # <-- normalize

        # Pull fields from normalized dict
        entity = out.get("entity")
        since_days = out.get("since_days", 7)
        docs_count = (
            len(out.get("docs", [])) if isinstance(out.get("docs", []), list) else 0
        )
        summary = out.get("summary")
        # SAFETY CHECK: If summary is a list, assume it IS the list of bullets
        if isinstance(summary, list):
            summary = {"bullets": summary}
        elif not isinstance(summary, dict):
            # If it's None or a string, default to empty dict
            summary = {}
        signals = out.get("signals", {})
        rendered = out.get("rendered")
        intent = out.get("intent", "")
        meta = out.get("meta", {}) or {}

        # store signals into session mem
        if signals:
            self._session_mem["unsaved_signals"] = state.unsaved_signals

        # Update and persist session memory
        if entity:
            self._session_mem["entity"] = entity

        # self.logger.log(
        #     level="DEBUG",
        #     event="session_mem_before",
        #     session_id=self._session_id or "demo",
        #     intent=state.intent.value,
        #     entity=state.entity,
        #     meta=truncate_log_payload(
        #         {"sm": self._session_mem}, max_str_len=100, max_list_len=3
        #     ),
        # )
        # Track last intent/entity for follow-up turns
        # self._session_mem["last_intent"] = intent.value
        # self._session_mem["last_entity"] = entity
        # self._session_mem["last_time_window"] = since_days

        # self.logger.log(
        #     level="DEBUG",
        #     event="session_mem_after",
        #     session_id=self._session_id or "demo",
        #     intent=state.intent.value,
        #     entity=state.entity,
        #     meta=truncate_log_payload(
        #         {"sm": self._session_mem}, max_str_len=100, max_list_len=3
        #     ),
        # )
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

    app = Orchestrator(mcp_cfg, orch_cfg, routes_cfg, llm_cfg)
    try:
        app.start()
        result = app.invoke(args.prompt, session_id=args.session)
        print(result["text"] if args.render == "chat" else json.dumps(result, indent=2))
    finally:
        app.stop()


if __name__ == "__main__":
    sys.exit(main())
