import argparse
import json
import logging
import os
import re
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from datetime import datetime, timezone

import yaml
from dotenv import load_dotenv
from langgraph.graph import StateGraph
from orchestrator.llm import LLMError, build_llm
from orchestrator.mcp_client import MCPRegistry, MCPToolError
from orchestrator.mcp_logger import LoggerMCP
from orchestrator.mcp_storage import StorageMCP
from orchestrator.session_store import SessionStore, build_store
from apps.common.paths import ensure_apps_in_path, get_config_path, get_apps_dir


ensure_apps_in_path()

load_dotenv()


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


prompt_template = load_yaml(get_config_path("prompts.yaml"))
orchestrator_sys_prompt = prompt_template["orchestrator_sys_prompt"]
INTENT_SYSTEM = orchestrator_sys_prompt


def llm_route(llm, user_text: str) -> dict:
    return llm.chat_json(INTENT_SYSTEM, f"Classify this: {user_text}")


def route_intent_regex(user_text: str, routes_cfg: dict) -> dict:
    text = user_text.lower()

    # NEW: Detect financial intent
    if "financials for" in text or "ebitda" in text or "cash flow" in text:
        m = re.search(r"for ([A-Za-z0-9 .,'-]+)", user_text, re.IGNORECASE)
        symbol = m.group(1).strip().upper() if m else ""
        return {
            "intent": "financial_lookup",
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
        "intent": "smalltalk",
        "slots": {"entity": "", "time_window": {"since_days": 7}},
        "needs_clarification": True,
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
    intent: str = ""
    entity: str = ""
    symbol: str = ""
    since_days: int = 7
    docs: Union[Dict[str, Any], List[Dict[str, Any]]] = field(default_factory=dict)
    summary: list[dict[str, Any]] = field(default_factory=list)
    signals: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    rendered: Optional[str] = None


def render_chat(result: dict) -> str:
    intent = result.get("intent", "")
    entity = result.get("entity") or "the subject"
    bullets = result.get("bullets", [])
    citations = result.get("citations", [])
    signals = result.get("signals", {})
    confidence = result.get("confidence", None)
    since_days = result.get("since_days", 7)

    if intent == "financial_lookup":
        fin = result.get("financials", {})

        # if no financials, use mock fallback
        if not fin:
            fin = {
                "fiscal_year": "2024-09-30",
                "revenue": 391035000000,
                "net_income": 93736000000,
                "total_assets": 364980000000,
            }
            result["symbol"] = "MOCK AAPL"

        symbol = result.get("symbol", "UNKNOWN")
        fy = fin.get("fiscal_year", "N/A")
        rev = fin.get("revenue")
        ni = fin.get("net_income")
        ta = fin.get("total_assets")

        rev_str = f"${rev / 1e9:.0f}B" if isinstance(rev, (int, float)) else rev
        ni_str = f"${ni / 1e9:.1f}B" if isinstance(ni, (int, float)) else ni
        ta_str = f"${ta / 1e9:.0f}B" if isinstance(ta, (int, float)) else ta

        return (
            f"Financial data for {symbol} (fiscal year ending {fy}) has been saved.\n"
            f"Key figures: Revenue {rev_str}, Net Income {ni_str}, Total Assets {ta_str}."
        )

    if not entity or entity == "the subject":
        return "Which person/company do you mean? (e.g., 'recent news about Jensen Huang, last 7 days')"

    # --- Advisory view: focus on interests first, avoid repeating full summary
    if intent == "advisory_query":
        lines = []
        if signals and signals["hnwi_name"] and signals["hnwi_name"] == entity:
            lines = [
                f"**Advisor view for {entity.title()}** (last {since_days} days):",
                "",
            ]

            advice_info = signals["advice"]
            lines.append("General Advice:")
            for key, value in advice_info.items():
                omitted_keys = ["model_type", "success"]

                # check if this key has a matching *_sources/not supposed to be printed
                if key.endswith("_sources") or key in omitted_keys:
                    continue  # handle with the main key

                source_key = f"{key}_sources"
                sources = advice_info.get(source_key)

                # if a sources field exists but is empty, skip both
                if isinstance(sources, list) and not sources:
                    continue

                display_key = key.replace("_", " ").title()
                # display_source_key = source_key.replace("_", " ").title()

                # print the main value
                if isinstance(value, list):
                    lines.append(f"• {display_key}:")
                    for item in value:
                        if isinstance(item, list):
                            lines.append("  - " + " | ".join(item))
                        else:
                            lines.append("  - " + str(item))
                else:
                    lines.append("")  # newline
                    lines.append(f"{display_key}: {value}")

                # print sources (only if non-empty)
                # if sources:
                #     lines.append(f"{display_source_key}:")
                #     for src in sources:
                #         if isinstance(src, list):
                #             lines.append("  - " + " | ".join(src))
                #         else:
                #             lines.append("  - " + str(src))

                # # Brief rationale from 1–2 bullets
                # if bullets:
                #     lines += ["", "_Why I think so (from recent coverage):_"]
                #     for b in bullets[:2]:
                #         lines.append(f"• {b}")

            # Compact sources (top 3)
            if citations:
                lines += ["", "**Sources:**"]
                for c in citations[:3]:
                    lines.append(
                        f"- {c.get('title', 'Source')} — {c.get('publishedAt', '')} — {c.get('url', '')}"
                    )
        else:
            lines.append("_No actionable advice from recent coverage._")

        return "\n".join(lines)

    # --- News lookup / summarize: your original view
    lines = [f"Here’s the latest on **{entity}** (last {since_days} days):", ""]
    lines += [f"• {b}" for b in bullets] if bullets else ["_No recent articles found._"]

    if isinstance(confidence, (int, float)):
        lines += ["", f"_Summary confidence: {confidence:.2f}_"]

    if citations:
        lines += ["", "**Sources:**"]
        for c in citations:
            lines.append(
                f"- {c.get('title', 'Source')} — {c.get('publishedAt', '')} — {c.get('url', '')}"
            )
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
            intent="general_info",
            entity=None,
            message=f"Using APP_CWD: {app_cwd}",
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
                    session_id=self._session_id or "default",
                    intent="fallback",
                    entity=None,  # or specify relevant entity if you have one
                    message="[Orch-Router] LLM unavailable, fallback to regex",
                    meta={
                        "exception": str(e),
                    },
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
            intent="news_lookup",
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
                intent="financial_lookup",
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
                session_id=self._session_id or "default",
                intent="financial_lookup",
                message=f"MCPToolError for {symbol.upper()}: {str(e)}",
                error=str(e),
            )
            return {"error": str(e), "symbol": symbol.upper()}
        except Exception as e:
            self.logger.log(
                level="ERROR",
                event="financial_retrieval_generic_fail",
                session_id=self._session_id or "default",
                intent="financial_lookup",
                message=f"Error for {symbol.upper()}: {str(e)}",
                error=str(e),
            )
            return {"error": str(e), "symbol": symbol.upper()}

    def summarizer_summarize(self, docs: List[Dict[str, Any]], max_bullets: int):
        method = self.cfg["tools"]["summarizer"]["summarize"]
        return self.registry.call(
            "summarizer", method, {"docs": docs, "max_bullets": max_bullets}
        )

    def advisory_extract(
        self, summary: list[dict[str, Any]], hnwi_info: dict[str, Any]
    ):
        method = self.cfg["tools"]["advisory"]["advise"]
        return self.registry.call(
            "advisory", method, {"summary": summary, "hnwi_info": hnwi_info}
        )

    # nodes
    def _n_route(self, state: GraphState) -> GraphState:
        routed = None
        if self.llm:
            try:
                routed = llm_route(self.llm, state.text)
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

        self.logger.log(
            level="INFO",
            event="route_completed",
            session_id=self._session_id or "default",
            user_input=state.text,
            intent=routed.get("intent"),
            entity=routed.get("slots", {}).get("entity"),
            message=f"Routed intent: {routed}",
        )

        # print(f"[DEBUG] Routed intent: {routed}")  # DEBUG

        state.intent = routed.get("intent", "smalltalk")
        slots = routed.get("slots", {})

        # Entity (news flow)
        state.entity = (slots.get("entity") or "").strip().lower()

        # Financial symbol
        if state.intent == "financial_lookup":
            # If no slot extraction, fallback: use last word in query
            state.symbol = (
                slots.get("symbol", "").strip() or state.text.split()[-1].upper()
            )
            self.logger.log(
                level="DEBUG",
                event="symbol_detect",
                session_id=self._session_id or "default",
                user_input=state.text,
                intent=routed.get("intent"),
                entity=routed.get("slots", {}).get("entity"),
                message=f"Detected symbol: {state.symbol}",
            )
            # print(f"[DEBUG] Detected symbol: {state.symbol}")

        state.since_days = int(
            slots.get("time_window", {}).get(
                "since_days", self.cfg["defaults"]["time_window_days"]
            )
        )
        state.meta["needs_clarification"] = routed.get("needs_clarification", False)

        # Memory fallback
        mem_entity = self._session_mem.get("entity")
        if not state.entity and mem_entity:
            state.entity = mem_entity.lower()
            state.meta["used_memory_entity"] = True

        return state

    def _n_clarify_entity(self, state: GraphState) -> GraphState:
        if not state.entity and not (
            state.symbol and state.intent == "financial_lookup"
        ):
            state.meta["needs_clarification"] = True
            # Optionally, you could set a rendered message immediately
            state.rendered = "Which person/company do you mean? (e.g., 'recent news about Elon Musk, last 7 days')"
            # Skip downstream agent calls by clearing intent if you want
            # state.intent = "smalltalk"
            self.logger.log(
                level="INFO",
                event="clarification_needed",
                session_id=self._session_id or "default",
                intent=state.intent,
            )
        return state

    def _n_retrieve(self, state: GraphState) -> GraphState:
        if not state.intent or not (state.entity or state.symbol):
            return state

        # --- NEW: Financial data flow
        if state.intent == "financial_lookup":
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

                # --- Save to Cosmos DB ---
                for doc in state.docs:
                    doc["symbol"] = state.symbol
                self.storage.save_to_container(state.docs, "financials", False)

            else:
                state.docs = []
            return state

        # --- News/advisory flow ---
        if state.intent in {"news_lookup", "advisory_query", "summarize"}:
            # Check Cosmos DB first
            recent_articles = self.storage.get_recent_articles(
                person=state.entity, recent_days=state.since_days
            )

            if recent_articles:
                state.docs = recent_articles
                self.logger.log(
                    level="INFO",
                    event="articles_retrieved_from_cosmos",
                    session_id=self._session_id or "default",
                    intent=state.intent,
                    entity=state.entity,
                    meta={"articles_count": len(recent_articles)},
                )
                return state

            # If no recent articles, call retriever MCP
            raw_response = self.retriever_search(
                state.entity, state.since_days, limit=None
            )

            if isinstance(raw_response, dict) and "results" in raw_response:
                results = raw_response["results"]

                # Extract and attach
                state.docs = results.get("articles", [])
                profiles = results.get("profiles", [])

                # --- Save profiles to Cosmos DB ---
                if profiles:
                    try:
                        self.storage.save_to_container(profiles, "hnwi")
                        self.logger.log(
                            level="DEBUG",
                            event="profiles_saved",
                            session_id=self._session_id or "default",
                            intent=state.intent,
                            entity=state.entity,
                            meta={"saved_count": len(profiles)},
                        )
                    except Exception as e:
                        self.logger.log(
                            level="ERROR",
                            event="profile_save_failed",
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

        return state

    def _n_summarize(self, state: GraphState) -> GraphState:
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

        for d in articles:
            if not isinstance(d, dict) or "content" not in d or "publish_date" not in d:
                continue

            # Check Cosmos DB first
            stored_article = self.storage.get_existing_or_none("articles", d)
            if stored_article:
                final_articles.append(stored_article)
            else:
                docs_to_summarize.append(d)

        # Summarize new articles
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
                        event="summarizer_unexpected_format",
                        session_id=self._session_id or "default",
                        intent="summarization",
                        entity=None,  # replace with relevant entity if available
                        meta={
                            "message": "[Orch-summ.] Summarizer returned unexpected format",
                            "returned_type": str(type(new_summaries)),
                        },
                    )

                    return state

                for d, s in zip(docs_to_summarize, new_summaries):
                    summary_text = s.get("summary", s) if isinstance(s, dict) else s
                    d["summary"] = summary_text
                    final_articles.append(d)

                # Save only newly summarized articles
                self.storage.save_to_container(docs_to_summarize, "articles")
                self.logger.log(
                    level="DEBUG",
                    event="articles_saved",
                    session_id=self._session_id or "default",
                    intent="summarize",
                    entity=state.entity,
                    meta={"saved_count": len(docs_to_summarize)},
                )

            except Exception as e:
                self.logger.log(
                    level="ERROR",
                    event="summarization_failed",
                    session_id=self._session_id or "default",
                    intent="summarize",
                    error=str(e),
                )

        state.summary = final_articles
        self.logger.log(
            level="INFO",
            event="summarization_completed",
            session_id=self._session_id or "default",
            intent="summarize",
            entity=state.entity,
            meta={"summarized_count": len(docs_to_summarize)},
        )

        return state

    def _n_advisory(self, state: GraphState) -> GraphState:
        if state.meta["needs_clarification"]:
            self.logger.log(
                level="INFO",
                event="advisory_more_clarification",
                session_id=self._session_id or "default",
                intent="advisory_extract",
                entity=state.entity,
            )
            return state
        summ_list = state.summary if isinstance(state.summary, list) else []
        hnwi_info = self.storage.get_hnwi_info(state.entity)

        try:
            self.logger.log(
                level="INFO",
                event="advisory_extraction_start",
                session_id=self._session_id or "default",
                intent="advisory_extract",
                entity=state.entity,
            )
            state.signals = self.advisory_extract(summ_list, hnwi_info)
            self.logger.log(
                level="INFO",
                event="advisory_extraction_success",
                session_id=self._session_id or "default",
                intent="advisory_query",
                entity=state.entity,
                meta={"signals_count": len(state.signals)},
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
                event="advisory_extraction_failed",
                session_id=self._session_id or "default",
                intent="advisory_query",
                entity=state.entity,
                error=str(e),
            )
        return state

    def _n_render(self, state: GraphState) -> GraphState:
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

        result = {
            "intent": state.intent,
            "entity": state.entity,
            "since_days": state.since_days,
            "bullets": bullets,
            "citations": citations,
            "signals": state.signals,
            "confidence": None,  # could compute avg confidence if available
        }

        state.rendered = render_chat(result)
        self.logger.log(
            level="INFO",
            event="render_completed",
            session_id=self._session_id or "default",
            intent=state.intent,
            entity=state.entity,
            meta={"bullets_count": len(bullets), "citations_count": len(citations)},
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
        g.add_node("render", self._n_render)

        g.add_edge("route", "clarify_entity")
        g.add_edge("clarify_entity", "retrieve")
        g.add_edge("retrieve", "summarize")
        g.add_edge("summarize", "advisory")
        g.add_edge("advisory", "render")
        g.set_entry_point("route")
        g.set_finish_point("render")
        return g.compile()

    def start(self):
        self.registry.start_all()

    def stop(self):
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
