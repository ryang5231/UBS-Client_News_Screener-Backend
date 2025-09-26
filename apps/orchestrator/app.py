import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import logging

import yaml
from dotenv import load_dotenv
from langgraph.graph import StateGraph

from apps.orchestrator.llm import LLMError, build_llm
from apps.orchestrator.mcp_client import MCPRegistry, MCPToolError
from apps.orchestrator.mcp_storage import StorageMCP
from apps.orchestrator.session_store import SessionStore, build_store
from apps.common.paths import ensure_apps_in_path, get_config_path

ensure_apps_in_path()

load_dotenv()

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


INTENT_SYSTEM = """You are the intent router for an advisor chatbot.
Return VALID JSON ONLY:
{"intent":"news_lookup|advisory_query|summarize|smalltalk|admin",
 "slots":{"entity":"<string or empty>","time_window":{"since_days":7}},
 "needs_clarification": false}
Rules:
- "recent news about X" => news_lookup (entity=X).
- "interests/opportunities/reinvestment" => advisory_query.
- "summarize ..." => summarize.
- If entity missing, entity="" and needs_clarification=true.
- Default since_days=7 unless specified.
"""


def llm_route(llm, user_text: str) -> dict:
    return llm.chat_json(INTENT_SYSTEM, f"Classify this: {user_text}")


def route_intent_regex(user_text: str, routes_cfg: dict) -> dict:
    text = user_text.lower()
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
    since_days: int = 7
    docs: List[Dict[str, Any]] = field(default_factory=list)
    summary: list[dict[str, Any]] = field(default_factory=list)
    signals: List[Dict[str, Any]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    rendered: Optional[str] = None


def render_chat(result: dict) -> str:
    intent = result.get("intent", "")
    entity = result.get("entity") or "the subject"
    bullets = result.get("bullets", [])
    citations = result.get("citations", [])
    signals = result.get("signals", [])
    confidence = result.get("confidence", None)
    since_days = result.get("since_days", 7)

    if not entity or entity == "the subject":
        return "Which person/company do you mean? (e.g., 'recent news about Jensen Huang, last 7 days')"

    # --- Advisory view: focus on interests first, avoid repeating full summary
    if intent == "advisory_query":
        lines = [f"**Advisor view for {entity}** (last {since_days} days):", ""]

        if signals:
            lines.append("Interests detected:")
            for s in signals:
                tag = s.get("tag") or "Unknown"
                conf = s.get("confidence")
                if isinstance(conf, (int, float)):
                    lines.append(f"• {tag} ({conf:.2f})")
                else:
                    lines.append(f"• {tag}")
        else:
            lines.append("_No clear interests detected from recent coverage._")

        # Brief rationale from 1–2 bullets
        if bullets:
            lines += ["", "_Why I think so (from recent coverage):_"]
            for b in bullets[:2]:
                lines.append(f"• {b}")

        # Compact sources (top 3)
        if citations:
            lines += ["", "**Sources:**"]
            for c in citations[:3]:
                lines.append(
                    f"- {c.get('title', 'Source')} — {c.get('publishedAt', '')} — {c.get('url', '')}"
                )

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

        # MCP registry - use dynamic path resolution
        app_cwd = self._resolve_apps_cwd()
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
                logger.warning("[Orch-Router] LLM unavailable: %s (fallback to regex)",
                             e, exc_info=True)

        # Session store (memory default; Redis if configured)
        ss_cfg = self.cfg.get("session_store") or {}
        self._ttl = int(ss_cfg.get("ttl_seconds", 3600))
        kind = os.getenv("SESSION_STORE_KIND", ss_cfg.get("kind", "memory"))
        self.sessions: SessionStore = build_store(kind, url=os.getenv("REDIS_URL"))

        self._session_id: Optional[str] = None
        self._session_mem: Dict[str, Any] = {}

        # Build graph
        self.app = self._build_graph()

    def _resolve_apps_cwd(self) -> str:
        """
        Dynamically resolve the apps directory path for MCP servers.
        Works in both development and Docker container environments.
        """
        # Method 1: Check environment variable first (Docker override)
        app_cwd = os.getenv("APP_CWD")
        if app_cwd and Path(app_cwd).exists():
            return app_cwd

        # Method 2: Use dynamic path resolution
        # Check if PROJECT_ROOT is set (Docker environment)
        if "PROJECT_ROOT" in os.environ:
            apps_path = Path(os.environ["PROJECT_ROOT"]) / "apps"
            if apps_path.exists():
                return str(apps_path)

        # Method 3: Find project root and construct apps path
        current = Path(__file__).resolve()
        for parent in [current.parent] + list(current.parents):
            apps_path = parent / "apps"
            if apps_path.exists() and (parent / "configs").exists():
                return str(apps_path)

        # Method 4: Docker fallback
        docker_apps = Path("/app/apps")
        if docker_apps.exists():
            return str(docker_apps)

        # Method 5: Current working directory
        cwd_apps = Path.cwd() / "apps"
        if cwd_apps.exists():
            return str(cwd_apps)

        # Last resort: return relative path
        return "apps"

    # MCP wrappers
    def retriever_search(
        self, entity: str, since_days: int, limit: Optional[int] = None
    ):
        method = self.cfg["tools"]["retriever"]["search"]

        # FIX: Map orchestrator params -> retriever params
        params = {
            "people": entity,
            "source": "google",  # default, or make this configurable later
            "limit": limit or 3,
            "debug": True,
        }

        logger.debug("[Orch] retriever_search sending params: %s", params)

        result = self.registry.call("retriever", method, params)
        logger.debug("[Orch] retriever_search received: %s", result)
        return result

    def summarizer_summarize(self, docs: List[Dict[str, Any]], max_bullets: int):
        method = self.cfg["tools"]["summarizer"]["summarize"]
        return self.registry.call(
            "summarizer", method, {"docs": docs, "max_bullets": max_bullets}
        )

    def advisory_extract(self, summary: list[dict[str, Any]]):
        method = self.cfg["tools"]["advisory"]["extract_signals"]
        return self.registry.call("advisory", method, {"summary": summary})

    # nodes
    def _n_route(self, state: GraphState) -> GraphState:
        routed = None
        if self.llm:
            try:
                routed = llm_route(self.llm, state.text)
            except LLMError as e:
                logger.error("[Orch-route] %s", e,exc_info=True)
        if not routed:
            routed = route_intent_regex(state.text, self.routes_cfg)

        state.intent = routed.get("intent", "smalltalk")
        slots = routed.get("slots", {})
        state.entity = (slots.get("entity") or "").strip()
        state.since_days = int(
            slots.get("time_window", {}).get(
                "since_days", self.cfg["defaults"]["time_window_days"]
            )
        )
        state.meta["needs_clarification"] = routed.get("needs_clarification", False)

        mem_entity = self._session_mem.get("entity")
        if not state.entity and mem_entity:
            state.entity = mem_entity
            state.meta["used_memory_entity"] = True
        return state

    def _n_clarify_entity(self, state: GraphState) -> GraphState:
        if not state.entity:
            state.meta["needs_clarification"] = True
            # Optionally, you could set a rendered message immediately
            state.rendered = "Which person/company do you mean? (e.g., 'recent news about Elon Musk, last 7 days')"
            # Skip downstream agent calls by clearing intent if you want
            # state.intent = "smalltalk"
        return state

    def _n_retrieve(self, state: GraphState) -> GraphState:
        logger.debug("[Orch-retr.] Calling retriever_search with entity='%s' since_days=%d",
                      state.entity, state.since_days)

        # Skip retrieval if no entity
        if (
            state.intent not in {"news_lookup", "advisory_query", "summarize"}
            or not state.entity
        ):
            logger.debug("[Orch-retr.] Skipping retrieval because intent or entity is missing")
            return state

        # Call retriever
        raw_response = self.retriever_search(state.entity, state.since_days, limit=None)
        logger.debug("[Orch-retr.] Raw retriever_search response:%s", raw_response)

        # Extract actual docs list
        if isinstance(raw_response, dict) and "results" in raw_response:
            state.docs = raw_response["results"]
            logger.debug("[Orch-retr.] Extracted %d docs from retriever", len(state.docs))
        elif isinstance(raw_response, list):
            state.docs = raw_response
            logger.debug("[Orch-retr.] Directly received %d docs from retriever", len(state.docs))
        else:
            logger.debug("[Orch-retr.] retriever_search returned NOT A LIST items")
            state.docs = []

        return state

    def _n_summarize(self, state: GraphState) -> GraphState:
        # Debug: entry point
        logger.debug("[Orch-summ.] called for entity='%s' with %d docs", 
                    state.entity, len(state.docs) if state.docs else 0)

        # Guard clause
        if not state.entity or not state.docs:
            logger.debug("[Orch-summ.] Skipped: entity or docs are missing")
            return state

        max_bullets = self.cfg["defaults"]["max_bullets"]

        # 1️⃣ Summarize only unsummarized articles
        docs_to_summarize = [d for d in state.docs if not d.get("summary")]
        logger.debug("[Orch-summ.] Found %d docs that need summarizing",
                      len(docs_to_summarize))

        if docs_to_summarize:
            try:
                summarized = self.summarizer_summarize(
                    docs_to_summarize, max_bullets=max_bullets
                )
                logger.debug("[Orch-summ.] Summarizer raw response:%s", summarized)

                # Safely extract summaries
                new_summaries = (
                    summarized.get("result", [])
                    if isinstance(summarized, dict)
                    else summarized
                )

                # Validate summarizer output
                if not isinstance(new_summaries, list):
                    logger.error("[Orch-summ.] Summarizer returned unexpected format:%s",
                        type(new_summaries)
                    )
                    return state

                # Attach summaries back to the original docs
                for d, s in zip(docs_to_summarize, new_summaries):
                    summary_text = s.get("summary", s) if isinstance(s, dict) else s
                    d["summary"] = summary_text
                    logger.debug("[Orch-summ.] Attached summary to doc '%s': %s",
                                  d.get('title', 'Untitled'), summary_text)

                # Save only the newly summarized articles
                self.storage.save_to_container(docs_to_summarize, "articles")
                logger.debug("[Orch-summ.] Saved %d summarized docs to Cosmos DB",
                             len(docs_to_summarize))

            except Exception as e:
                logger.error("[Orch-summ.] Summarization step failed:%s", str(e))

        else:
            logger.info("[Orch-summ.] All documents already summarized. Skipping...")

        # 2️⃣ Include all articles in state.summary
        state.summary = state.docs.copy()
        logger.debug("[Orch-summ.] Final state.summary contains %d docs", len(state.summary))

        return state

    def _n_advisory(self, state: GraphState) -> GraphState:
        logger.debug("[Orch-advi] Advisory called")
        if not state.entity or not state.summary:
            logger.debug("[Orch-advi] No entity or summary found, returning...")
            return state
        try:
            state.signals = self.advisory_extract(state.summary)
        except MCPToolError as e:
            logger.error("[Orch-advi] MCPToolError: %s", str(e))
            state.signals = [
                {
                    "kind": "INTEREST",
                    "tag": "(advisory unavailable)",
                    "confidence": 0.0,
                    "error": str(e),
                }
            ]
        return state

    def _n_render(self, state: GraphState) -> GraphState:
        bullets, citations = [], []

        if isinstance(state.summary, list):
            logger.debug("[Orch-rend] Extracting summary list...")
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
            logger.debug("[Orch-rend] Extracting summary dict...")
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

        logger.debug("[Orch-rend] Rendering chat with %s", result)
        state.rendered = render_chat(result)
        return state

    def welcome(self, session_id: str = "default") -> Dict[str, Any]:
        # initialize an empty session if not present
        mem = self.sessions.get(session_id) or {}
        logger.debug("[Orch-welc] Setting session %s", session_id)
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
        signals = out.get("signals", [])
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
            rendered = render_chat(
                {
                    "entity": entity,
                    "since_days": since_days,
                    "bullets": bullets,
                    "citations": citations,
                    "signals": signals,
                    "confidence": summary.get("confidence"),
                }
            )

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
