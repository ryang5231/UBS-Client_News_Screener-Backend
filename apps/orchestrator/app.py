import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml
from dotenv import load_dotenv
from orchestrator.llm import LLMError, build_llm
from orchestrator.mcp_client import MCPRegistry, MCPToolError

load_dotenv()


def render_chat(result: dict) -> str:
    entity = result.get("entity", "").strip() or "the subject"
    bullets = result.get("bullets", []) or []
    citations = result.get("citations", []) or []
    signals = result.get("signals", []) or []
    confidence = result.get("confidence", None)

    lines = [f"Here’s the latest on **{entity}** (last 7 days):", ""]
    if bullets:
        lines += [f"• {b}" for b in bullets]
    else:
        lines.append("_No recent articles found._")

    # Advisory notes (INTEREST tags), if any
    interest_tags = sorted(
        {s.get("tag") for s in signals if s.get("kind") == "INTEREST" and s.get("tag")}
    )
    if interest_tags:
        lines += [
            "",
            f"**Advisor notes — interests detected:** {', '.join(interest_tags)}",
        ]

    # Optional confidence line
    if isinstance(confidence, (int, float)):
        lines += ["", f"_Summary confidence: {confidence:.2f}_"]

    # Sources
    if citations:
        lines += ["", "**Sources:**"]
        for c in citations:
            title = c.get("title", "Source")
            url = c.get("url", "")
            ts = c.get("publishedAt", "")
            # Keep raw URL; your UI can render it as a link
            lines.append(f"- {title} — {ts} — {url}")

    return "\n".join(lines)


def render_json(result: dict) -> str:
    return json.dumps(result, indent=2)


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


INTENT_SYSTEM = """You are the intent router for an advisor chatbot.
Return VALID JSON ONLY:
{"intent":"news_lookup|advisory_query|summarize|smalltalk|admin",
 "slots":{"entity":"<string or empty>","time_window":{"since_days":7}},
 "needs_clarification": false}
Rules:
- If the user asks 'recent news about X', intent=news_lookup; entity=X.
- If they ask for interests/opportunities/reinvestment, intent=advisory_query.
- If 'summarize ...', intent=summarize.
- If entity missing, set entity="" and needs_clarification=true.
- Default since_days=7 unless specified otherwise.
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


class Orchestrator:
    def __init__(self, mcp_cfg: dict, orch_cfg: dict, routes_cfg: dict, llm_cfg: dict):
        self.cfg, self.routes_cfg = orch_cfg, routes_cfg
        self.registry = MCPRegistry()
        # MCP servers
        for name, s in mcp_cfg.get("servers", {}).items():
            if not s.get("enabled", True):
                continue
            if s.get("transport") == "stdio":
                self.registry.register(name, s["cmd"], s.get("env"))
        # LLM
        self.llm = None
        if self.cfg.get("routing", {}).get("use_llm", True):
            try:
                self.llm = build_llm(llm_cfg)
            except Exception as e:
                print(f"[router] LLM unavailable: {e} (falling back to regex)")

    def start(self):
        self.registry.start_all()

    def stop(self):
        self.registry.stop_all()

    # MCP wrappers
    def retriever_search(self, entity: str, since_days: int, limit: int):
        method = self.cfg["tools"]["retriever"]["search"]
        return self.registry.call(
            "retriever",
            method,
            {"entity": entity, "since_days": since_days, "limit": limit},
        )

    def summarizer_summarize(self, docs: List[Dict[str, Any]], max_bullets: int):
        method = self.cfg["tools"]["summarizer"]["summarize"]
        return self.registry.call(
            "summarizer", method, {"docs": docs, "max_bullets": max_bullets}
        )

    def advisory_extract(self, summary: Dict[str, Any]):
        method = self.cfg["tools"]["advisory"]["extract_signals"]
        return self.registry.call("advisory", method, {"summary": summary})

    def handle(self, user_text: str) -> Dict[str, Any]:
        # 0) route with LLM, fallback to regex
        routed = None
        if self.llm:
            try:
                routed = llm_route(self.llm, user_text)
            except LLMError as e:
                print(f"[router-llm] {e}")
        if not routed:
            routed = route_intent_regex(user_text, self.routes_cfg)

        intent = routed.get("intent", "smalltalk")
        slots = routed.get("slots", {})
        entity = (slots.get("entity") or "").strip()
        since_days = int(
            slots.get("time_window", {}).get(
                "since_days", self.cfg["defaults"]["time_window_days"]
            )
        )
        limit = self.cfg["defaults"]["max_docs"]
        max_bullets = self.cfg["defaults"]["max_bullets"]

        if intent not in {"news_lookup", "advisory_query", "summarize"} or not entity:
            if routed.get("needs_clarification", False) or not entity:
                return {
                    "text": "Which person/company do you mean? (e.g., 'recent news about Jensen Huang, last 7 days')"
                }
            return {
                "text": "Try: 'recent news about <entity>' or 'interests about <entity>'"
            }

        # 1) retrieve (fake docs via MCP stub)
        docs = self.retriever_search(entity, since_days, limit)

        # 2) summarize
        summary = self.summarizer_summarize(docs, max_bullets=max_bullets)

        # 3) advisory tags
        signals = []
        try:
            signals = self.advisory_extract(summary)
        except MCPToolError as e:
            signals = [
                {
                    "kind": "INTEREST",
                    "tag": "(advisory unavailable)",
                    "confidence": 0.0,
                    "error": str(e),
                }
            ]

        # 4) response (no persistence/HITL yet)
        bullets = summary.get("bullets", [])
        citations = summary.get("citations", [])
        return {
            "intent": intent,
            "entity": entity,
            "bullets": bullets,
            "citations": citations,
            "signals": signals,
            "confidence": summary.get("confidence", None),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcp", default="../configs/mcp_servers.yaml")
    ap.add_argument("--orch", default="../configs/orchestrator.yaml")
    ap.add_argument("--routes", default="../configs/routes.yaml")
    ap.add_argument("--llm", default="../configs/llm.yaml")
    ap.add_argument("--prompt", default="recent news about Elon Musk?")
    ap.add_argument("--render", choices=["json", "chat"], default="json")  # <--- NEW
    args = ap.parse_args()

    mcp_cfg = load_yaml(args.mcp)
    orch_cfg = load_yaml(args.orch)
    routes_cfg = load_yaml(args.routes)
    llm_cfg = load_yaml(args.llm)

    orch = Orchestrator(mcp_cfg, orch_cfg, routes_cfg, llm_cfg)
    try:
        orch.start()
        result = orch.handle(args.prompt)
        print(render_chat(result) if args.render == "chat" else render_json(result))
    finally:
        orch.stop()


if __name__ == "__main__":
    sys.exit(main())
