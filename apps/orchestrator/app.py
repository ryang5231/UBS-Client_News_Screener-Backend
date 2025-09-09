import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml
from orchestrator.mcp_client import MCPRegistry, MCPToolError


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def route_intent(user_text: str, routes_cfg: dict) -> dict:
    text = user_text.lower()
    for intent in routes_cfg.get("intents", []):
        if any(p in text for p in intent.get("patterns", [])):
            # very light slot extraction: "about <X>" or last capitalized span
            m = re.search(r"about ([A-Za-z0-9 .,'-]+)\??", user_text, re.IGNORECASE)
            entity = m.group(1).strip() if m else None
            return {"intent": intent["name"], "entity": entity}
    return {"intent": "smalltalk", "entity": None}


class Orchestrator:
    def __init__(self, mcp_cfg: dict, orch_cfg: dict, routes_cfg: dict):
        self.mcp_cfg, self.cfg, self.routes = mcp_cfg, orch_cfg, routes_cfg
        self.registry = MCPRegistry()
        self._register_mcp()

    def _register_mcp(self):
        for name, s in self.mcp_cfg.get("servers", {}).items():
            if not s.get("enabled", True):
                continue
            if s.get("transport") != "stdio":
                print(f"[warn] unsupported transport '{s.get('transport')}' for {name}")
                continue
            self.registry.register(name, s["cmd"], s.get("env"))

    def start(self):
        self.registry.start_all()

    def stop(self):
        self.registry.stop_all()

    # wrappers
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

    # core flow
    def handle(self, text: str) -> Dict[str, Any]:
        r = route_intent(text, self.routes)
        if (
            r["intent"] not in {"news_lookup", "advisory_query", "summarize"}
            or not r["entity"]
        ):
            return {
                "text": "Try: 'recent news about <entity>' or 'interests about <entity>'"
            }
        entity = r["entity"]
        since_days = self.cfg["defaults"]["time_window_days"]
        limit = self.cfg["defaults"]["max_docs"]
        max_bullets = self.cfg["defaults"]["max_bullets"]

        # retrieve
        docs = self.retriever_search(entity, since_days, limit)

        # summarize
        summary = self.summarizer_summarize(docs, max_bullets=max_bullets)

        # advisory (optional on news flow; required on advisory_query)
        signals = []
        if r["intent"] in {"advisory_query", "news_lookup"}:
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

        # respond (persistence/HITL will be added later)
        bullets = summary.get("bullets", [])
        citations = summary.get("citations", [])
        return {
            "entity": entity,
            "intent": r["intent"],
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
    ap.add_argument("--prompt", default="recent news about Elon Musk?")
    args = ap.parse_args()

    mcp_cfg = load_yaml(args.mcp)
    orch_cfg = load_yaml(args.orch)
    routes_cfg = load_yaml(args.routes)
    orch = Orchestrator(mcp_cfg, orch_cfg, routes_cfg)
    try:
        orch.start()
        out = orch.handle(args.prompt)
        print(json.dumps(out, indent=2))
    finally:
        orch.stop()


if __name__ == "__main__":
    sys.exit(main())
