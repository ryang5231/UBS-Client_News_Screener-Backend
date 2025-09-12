from fastapi import FastAPI
from orchestrator.graph_app import OrchestratorGraph, load_yaml
from pydantic import BaseModel

app = FastAPI(title="Demo Orchestrator v0:1")
_mcp = load_yaml("../configs/mcp_servers.yaml")
_orch = load_yaml("../configs/orchestrator.yaml")
_routes = load_yaml("../configs/routes.yaml")
_llm = load_yaml("../configs/llm.yaml")
graph = OrchestratorGraph(_mcp, _orch, _routes, _llm)
graph.start()


class ChatIn(BaseModel):
    text: str
    session_id: str = "default"


@app.post("/chat")
def chat(inp: ChatIn):
    return graph.invoke(inp.text, session_id=inp.session_id)
