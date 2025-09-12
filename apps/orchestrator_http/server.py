from fastapi import FastAPI
from orchestrator.app import Orchestrator, load_yaml
from pydantic import BaseModel

app = FastAPI(title="Juskiwi Orchestrator")

# Singletons (load YAML + start MCP servers once)
_mcp = load_yaml("../configs/mcp_servers.yaml")
_orch = load_yaml("../configs/orchestrator.yaml")
_routes = load_yaml("../configs/routes.yaml")
_llm = load_yaml("../configs/llm.yaml")
orch = Orchestrator(_mcp, _orch, _routes, _llm)
orch.start()


class ChatIn(BaseModel):
    text: str


@app.post("/chat")
def chat(inp: ChatIn):
    return orch.handle(inp.text)
