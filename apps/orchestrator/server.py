# Import our path utilities
from apps.common.paths import ensure_apps_in_path
from apps.common.yaml_config import mcp_cfg, orch_cfg, routes_cfg, llm_cfg
from fastapi import FastAPI
from orchestrator.app import Orchestrator
from pydantic import BaseModel

# Ensure apps directory is in Python path
ensure_apps_in_path()

app = FastAPI(title="Demo Orchestrator v0:1")
_mcp = mcp_cfg
_orch = orch_cfg
_routes = routes_cfg
_llm = llm_cfg
orch = Orchestrator(_mcp, _orch, _routes, _llm)
orch.start()


class ChatIn(BaseModel):
    text: str
    session_id: str = "default"


@app.post("/chat")
def chat(inp: ChatIn):
    return orch.invoke(inp.text, session_id=inp.session_id)
