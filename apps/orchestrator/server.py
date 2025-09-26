# Import our path utilities
from common.paths import ensure_apps_in_path, get_config_path
from fastapi import FastAPI
from orchestrator.app import Orchestrator, load_yaml
from pydantic import BaseModel

# Ensure apps directory is in Python path
ensure_apps_in_path()

app = FastAPI(title="Demo Orchestrator v0:1")
_mcp = load_yaml(get_config_path("mcp_servers.yaml"))
_orch = load_yaml(get_config_path("orchestrator.yaml"))
_routes = load_yaml(get_config_path("routes.yaml"))
_llm = load_yaml(get_config_path("llm.yaml"))
orch = Orchestrator(_mcp, _orch, _routes, _llm)
orch.start()


class ChatIn(BaseModel):
    text: str
    session_id: str = "default"


@app.post("/chat")
def chat(inp: ChatIn):
    return orch.invoke(inp.text, session_id=inp.session_id)
