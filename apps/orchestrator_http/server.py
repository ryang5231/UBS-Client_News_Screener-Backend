from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from apps.orchestrator.app import Orchestrator, load_yaml

app = FastAPI(title="Juskiwi Orchestrator")

CFG = Path.cwd() / "configs"

# Singletons (load YAML + start MCP servers once)
_mcp = load_yaml(CFG / "mcp_servers.yaml")
_orch = load_yaml(CFG / "orchestrator.yaml")
_routes = load_yaml(CFG / "routes.yaml")
_llm = load_yaml(CFG / "llm.yaml")
orch = Orchestrator(_mcp, _orch, _routes, _llm)
orch.start()


class ChatIn(BaseModel):
    text: str
    session_id: str = "demo"


class SessionIn(BaseModel):
    session_id: str = "demo"


@app.get("/health")
def health_check():
    """Health check endpoint for Azure Container Apps"""
    return {"status": "healthy", "service": "Juskiwi Orchestrator"}


@app.get("/")
def root():
    """Root endpoint"""
    return {"message": "Juskiwi Orchestrator API", "docs": "/docs"}


@app.post("/welcome")
def welcome(inp: SessionIn):
    """Get welcome message for a session - like in demo.ipynb"""
    return orch.welcome(session_id=inp.session_id)


@app.post("/chat")
def chat(inp: ChatIn):
    """Chat endpoint - handles user input and returns orchestrator response"""
    if not inp.text or not inp.text.strip():
        return orch.welcome(session_id=inp.session_id)

    return orch.invoke(inp.text, session_id=inp.session_id)


@app.post("/shutdown")
def shutdown():
    """Shutdown the orchestrator - stops MCP servers"""
    try:
        orch.stop()
        return {"status": "shutdown", "message": "Orchestrator stopped successfully"}
    except Exception as e:
        return {"status": "error", "message": f"Error during shutdown: {str(e)}"}
