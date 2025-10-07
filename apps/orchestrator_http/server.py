from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from apps.orchestrator_http.comos_server import router as cosmos_router

from apps.common.paths import (
    CONFIG_DIR,
    PROJECT_ROOT,
    ensure_apps_in_path,
    get_config_path,
)

ensure_apps_in_path()

from orchestrator.app import Orchestrator, load_yaml  # noqa: E402

app = FastAPI(title="Demo Orchestrator v0:1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://ubs-fyp-frontend-cphgc2hafvgeepbh.southeastasia-01.azurewebsites.net",
        "https://ubs-fyp-frontend2.azurewebsites.net",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
print(f"[INFO] Project root: {PROJECT_ROOT}")
print(f"[INFO] Config directory: {CONFIG_DIR}")

# Verify configs exist
if not CONFIG_DIR.exists():
    raise FileNotFoundError(
        f"Config directory not found at {CONFIG_DIR}. Please check your setup."
    )

app.include_router(cosmos_router)

# Singletons (load YAML + start MCP servers once)
_mcp = load_yaml(get_config_path("mcp_servers.yaml"))
_orch = load_yaml(get_config_path("orchestrator.yaml"))
_routes = load_yaml(get_config_path("routes.yaml"))
_llm = load_yaml(get_config_path("llm.yaml"))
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
    return {"status": "healthy", "service": "Demo Orchestrator v0:1"}


@app.get("/")
def root():
    """Root endpoint"""
    return {"message": "Demo Orchestrator v0:1 API", "docs": "/docs"}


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
