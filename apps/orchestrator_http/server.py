from fastapi import FastAPI, Response, Cookie
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from apps.orchestrator_http.cosmos_server import router as cosmos_router

from apps.common.paths import (
    CONFIG_DIR,
    PROJECT_ROOT,
    ensure_apps_in_path,
    get_config_path,
)
from apps.common.memory_session import get_session_manager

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

# Initialize session manager (1 hour TTL)
session_manager = get_session_manager(session_ttl_seconds=3600)


class ChatIn(BaseModel):
    text: str


@app.get("/health")
def health_check():
    """Health check endpoint for Azure Container Apps"""
    return {"status": "healthy", "service": "Demo Orchestrator v0:1"}


@app.get("/")
def root():
    """Root endpoint"""
    return {"message": "Demo Orchestrator v0:1 API", "docs": "/docs"}


@app.get("/session/info")
def get_session_info(session_id: Optional[str] = Cookie(None)):
    """Get information about the current session"""
    if not session_id:
        return {"error": "No session found", "has_session": False}

    metadata = session_manager.get_session_metadata(session_id)
    if not metadata:
        return {"error": "Session expired or invalid", "has_session": False}

    return {"has_session": True, **metadata}


@app.get("/session/history")
def get_session_history(session_id: Optional[str] = Cookie(None)):
    """Get conversation history for the current session"""
    if not session_id:
        return {"error": "No session found", "history": []}

    history = session_manager.get_conversation_history(session_id)
    if history is None:
        return {"error": "Session expired or invalid", "history": []}

    return {"session_id": session_id, "history": history}


@app.post("/session/delete")
def delete_session(response: Response, session_id: Optional[str] = Cookie(None)):
    """Delete the current session and clear cookie"""
    if session_id:
        session_manager.delete_session(session_id)

    # Clear the cookie
    response.delete_cookie(key="session_id")

    return {"message": "Session deleted successfully"}


@app.post("/welcome")
def welcome(response: Response, session_id: Optional[str] = Cookie(None)):
    """Get welcome message - creates session if needed"""
    # Create session if doesn't exist
    if not session_id or not session_manager.session_exists(session_id):
        session_id = session_manager.create_session()
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            secure=False,
            samesite="lax",
            max_age=3600,
        )

    result = orch.welcome(session_id=session_id)

    # Store welcome message in history
    if "response" in result:
        session_manager.add_message(
            session_id=session_id, role="assistant", content=result["response"]
        )

    return {**result, "session_id": session_id}


@app.post("/chat")
def chat(inp: ChatIn, response: Response, session_id: Optional[str] = Cookie(None)):
    """Chat endpoint - handles user input and returns orchestrator response"""
    # Create session if doesn't exist
    if not session_id or not session_manager.session_exists(session_id):
        session_id = session_manager.create_session()
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            secure=False,
            samesite="lax",
            max_age=3600,
        )

    # Store user message
    session_manager.add_message(session_id=session_id, role="user", content=inp.text)

    # Get response
    if not inp.text or not inp.text.strip():
        result = orch.welcome(session_id=session_id)
    else:
        result = orch.invoke(inp.text, session_id=session_id)

    # Store assistant response
    if "response" in result:
        session_manager.add_message(
            session_id=session_id, role="assistant", content=result["response"]
        )

    return {**result, "session_id": session_id}


@app.post("/shutdown")
def shutdown():
    """Shutdown the orchestrator - stops MCP servers"""
    try:
        orch.stop()
        return {"status": "shutdown", "message": "Orchestrator stopped successfully"}
    except Exception as e:
        return {"status": "error", "message": f"Error during shutdown: {str(e)}"}
