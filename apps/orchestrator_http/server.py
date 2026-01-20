from fastapi import FastAPI, Response, Cookie, Request, Query
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from datetime import datetime
import uuid
from apps.common.yaml_config import mcp_cfg, orch_cfg, routes_cfg, llm_cfg
from apps.common.enums import HitlDecision
from apps.orchestrator_http.cosmos_server import router as cosmos_router
import sys

from apps.common.paths import (
    CONFIG_DIR,
    PROJECT_ROOT,
    ensure_apps_in_path,
)
from apps.common.memory_session import get_session_manager

ensure_apps_in_path()

from orchestrator.app import Orchestrator  # noqa: E402

# --- Initialize app ---
app = FastAPI(title="Demo Orchestrator v0:2")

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
    expose_headers=["Set-Cookie"],
)
print(f"[INFO] Project root: {PROJECT_ROOT}")
print(f"[INFO] Config directory: {CONFIG_DIR}")

# --- Config directory validation ---
if not CONFIG_DIR.exists():
    raise FileNotFoundError(
        f"Config directory not found at {CONFIG_DIR}. Please check your setup."
    )

app.include_router(cosmos_router)

# --- Initialize orchestrator ---
_mcp = mcp_cfg
_orch = orch_cfg
_routes = routes_cfg
_llm = llm_cfg
orch = Orchestrator(_mcp, _orch, _routes, _llm)
orch.start()

# --- Session management ---
session_manager = get_session_manager(session_ttl_seconds=3600)


class ChatIn(BaseModel):
    text: str
    session_id: Optional[str] = None


class WelcomeIn(BaseModel):
    session_id: Optional[str] = None


class DecisionIn(BaseModel):
    session_id: str
    action: str  # 'save', 'edit'
    target_insight_id: str
    edit_instruction: str | None = None


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "Demo Orchestrator v0:2"}


@app.get("/")
def root():
    return {"message": "Demo Orchestrator v0:2 API", "docs": "/docs"}


@app.get("/session/info")
def get_session_info(session_id: Optional[str] = Cookie(None)):
    if not session_id:
        return {"error": "No session found", "has_session": False}

    metadata = session_manager.get_session_metadata(session_id)
    if not metadata:
        return {"error": "Session expired or invalid", "has_session": False}

    return {"has_session": True, **metadata}


@app.get("/session/history")
def get_session_history(session_id: Optional[str] = Cookie(None)):
    if not session_id:
        return {"error": "No session found", "history": []}

    history = session_manager.get_conversation_history(session_id)
    if history is None:
        return {"error": "Session expired or invalid", "history": []}

    return {"session_id": session_id, "history": history}


@app.post("/session/delete")
def delete_session(response: Response, session_id: Optional[str] = Cookie(None)):
    if session_id:
        session_manager.delete_session(session_id)
    response.delete_cookie(key="session_id")
    return {"message": "Session deleted successfully"}


@app.post("/welcome")
def welcome(
    inp: Optional[WelcomeIn] = None,
    response: Response = None,
    cookie_session_id: Optional[str] = Cookie(None, alias="session_id"),
):
    session_id = (inp.session_id if inp else None) or cookie_session_id

    if not session_id or not session_manager.session_exists(session_id):
        session_id = session_manager.create_session()
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            secure=True,
            samesite="none",
            max_age=3600,
            domain=None,
        )

    result = orch.welcome(session_id=session_id)

    if "response" in result:
        session_manager.add_message(
            session_id=session_id, role="assistant", content=result["response"]
        )

    return {**result, "session_id": session_id}


@app.post("/chat")
def chat(
    inp: ChatIn,
    response: Response,
    cookie_session_id: Optional[str] = Cookie(None, alias="session_id"),
):
    session_id = (inp.session_id if inp else None) or cookie_session_id

    if not session_id or not session_manager.session_exists(session_id):
        session_id = session_manager.create_session()
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            secure=True,
            samesite="none",
            max_age=3600,
            domain=None,
        )
    else:
        print(f"🔍 REUSING existing session: {session_id}")

    session_manager.add_message(session_id=session_id, role="user", content=inp.text)
    result = (
        orch.invoke(inp.text, session_id=session_id)
        if inp.text.strip()
        else orch.welcome(session_id=session_id)
    )

    if "response" in result:
        session_manager.add_message(
            session_id=session_id, role="assistant", content=result["response"]
        )

    return {**result, "session_id": session_id}


@app.post("/advisory/decision")
def advisory_decision(
    inp: DecisionIn,
    response: Response,
    cookie_session_id: Optional[str] = Cookie(None, alias="session_id"),
):
    # 1. Validate Session
    session_id = (inp.session_id if inp else "") or cookie_session_id

    try:
        if inp.action in {HitlDecision.SAVE.value, HitlDecision.RERUN.value}:
            # print("h", file=sys.stderr)
            if inp.action == HitlDecision.RERUN.value and not inp.edit_instruction:
                print("hello", file=sys.stderr)
                return {
                    "status": "error",
                    "detail": "no instruction when decided to hitl.edit",
                    "session_id": session_id,
                }
            result = orch.invoke(
                "bypass",
                session_id=session_id,
                hitl_decision=inp.action,
                hitl_instruction=inp.edit_instruction,
                target_insight_id=inp.target_insight_id,
            )
            if "reason" in result:
                return {
                    "status": "error",
                    "detail": "sent invalid hitl decision.",
                    "session_id": session_id,
                }
            else:
                if inp.action == HitlDecision.RERUN.value:
                    return {**result, "session_id": session_id}
                return {"status": "ok", "session_id": session_id}
        else:
            session_manager.add_message(
                session_id=session_id or "",
                role="assistant",
                content="Invalid HITL decision.",
            )
            return {
                "status": "error",
                "detail": "sent invalid hitl decision.",
                "session_id": session_id,
            }

    except Exception as e:
        print(f"[ERROR] Failed to persist decision: {e}", file=sys.stderr)
        return {"status": "error", "detail": f"{e}", "session_id": session_id}


@app.post("/notify")
async def notify(request: Request):
    """
    Called by Azure Function when new articles are detected.
    Stores notification persistently in Cosmos DB ("notifications" container).
    """
    data = await request.json()
    person = data.get("person")
    message = data.get("message", f"New articles available for {person}")
    timestamp = data.get("timestamp", datetime.utcnow().isoformat())

    if not person:
        return {"status": "error", "message": "Missing 'person' field"}

    notification_id = f"notify-{uuid.uuid4()}"
    notification_doc = {
        "id": notification_id,
        "person": person,
        "message": message,
        "timestamp": timestamp,
        "readers": [],
    }

    try:
        orch.storage.save_to_container([notification_doc], "notifications")
        orch.logger.log(
            level="INFO",
            event="notify_saved",
            intent="notify",
            entity=person,
            meta={"message": message, "timestamp": timestamp},
        )
    except Exception as e:
        orch.logger.log(
            level="ERROR",
            event="notify_save_failed",
            intent="notify",
            entity=person,
            error=str(e),
        )
        return {"status": "error", "detail": str(e)}

    return {"status": "ok", "message": f"Notification stored for {person}"}


@app.get("/notifications")
async def get_notifications(
    client_id: str = Query(..., description="Unique client ID"),
):
    """
    Fetch all unseen notifications for this client.
    Queries Cosmos DB ("notifications" container).
    """
    try:
        all_notifications = orch.storage.query_container("notifications")
    except Exception as e:
        return {"status": "error", "message": f"Failed to fetch notifications: {e}"}

    unseen = [
        {
            "id": n.get("id"),
            "person": n.get("person"),
            "message": n.get("message"),
            "timestamp": n.get("timestamp"),
        }
        for n in all_notifications
        if client_id not in (n.get("readers") or [])
    ]

    return {"count": len(unseen), "notifications": unseen}


@app.post("/notifications/mark-read")
async def mark_read(request: Request):
    """
    Marks selected notifications as read for this client.
    Updates 'readers' array in Cosmos DB.
    """
    data = await request.json()
    client_id = data.get("client_id")
    ids = data.get("ids", [])

    if not client_id or not isinstance(ids, list):
        return {"status": "error", "message": "Invalid request body"}

    try:
        # Fetch notifications, mark as read, re-save
        all_notifications = orch.storage.query_container("notifications")
        updated = 0
        for n in all_notifications:
            if n.get("id") in ids:
                readers = n.get("readers", [])
                if client_id not in readers:
                    readers.append(client_id)
                    n["readers"] = readers
                    orch.storage.save_to_container(
                        [n], "notifications", check_duplicate=False
                    )
                    updated += 1

        return {"status": "ok", "message": f"Marked {updated} notifications as read"}
    except Exception as e:
        return {"status": "error", "message": f"Failed to mark read: {e}"}


@app.post("/shutdown")
def shutdown():
    try:
        orch.stop()
        return {"status": "shutdown", "message": "Orchestrator stopped successfully"}
    except Exception as e:
        return {"status": "error", "message": f"Error during shutdown: {str(e)}"}
