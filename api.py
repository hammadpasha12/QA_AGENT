import uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.types import Command

from main import graph

app = FastAPI(title="QA Pipeline API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_HTML = Path(__file__).parent / "index.html"


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return _HTML.read_text(encoding="utf-8")


class StartSessionRequest(BaseModel):
    prd_text: str
    session_id: str | None = None


class ReviewRequest(BaseModel):
    decision: str  # "approve" / "yes" / "y" / "ok"  or feedback text


# ── helpers ───────────────────────────────────────────────────────────────────

def _config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def _serialize(session_id: str, values: dict, next_nodes: tuple) -> dict:
    is_done = not next_nodes
    approved = values.get("approved", False)

    if is_done and approved:
        status = "approved"
    elif is_done:
        status = "done"
    else:
        status = "pending_review"

    return {
        "session_id": session_id,
        "status": status,
        "test_cases": values.get("test_cases", ""),
        "requirements": values.get("requirements", ""),
        "user_flows": values.get("user_flows", ""),
        "risk_strategy": values.get("risk_strategy", ""),
    }


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.post("/sessions", status_code=201)
def start_session(req: StartSessionRequest):
    """
    Start a new QA pipeline run.

    Pass an optional `session_id` to resume a previous run or to use a
    client-supplied identifier.  A UUID is generated when omitted.

    The call blocks until the graph pauses at the human-review interrupt,
    then returns the generated test cases with status "pending_review".
    """
    session_id = req.session_id or str(uuid.uuid4())
    config = _config(session_id)

    graph.invoke(
        {
            "prd_input":      req.prd_text,
            "requirements":   "",
            "user_flows":     "",
            "risk_strategy":  "",
            "test_cases":     "",
            "human_feedback": "",
            "approved":       False,
        },
        config,
    )

    state = graph.get_state(config)
    return _serialize(session_id, state.values, state.next)


@app.post("/sessions/{session_id}/review")
def submit_review(session_id: str, req: ReviewRequest):
    """
    Submit a human-review decision.

    * `decision = "approve"` (or "yes" / "y" / "ok") → graph ends, status becomes "approved".
    * Any other text is treated as revision feedback → graph re-runs test-case
      generation and pauses again with status "pending_review".
    """
    config = _config(session_id)
    state = graph.get_state(config)

    if not state.values:
        raise HTTPException(status_code=404, detail="Session not found.")
    if not state.next:
        raise HTTPException(status_code=400, detail="Session is already complete.")
    if "human_review" not in state.next:
        raise HTTPException(status_code=400, detail="Session is not awaiting review.")

    graph.invoke(Command(resume=req.decision), config)

    state = graph.get_state(config)
    return _serialize(session_id, state.values, state.next)


@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    """Return the current state of a session without advancing it."""
    config = _config(session_id)
    state = graph.get_state(config)

    if not state.values:
        raise HTTPException(status_code=404, detail="Session not found.")

    return _serialize(session_id, state.values, state.next)
