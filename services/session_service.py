from fastapi import HTTPException
from models.session import SessionCreateRequest, SessionResponse, new_session_id

# In-memory store — swap for a real DB in a later milestone.
_SESSIONS: dict[str, SessionResponse] = {}


def create_session(payload: SessionCreateRequest) -> SessionResponse:
    session_id = new_session_id()
    session = SessionResponse(
        session_id=session_id,
        mode=payload.mode,
        product_context=payload.product_context,
        customer_scenario=payload.customer_scenario,
        agent_name=payload.agent_name,
    )
    _SESSIONS[session_id] = session
    return session


def get_session(session_id: str) -> SessionResponse:
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def list_sessions() -> list[SessionResponse]:
    return list(_SESSIONS.values())