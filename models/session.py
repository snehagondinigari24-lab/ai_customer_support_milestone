from pydantic import BaseModel
from enum import Enum
from typing import Optional
import uuid


class InteractionMode(str, Enum):
    SIMULATOR = "simulator"
    MANUAL = "manual"
    REPLAY = "replay"


class SessionCreateRequest(BaseModel):
    mode: InteractionMode
    product_context: str
    customer_scenario: str
    agent_name: Optional[str] = None


class SessionResponse(BaseModel):
    session_id: str
    mode: InteractionMode
    product_context: str
    customer_scenario: str
    agent_name: Optional[str]
    status: str = "created"


def new_session_id() -> str:
    return str(uuid.uuid4())