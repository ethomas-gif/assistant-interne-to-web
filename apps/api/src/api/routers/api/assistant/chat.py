from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, StringConstraints
from utils.mistral import CallerCredentials

from api.assistant_service import (
    ActionBlockedError,
    AssistantBusyError,
    AssistantRunError,
    ConnectorSignInRequiredError,
    ask_assistant,
)
from api.security import require_caller

router = APIRouter()

Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
SessionId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class ChatRequest(BaseModel):
    message: Message
    session_id: SessionId | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    session_id: str


@router.post("", operation_id="ask_assistant", summary="Ask the read-only internal assistant")
async def chat(
    request: ChatRequest,
    credentials: Annotated[CallerCredentials, Depends(require_caller)],
) -> ChatResponse:
    try:
        result = await ask_assistant(request.message, request.session_id, credentials)
    except ConnectorSignInRequiredError as error:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail={
                "code": "connector_sign_in_required",
                "message": "Connectez les sources Google demandées dans Mistral Studio, puis relancez votre question.",
                "connectors": list(error.connectors),
            },
        ) from error
    except ActionBlockedError as error:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail={
                "code": "action_blocked",
                "message": "Cette action n’est pas autorisée : l’assistant est strictement en lecture seule.",
            },
        ) from error
    except AssistantBusyError as error:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail={"code": "turn_in_progress", "message": "Une réponse est déjà en cours pour cette conversation."},
        ) from error
    except AssistantRunError as error:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            detail={
                "code": "assistant_unavailable",
                "message": "L’assistant n’a pas pu répondre. Réessayez dans quelques instants.",
            },
        ) from error
    return ChatResponse(answer=result.answer, sources=list(result.sources), session_id=result.session_id)
