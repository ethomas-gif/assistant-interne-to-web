from fastapi import HTTPException, status
from utils.mistral import (
    CallerCredentials,
    CallerNotAuthenticatedError,
    caller_credentials,
)


def require_caller() -> CallerCredentials:
    try:
        credentials = caller_credentials()
    except CallerNotAuthenticatedError as error:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "session_expired",
                "message": "Votre session a expiré. Rechargez la page pour vous reconnecter.",
            },
        ) from error
    if credentials is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail={"code": "session_expired", "message": "Connectez-vous via la passerelle de l’application."},
        )
    return credentials
