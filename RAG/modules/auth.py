import os
import hmac
from fastapi import HTTPException, Header, Depends


def validate_service_token(service_token: str) -> bool:
    """
    Валидирует service_token через HMAC-сравнение (timing-safe).

    Args:
        service_token: Токен из заголовка X-Service-Token

    Raises:
        HTTPException: 500 если токен не настроен, 403 если неверный
    """
    expected_token = os.getenv("RAG_SERVICE_TOKEN")
    if not expected_token:
        raise HTTPException(
            status_code=500,
            detail="RAG_SERVICE_TOKEN not configured in environment"
        )

    # hmac.compare_digest сравнивает за константное время
    # независимо от позиции первого несовпадения
    if not hmac.compare_digest(service_token, expected_token):
        raise HTTPException(
            status_code=403,
            detail="Invalid service token"
        )
    return True


# Dependency для FastAPI endpoints
async def require_service_token(
        x_service_token: str = Header(..., alias="X-Service-Token")
) -> str:
    """
    FastAPI dependency для автоматической валидации токена в заголовке.

    Использование в endpoint:
        @router.post("/endpoint")
        async def endpoint(token: str = Depends(require_service_token)):
            # token уже проверен
    """
    validate_service_token(x_service_token)
    return x_service_token