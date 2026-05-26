# RAG / modules / auth.py
"""Модуль авторизации для RAG API"""
import os

from fastapi import HTTPException


def validate_service_token(service_token: str):
    """Валидирует service_token для аутентификации между сервисами (service-to-service).

    Проверяет переданный токен на соответствие значению переменной окружения RAG_SERVICE_TOKEN.
    Если переменная окружения не задана, возвращает ошибку конфигурации (500).
    Если токен не совпадает, возвращает ошибку доступа (403).

    Args:
        service_token: Токен, переданный в заголовке запроса.

    Raises:
        HTTPException: 500, если RAG_SERVICE_TOKEN не настроен.
        HTTPException: 403, если переданный токен не совпадает с ожидаемым.
    """
    expected_token = os.getenv("RAG_SERVICE_TOKEN")  # Получаем эталонный токен из переменных окружения
    if not expected_token:
        raise HTTPException(status_code=500, detail="RAG_SERVICE_TOKEN not configured")
    if service_token != expected_token:
        raise HTTPException(status_code=403, detail="Invalid service token")