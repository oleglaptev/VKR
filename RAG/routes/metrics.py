# RAG/routes/metrics.py
'''
from typing import Optional

from fastapi import APIRouter, Query

from modules.auth import validate_service_token
from modules.metrics import get_metrics_summary

router = APIRouter(prefix="/rag/metrics", tags=["Metrics"])

@router.get("/summary")
def metrics_summary(
    hours: int = Query(24, ge=1, le=168),  # От 1 часа до недели
    service_token: Optional[str] = None
):
    """Получить сводные метрики за период.
    Требует service_token если настроен в env.
    """
    if service_token:
        validate_service_token(service_token)
    return get_metrics_summary(hours)

@router.get("/health")
def metrics_health():
    """Проверка доступности модуля метрик."""
    from pathlib import Path
    db_exists = Path("/app/metrics/rag_metrics.db").exists()
    return {"status": "ok", "db_initialized": db_exists}
'''