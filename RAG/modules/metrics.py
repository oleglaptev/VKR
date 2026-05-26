# RAG/modules/metrics.py
'''
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

METRICS_DB = Path("/app/metrics/rag_metrics.db")


@contextmanager
def get_metrics_db():
    """Контекстный менеджер для безопасного доступа к БД метрик."""
    METRICS_DB.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(str(METRICS_DB), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_metrics_schema():
    """Создаёт таблицы для хранения метрик (вызывать при старте)."""
    with get_metrics_db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            query TEXT NOT NULL,
            user_role TEXT,
            classification TEXT,
            chunks_retrieved INTEGER DEFAULT 0,
            response_length INTEGER DEFAULT 0,
            retrieval_latency_ms REAL,
            generation_latency_ms REAL,
            total_latency_ms REAL,
            context_precision REAL,
            faithfulness_score REAL,
            answer_relevance REAL,
            error_message TEXT,
            timestamp REAL NOT NULL
        )""")
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_timestamp 
                       ON query_logs(timestamp)""")
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_trace 
                       ON query_logs(trace_id)""")
        conn.commit()
    logger.info("Schema метрик инициализирована: %s", METRICS_DB)


def log_query_metrics(
        trace_id: str,
        query: str,
        user_role: str,
        classification: str,
        chunks_retrieved: int,
        response_length: int,
        retrieval_ms: float,
        generation_ms: float,
        total_ms: float,
        context_precision: Optional[float] = None,
        faithfulness: Optional[float] = None,
        answer_relevance: Optional[float] = None,
        error: Optional[str] = None
):
    """Записывает метрики одного запроса в БД."""
    with get_metrics_db() as conn:
        conn.execute("""
            INSERT INTO query_logs VALUES (
                NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            trace_id, query, user_role, classification,
            chunks_retrieved, response_length,
            retrieval_ms, generation_ms, total_ms,
            context_precision, faithfulness, answer_relevance,
            error, time.time()
        ))
        conn.commit()


def get_metrics_summary(hours: int = 24) -> Dict[str, Any]:
    """Возвращает агрегированные метрики за последние N часов."""
    cutoff = time.time() - (hours * 3600)
    with get_metrics_db() as conn:
        # Общая статистика
        total = conn.execute("""
            SELECT COUNT(*) as cnt,
                   AVG(total_latency_ms) as avg_latency,
                   AVG(context_precision) as avg_precision,
                   AVG(faithfulness_score) as avg_faith
            FROM query_logs 
            WHERE timestamp > ? AND error_message IS NULL
        """, (cutoff,)).fetchone()

        # Статистика по классификациям
        by_class = conn.execute("""
            SELECT classification, COUNT(*) as cnt,
                   AVG(total_latency_ms) as avg_latency
            FROM query_logs 
            WHERE timestamp > ?
            GROUP BY classification
        """, (cutoff,)).fetchall()

        # Топ медленных запросов
        slow_queries = conn.execute("""
            SELECT query, total_latency_ms, classification
            FROM query_logs 
            WHERE timestamp > ? AND error_message IS NULL
            ORDER BY total_latency_ms DESC
            LIMIT 5
        """, (cutoff,)).fetchall()

        return {
            "period_hours": hours,
            "total_queries": total["cnt"] or 0,
            "avg_latency_ms": round(total["avg_latency"] or 0, 2),
            "avg_context_precision": round(total["avg_precision"] or 0, 3),
            "avg_faithfulness": round(total["avg_faith"] or 0, 3),
            "by_classification": [dict(r) for r in by_class],
            "slowest_queries": [dict(r) for r in slow_queries]
        }

'''