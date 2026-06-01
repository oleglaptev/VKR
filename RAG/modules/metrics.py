# RAG/modules/metrics.py
import json
import logging
import time
import threading
from pathlib import Path
from typing import Dict, Any, List
from collections import defaultdict
from collections import Counter

logger = logging.getLogger(__name__)

METRICS_DIR = Path("logs")
METRICS_FILE = METRICS_DIR / "rag_metrics.jsonl"
_lock = threading.Lock()

def init_metrics_dir() -> None:
    METRICS_DIR.mkdir(exist_ok=True)

def _calculate_heuristics(state: Dict[str, Any]) -> Dict[str, float]:
    """Лёгкие эвристики на основе текущего состояния (замена Ragas/DeepEval для старта)."""
    chunks = len(state.get("chunks", []))
    sources = len(state.get("sources", []))
    resp = state.get("final_response", "").strip()

    # 1. Context Precision (доля источников, попавших в финал)
    # Если источников нет, но ответ есть (например, приветствие) - ставим 1.0
    if not chunks:
        ctx_prec = 1.0 if len(resp) > 10 else 0.0
    else:
        cited_sources = sum(1 for s in sources if s.get("title", "") and s["title"] in resp)
        # Если LLM ответил, но не процитировал (например, это personal_data), считаем это нормой
        ctx_prec = cited_sources / len(sources) if sources else (1.0 if len(resp) > 50 else 0.0)

    # 2. Faithfulness (есть ли факты/цитаты, нет ли "не могу ответить")
    has_content = len(resp) > 50
    has_refusal = any(p in resp.lower() for p in ["не могу ответить", "нет информации", "обратитесь в hr"])
    has_citation = any(s.get("title", "") in resp for s in state.get("sources", []))
    faithfulness = 0.0
    if has_content and not has_refusal:
        faithfulness = 0.9 if (sources == 0 or has_citation) else 0.5

    # 3. Answer Relevance (ответ прямой, без лишних вопросов)
    is_direct = not resp.endswith("?") and len(resp.splitlines()) <= 15
    answer_rel = 0.8 if (has_content and is_direct) else 0.5

    return {
        "context_precision": round(ctx_prec, 3),
        "faithfulness": round(faithfulness, 3),
        "answer_relevance": round(answer_rel, 3)
    }

def log_metrics(state: Dict[str, Any]) -> None:
    """Атомарно записывает одну сессию в JSONL."""
    init_metrics_dir()

    start = state.get("_start_time", time.time())
    retrieval_ms = state.get("retrieval_latency_ms", 0)
    generation_ms = state.get("generation_latency_ms", 0)
    total_ms = (time.time() - start) * 1000

    metrics = _calculate_heuristics(state)
    resp = state.get("final_response", "")

    record = {
        "timestamp": time.time(),
        "iso_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "trace_id": state.get("trace_id", "unknown"),
        "query": state.get("query", "")[:300],
        "classification": state.get("classification", ""),
        "user_role": state.get("user_role", "employee"),
        "chunks_retrieved": len(state.get("chunks", [])),
        "unique_sources": len(state.get("sources", [])),
        "response_length": len(resp),
        "retrieval_ms": round(retrieval_ms, 2),
        "generation_ms": round(generation_ms, 2),
        "total_ms": round(total_ms, 2),
        **metrics,
        "error": state.get("error")
    }

    with _lock:
        with open(METRICS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

def load_metrics(hours: int = 24) -> List[Dict[str, Any]]:
    """Загружает метрики за последние N часов."""
    if not METRICS_FILE.exists():
        return []

    cutoff = time.time() - (hours * 3600)
    records = []
    with open(METRICS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                if rec.get("timestamp", 0) >= cutoff:
                    records.append(rec)
            except json.JSONDecodeError:
                continue
    return records

def get_summary(hours: int = 24) -> Dict[str, Any]:
    """Возвращает агрегированную статистику."""
    data = load_metrics(hours)
    if not data:
        return {"message": "Нет данных за период", "count": 0}

    n = len(data)
    classification_dist = dict(Counter(d["classification"] for d in data))
    return {
        "period_hours": hours,
        "total_queries": n,
        "avg_total_ms": round(sum(d["total_ms"] for d in data) / n, 2),
        "avg_context_precision": round(sum(d["context_precision"] for d in data) / n, 3),
        "avg_faithfulness": round(sum(d["faithfulness"] for d in data) / n, 3),
        "avg_answer_relevance": round(sum(d["answer_relevance"] for d in data) / n, 3),
        "errors_count": sum(1 for d in data if d.get("error")),
        "classification_dist": classification_dist,
    }