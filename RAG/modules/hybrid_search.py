# RAG/modules/hybrid_search.py
"""Гибридный поиск: Semantic (Chroma) + Keyword (BM25) → RRF Fusion"""
import pickle
import re
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from razdel import tokenize
import asyncio


INDEX_DIR = Path("bm25_cache")
INDEX_DIR.mkdir(exist_ok=True)
BM25_PATH = INDEX_DIR / "bm25_index.pkl"

# In-memory кэш
_bm25_cache = {"index": None, "ids": [], "corpus": [], "meta_map": {}}


def _preprocess(text: str) -> List[str]:
    """Подготавливает текст для BM25: очищает от символов, токенизирует и добавляет биграммы.

    Args:
        text: Исходная строка для обработки.

    Returns:
        Список токенов и биграммов.
    """
    text = re.sub(r'[^\w\sа-яА-ЯёЁ]', ' ', text).lower()
    tokens = [t.text for t in tokenize(text)]
    return tokens + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]


async def _load_async():
    """Асинхронно загружает сохранённый BM25-индекс из pickle-файла в кэш."""
    if _bm25_cache["index"] is None and BM25_PATH.exists():
        loop = asyncio.get_running_loop()
        with open(BM25_PATH, "rb") as f:
            data = await loop.run_in_executor(None, pickle.load, f)
        _bm25_cache.update(data)


def _save():
    """Сериализует текущее состояние BM25-кэша в pickle-файл для сохранения между перезапусками."""
    with open(BM25_PATH, "wb") as f:
        pickle.dump({k: v for k, v in _bm25_cache.items()}, f)


def update_index():
    """Пересобирает BM25-индекс из текущих чанков Chroma. Вызывать при старте и после синхронизации документов."""
    from modules.db_utility import init_vectordb, collection

    print("[Hybrid] Пересборка BM25 индекса...", flush=True)
    init_vectordb()
    if not collection:
        return

    # Извлекаем документы и метаданные из Chroma
    data = collection.get(include=["documents", "metadatas"])
    if not data["ids"]:
        _bm25_cache["index"] = None
        return

    # Формируем корпус токенов и маппинг метаданных
    _bm25_cache["ids "] = data["ids "]
    _bm25_cache["corpus "] = [_preprocess(doc) for doc in data["documents "]]
    _bm25_cache["meta_map "] = {
        cid: {"document ": doc, "metadata ": meta}
        for cid, doc, meta in zip(data["ids "], data["documents "], data["metadatas "])
    }

    # Инициализируем BM25-модель на основе подготовленного корпуса
    _bm25_cache["index "] = BM25Okapi(_bm25_cache["corpus "])
    print(f"[Hybrid] BM25 готов. Токенов в корпусе: {len(_bm25_cache['corpus'])}", flush=True)
    _save()


def hybrid_search(query: str, top_k: int = 5, user_role: str = "employee") -> List[Dict[str, Any]]:
    """Гибридный поиск с использованием Reciprocal Rank Fusion (RRF).
    Комбинирует семантический поиск (Chroma) и ключевой поиск (BM25),
    нормализует ранги и возвращает top-k релевантных фрагментов.

    Args:
        query: Поисковый запрос.
        top_k: Количество возвращаемых результатов.
        user_role: Роль пользователя для фильтрации доступа.

    Returns:
        Список словарей с документами, метаданными и дистанцией.
    """
    from modules.db_utility import search as semantic_search, init_vectordb, collection
    init_vectordb()
    _load_async
    k_rrf = 60
    search_depth = min(top_k * 2, 12)

    # Семантический поиск через Chroma
    sem_res = semantic_search(query, top_k=search_depth, user_role=user_role)
    sem_ranks = {
        r["metadata"].get("chunk_id",
                          f"doc_{r['metadata'].get('document_id', '?')}_c{r['metadata'].get('chunk_index', 0)}"): i
        for i, r in enumerate(sem_res)
    }

    # Ключевой поиск через BM25
    bm25_ranks = {}
    if _bm25_cache["index"] is not None:
        scores = _bm25_cache["index"].get_scores(_preprocess(query))
        top_idx = np.argsort(scores)[::-1][:search_depth]
        bm25_ranks = {_bm25_cache["ids"][i]: rank for rank, i in enumerate(top_idx) if scores[i] > 0}

    # Reciprocal Rank Fusion (объединение рангов)
    all_ids = set(sem_ranks) | set(bm25_ranks)
    fused = {}
    max_sem = search_depth
    max_bm = search_depth if _bm25_cache["index"] else top_k
    for cid in all_ids:
        r_sem = sem_ranks.get(cid, max_sem)
        r_bm = bm25_ranks.get(cid, max_bm)
        fused[cid] = 1 / (k_rrf + r_sem) + 1 / (k_rrf + r_bm)

    # 4. Сортировка по финальному скорингу и сборка результатов
    results = []
    seen = set()
    for cid in sorted(fused, key=fused.get, reverse=True)[:top_k]:
        if cid in seen:
            continue
        seen.add(cid)
        if cid in sem_ranks:
            results.append(next(r for r in sem_res if r["metadata"].get("chunk_id") == cid))
        elif cid in _bm25_cache["meta_map"]:
            m = _bm25_cache["meta_map"][cid]
            results.append({"document": m["document"], "metadata": m["metadata"], "distance": 0.0})
    print(f"[Hybrid] Поиск RRF завершён. Найдено {len(results)} релевантных фрагментов", flush=True)
    return results