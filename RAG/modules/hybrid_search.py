# RAG/modules/hybrid_search.py
"""Гибридный поиск: Semantic (Chroma) + Keyword (BM25) → RRF Fusion"""
import asyncio
import logging
import pickle
import re
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from rank_bm25 import BM25Okapi
from razdel import tokenize

logger = logging.getLogger(__name__)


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
    # Добавляем биграммы для улучшения поиска по словосочетаниям
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    logger.debug("Токенизация: %d токенов, %d биграмм", len(tokens), len(bigrams))
    return tokens + bigrams


async def _load_async():
    """Асинхронно загружает сохранённый BM25-индекс из pickle-файла в кэш."""
    if _bm25_cache["index"] is None and BM25_PATH.exists():
        logger.debug("Загрузка BM25-индекса из файла: %s", BM25_PATH)
        try:
            loop = asyncio.get_running_loop()
            with open(BM25_PATH, "rb") as f:
                data = await loop.run_in_executor(None, pickle.load, f)
            _bm25_cache.update(data)
            logger.info("BM25-индекс загружен: %d документов в кэше", len(_bm25_cache.get("ids", [])))
        except Exception as e:
            logger.warning("Ошибка загрузки BM25-индекса: %s", e)
    else:
        if _bm25_cache["index"] is not None:
            logger.debug("BM25-индекс уже в памяти, загрузка пропущена")
        else:
            logger.debug("Файл индекса не найден: %s", BM25_PATH)


def _save():
    """Сериализует текущее состояние BM25-кэша в pickle-файл для сохранения между перезапусками."""
    try:
        logger.debug("Сохранение BM25-индекса в файл: %s", BM25_PATH)
        with open(BM25_PATH, "wb") as f:
            pickle.dump({k: v for k, v in _bm25_cache.items()}, f)
        logger.info("BM25-индекс сохранён (%d документов)", len(_bm25_cache.get("ids", [])))
    except Exception as e:
        logger.error("Ошибка сохранения BM25-индекса: %s", e)


def update_index():
    """Пересобирает BM25-индекс из текущих чанков Chroma. Вызывать при старте и после синхронизации документов."""
    from modules.db_utility import init_vectordb, collection

    logger.info("Начало пересборки BM25-индекса...")
    init_vectordb()

    if not collection:
        logger.warning("Коллекция Chroma не инициализирована, пересборка индекса пропущена")
        return

    # Извлекаем документы и метаданные из Chroma
    logger.debug("Извлечение документов из коллекции Chroma...")
    data = collection.get(include=["documents", "metadatas"])
    total_ids = len(data.get("ids", []))
    logger.info("📊 В коллекции Chroma: %d чанков", total_ids)
    if total_ids > 0:
        # Показываем распределение по is_latest
        latest_count = sum(1 for m in data.get("metadatas", []) if m and m.get("is_latest"))
        logger.info("📊 Из них с is_latest=True: %d", latest_count)

    if not data.get("ids"):
        logger.warning("Коллекция пуста, очищаем BM25-кэш. "
                       "Документы будут проиндексированы после sync.")
        _bm25_cache["index"] = None
        _bm25_cache["ids"] = []
        _bm25_cache["corpus"] = []
        _bm25_cache["meta_map"] = {}
        _save()
        return

    logger.info("Обработка %d документов для BM25-индекса", len(data["ids"]))

    # Формируем корпус токенов и маппинг метаданных
    logger.debug("Токенизация корпуса документов...")
    _bm25_cache["ids"] = data["ids"]
    _bm25_cache["corpus"] = [_preprocess(doc) for doc in data["documents"]]
    _bm25_cache["meta_map"] = {
        cid: {"document": doc, "metadata": meta}
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
    }

    # Инициализируем BM25-модель на основе подготовленного корпуса
    logger.debug("Инициализация BM25Okapi модели...")
    _bm25_cache["index"] = BM25Okapi(_bm25_cache["corpus"])

    total_tokens = sum(len(tokens) for tokens in _bm25_cache["corpus"])
    logger.info("BM25-индекс готов: %d документов, ~%d токенов в корпусе",
               len(_bm25_cache["corpus"]), total_tokens)

    _save()


async def hybrid_search(query: str, top_k: int = 5, user_role: str = "employee") -> List[Dict[str, Any]]:
    from modules.db_utility import search as semantic_search, init_vectordb
    logger.debug("Запуск гибридного поиска: запрос='%s...', top_k=%d, роль=%s",
                 query[:50], top_k, user_role)
    init_vectordb()

    # ✅ НОВОЕ: ленивая инициализация BM25
    # Если индекс пустой, но в коллекции есть документы — строим его на лету
    if _bm25_cache["index"] is None:
        logger.warning("⚠️ BM25-индекс не в памяти, пытаемся восстановить...")
        # Сначала пробуем загрузить из файла
        await _load_async()

        # Если всё равно пусто — перестраиваем из Chroma
        if _bm25_cache["index"] is None:
            try:
                logger.info("🔄 Запуск per-request rebuild BM25-индекса...")
                update_index()
                if _bm25_cache["index"] is not None:
                    logger.info("✅ BM25-индекс успешно восстановлен на лету")
                else:
                    logger.warning("❌ BM25-индекс не удалось построить (коллекция, вероятно, пуста)")
            except Exception as e:
                logger.error("Ошибка при rebuild BM25: %s", e, exc_info=True)
    else:
        logger.debug("BM25-индекс в памяти: %d документов", len(_bm25_cache.get("ids", [])))

    k_rrf = 60
    search_depth = min(top_k * 2, 12)
    logger.debug("Параметры RRF: k=%d, search_depth=%d", k_rrf, search_depth)

    # 1. Семантический поиск через Chroma
    logger.debug("Выполнение семантического поиска (Chroma)...")
    sem_res = semantic_search(query, top_k=search_depth, user_role=user_role)
    sem_ranks = {
        r["metadata"].get("chunk_id",
                          f"doc_{r['metadata'].get('document_id', '?')}_c{r['metadata'].get('chunk_index', 0)}"): i
        for i, r in enumerate(sem_res)
    }
    logger.debug("Семантический поиск: %d результатов", len(sem_ranks))

    # 2. Ключевой поиск через BM25
    bm25_ranks = {}
    if _bm25_cache["index"] is not None:
        logger.debug("Выполнение ключевого поиска (BM25)...")
        query_tokens = _preprocess(query)
        scores = _bm25_cache["index"].get_scores(query_tokens)
        top_idx = np.argsort(scores)[::-1][:search_depth]
        bm25_ranks = {_bm25_cache["ids"][i]: rank for rank, i in enumerate(top_idx) if scores[i] > 0}
        logger.debug("BM25-поиск: %d результатов с положительным скором", len(bm25_ranks))
    else:
        logger.warning("BM25-индекс не инициализирован, используется только семантический поиск")

    # 3. Reciprocal Rank Fusion (объединение рангов)
    logger.debug("Объединение результатов через RRF (k=%d)...", k_rrf)
    all_ids = set(sem_ranks) | set(bm25_ranks)
    fused = {}
    max_sem = search_depth
    max_bm = search_depth if _bm25_cache["index"] else top_k

    for cid in all_ids:
        r_sem = sem_ranks.get(cid, max_sem)
        r_bm = bm25_ranks.get(cid, max_bm)
        score = 1 / (k_rrf + r_sem) + 1 / (k_rrf + r_bm)
        fused[cid] = score
        logger.debug("RRF для %s: sem_rank=%d, bm25_rank=%d → score=%.4f",
                    cid, r_sem, r_bm, score)

    # 4. Сортировка по финальному скорингу и сборка результатов
    logger.debug("Сортировка %d кандидатов по финальному скорингу...", len(fused))
    results = []
    seen = set()

    for cid in sorted(fused, key=fused.get, reverse=True)[:top_k]:
        if cid in seen:
            continue
        seen.add(cid)

        if cid in sem_ranks:
            # Результат из семантического поиска
            results.append(next(r for r in sem_res if r["metadata"].get("chunk_id") == cid))
        elif cid in _bm25_cache["meta_map"]:
            # Результат только из BM25 (добавляем с нейтральной дистанцией)
            m = _bm25_cache["meta_map"][cid]
            results.append({"document": m["document"], "metadata": m["metadata"], "distance": 0.0})
        else:
            logger.debug("Чанк %s не найден ни в одном источнике, пропущен", cid)

    logger.info("Гибридный поиск завершён: возвращено %d результатов (из %d кандидатов)",
               len(results), len(fused))
    return results