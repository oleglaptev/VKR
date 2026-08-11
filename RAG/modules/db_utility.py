# RAG/modules/db_utility.py
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional  # Добавляем для type hints

import chromadb

from modules.chunker import semantic_chunking_vectors, query_vectorizing
from modules.reader import DocumentReader

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
PCA_PATH = "pca_model.pkl"

client = None
collection = None

reader = DocumentReader()


def reduce_vector_dimensionality(vectors, target_dim: int = 384):
    """
    Заглушка уменьшения размерности эмбеддингов.

    PCA ОТКЛЮЧЁН намеренно.
    Обучение PCA на каждом батче чанков (при синхронизации отдельного документа)
    делает вектора из разных документов несопоставимыми — они оказываются
    в разных линейных пространствах, и cosine similarity между ними теряет
    физический смысл. Это ломает поиск в ChromaDB.

    Размерность 768 (multilingual-e5-base) является стандартной и прекрасно
    обрабатывается HNSW-индексом ChromaDB. Применять PCA имеет смысл только
    в двух случаях:
        1. PCA обучен ОДИН раз на всём корпусе документов и сохранён на диск.
        2. У вас десятки миллионов векторов и реально не хватает RAM.
    Если ни один из пунктов не применим — просто возвращаем векторы как есть.
    Args:
        vectors: Список или numpy-массив векторов эмбеддингов.
        target_dim: Целевая размерность (параметр сохранён для совместимости
                    сигнатуры, но не используется).

    Returns:
        Исходные векторы без изменений (numpy.ndarray или list).
    """
    if vectors is None or (hasattr(vectors, "__len__") and len(vectors) == 0):
        logger.debug("Пустой список векторов, нечего возвращать")
        return vectors

    # Определяем размерность только для логов (без изменения данных)
    try:
        first = vectors[0]
        if isinstance(first, (list, tuple)):
            current_dim = len(first)
        elif hasattr(first, "shape"):
            current_dim = int(first.shape[0])
        else:
            current_dim = -1

        logger.info(
            "Векторы оставлены в исходной размерности: %d (PCA отключён, "
            "target_dim=%d проигнорирован)",
            current_dim, target_dim
        )
    except Exception as e:
        logger.debug("Не удалось прочитать размерность векторов: %s", e)

    return vectors


def init_vectordb(path: str = "vectordb"):
    """Инициализирует подключение к PersistentClient ChromaDB и создаёт/получает коллекцию.
        Использует паттерн Singleton для клиентского подключения и коллекции.

        Args:
            path: Относительный или абсолютный путь к папке базы данных.

        Returns:
            Экземпляр коллекции ChromaDB.
        """
    global client, collection

    if client is None:
        db_path = Path(path)
        if not db_path.is_absolute():
            db_path = (BASE_DIR / path).resolve()
        os.makedirs(db_path, exist_ok=True)
        logger.info("Инициализация ChromaDB PersistentClient: %s", db_path)
        try:
            client = chromadb.PersistentClient(path=str(db_path))
            logger.debug("ChromaDB клиент успешно инициализирован")
        except Exception as e:
            logger.error("Ошибка инициализации ChromaDB клиента: %s", e)
            raise

    if collection is None:
        logger.info("Создание/получение коллекции 'documents'")
        collection = client.get_or_create_collection(
            name="documents",
            metadata={
                "hnsw:space": "cosine",
                "hnsw:M": 8,
                "hnsw:construction_ef": 100,
                "hnsw:search_ef": 60,
                "hnsw:batch_size": 100
            }
        )
        logger.debug("Коллекция готова, конфигурация HNSW: cosine, M=8, ef_search=60")

    return collection


def sync_document_version(
        document_id: int,
        version_id: int,
        title: str,
        content=None,
        file_path=None,
        effective_date=None,
        access_level: str = "all",
        is_latest: bool = True  # Флаг что эта версия последняя (актуальная)
) -> int:
    """Синхронизирует конкретную версию документа в векторной базе данных.
    Разбивает контент на семантические чанки, удаляет старые чанки версии,
    добавляет новые с метаданными и обновляет BM25-индекс.

    Returns:
        Количество добавленных чанков.
    """
    logger.info("Начало синхронизации: документ ID=%d, версия %d, '%s'", document_id, version_id, title)

    try:
        # Загрузка контента
        if not content and file_path:
            logger.debug("Чтение контента из файла: %s", file_path)
            content = reader.read(file_path)
        if not content:
            logger.warning("Пустой контент для документа ID=%d, версия %d", document_id, version_id)
            return 0

        # Инициализация векторной БД
        try:
            init_vectordb()
            logger.debug("Vectordb инициализирован для синхронизации")
        except Exception as e:
            logger.warning("Ошибка инициализации vectordb: %s", e)
            return 0

        # Семантическое чанкование
        logger.debug("Запуск семантического чанкования...")
        chunks, vectors = semantic_chunking_vectors(content)
        logger.info("Документ ID=%d разбит на %d чанков", document_id, len(chunks))

        if not chunks:
            logger.warning("Не удалось сгенерировать чанки для документа %d (версия %d)", document_id, version_id)
            return 0

        # Уменьшение размерности векторов
        vectors = reduce_vector_dimensionality(vectors)
        logger.debug("Векторы подготовлены: %d шт.", len(vectors))

        # Удаление старых чанков текущей версии
        try:
            logger.debug("Поиск старых чанков для удаления (doc_id=%d, ver_id=%d)", document_id, version_id)
            # Если это новая актуальная версия - удаляем ВСЕ предыдущие версии этого документа
            if is_latest:
                old_chunks = collection.get(
                    where={
                        "$and": [
                            {"document_id": {"$eq": document_id}},
                            {"version_id": {"$ne": version_id}}  # Все версии кроме текущей
                        ]
                    }
                )
                if old_chunks.get("ids"):
                    collection.delete(ids=old_chunks["ids"])
                    print(f"[SYNC] Deleted {len(old_chunks['ids'])} chunks from old versions")
            else:
                # Удаляем только чанки этой конкретной версии (для не-актуальных версий)
                old_chunks = collection.get(
                    where={
                        "$and": [
                            {"document_id": {"$eq": document_id}},
                            {"version_id": {"$eq": version_id}}
                        ]
                    }
                )
                if old_chunks.get("ids"):
                    collection.delete(ids=old_chunks["ids"])
                    logger.info("Удалено %d устаревших чанков", len(old_chunks["ids"]))
        except Exception as e:
            logger.warning("Ошибка при удалении старых чанков: %s", e)

        # Формирование ID и метаданных для новых чанков
        ids = [f"doc_{document_id}_v{version_id}_c{i}" for i in range(len(chunks))]
        metadatas = [{
            "document_id": document_id,
            "version_id": version_id,
            "title": title,
            "chunk_index": i,
            "source": file_path or "content_only",
            "effective_date": effective_date or datetime.now().isoformat(),
            "access_level": access_level,
            "is_latest": is_latest
        } for i in range(len(chunks))]

        # Вставка чанков в Chroma
        logger.debug("Добавление %d новых чанков в коллекцию", len(chunks))
        collection.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadatas)
        logger.info("Чанки успешно добавлены в векторную БД")

        # Обновление BM25 индекса
        try:
            from modules.hybrid_search import update_index
            logger.debug("Обновление гибридного (BM25) индекса...")
            update_index()
            from modules.hybrid_search import _bm25_cache
            if _bm25_cache["index"] is not None:
                logger.info("✅ Гибридный индекс обновлён успешно (%d документов)",
                            len(_bm25_cache.get("ids", [])))
            else:
                logger.error("❌ update_index() отработал, но индекс всё ещё None!")
        except ImportError:
            logger.warning("Модуль hybrid_search не найден, обновление индекса пропущено")
        except Exception as e:
            logger.error("Ошибка обновления гибридного индекса: %s", e, exc_info=True)

        logger.info("Синхронизация завершена: документ %d (версия %d), добавлено %d чанков",
                    document_id, version_id, len(chunks))
        return len(chunks)

    except Exception as e:
        logger.exception("Критическая ошибка синхронизации документа ID=%d, версия %d", document_id, version_id)
        raise


def get_available_documents(user_role: str = "employee"):
    """
    Возвращает список уникальных документов с учётом уровня доступа пользователя.
    Фильтрует метаданные и дедуплицирует документы по document_id.

    Args:
        user_role: Роль пользователя (admin, hr, employee).

    Returns:
        Список словарей с title и document_id.
    """
    logger.debug("Запрос доступных документов для роли: %s", user_role)

    try:
        init_vectordb()

        # Определяем фильтр по уровню доступа
        if user_role in ("admin", "hr"):
            where_filter = None
            logger.debug("Фильтр доступа отключён (роль: %s)", user_role)
        else:
            where_filter = {"access_level": {"$eq": "all"}}
            logger.debug("Применён фильтр доступа: access_level='all'")

        logger.debug("Выполнение запроса к коллекции...")
        results = collection.get(
            where=where_filter,
            include=["metadatas"]
        )

        # Извлекаем уникальные документы
        seen_docs = {}
        for meta in results.get("metadatas", []):
            if meta and "document_id" in meta:
                doc_id = meta["document_id"]
                if doc_id not in seen_docs:
                    seen_docs[doc_id] = {
                        "document_id": doc_id,
                        "title": meta.get("title", f"Документ {doc_id}")
                    }

        doc_list = list(seen_docs.values())
        logger.info("Найдено %d уникальных документов для роли '%s'", len(doc_list), user_role)
        return doc_list

    except Exception as e:
        logger.error("Ошибка при получении списка документов (роль: %s): %s", user_role, e)
        return []


def search(query: str, top_k: int = 5, user_role: str = "employee", version_id: Optional[int] = None):
    """Семантический поиск в Chroma с фильтрацией по уровню доступа и версии.

    Параметры:
    - query: поисковый запрос
    - top_k: максимальное количество результатов
    - user_role: роль пользователя (admin, hr, employee)
    - version_id: ID версии для поиска (None = искать только по актуальной версии)

    Логика доступа:
    - admin/hr: видит все документы (all + hr_only)
    - employee: видит только all

    Логика версий:
    - version_id=None: поиск только по последней версии (is_latest=True)
    - version_id=N: поиск по конкретной версии
    """
    logger.debug("Поиск: запрос='%s...', top_k=%d, роль=%s", query[:50], top_k, user_role)

    init_vectordb()

    # Кодирование запроса
    logger.debug("Векторизация поискового запроса...")
    embedded = query_vectorizing(query)

    # Определяем фильтр по уровню доступа
    if user_role in ("admin", "hr"):
        access_filter = None
    else:
        access_filter = {"access_level": {"$eq": "all"}}
    if version_id is not None:
        # Поиск по конкретной версии
        version_filter = {"version_id": {"$eq": version_id}}
    else:
        # Поиск только по актуальной версии (is_latest=True)
        version_filter = {"is_latest": {"$eq": True}}

        # Комбинируем фильтры
    if access_filter is not None:
        where_filter = {
            "$and": [access_filter, version_filter]
        }
    else:
        where_filter = version_filter
    # Выполнение запроса к коллекции
    logger.debug("Выполнение векторного поиска в коллекции...")
    results = collection.query(
        query_embeddings=[embedded],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    # Фильтрация результатов по порогу косинусного расстояния
    matches = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        if distance < 1.5:
            meta = results["metadatas"][0][i]
            meta["chunk_id"] = results["ids"][0][i]
            matches.append({
                "document": results["documents"][0][i],
                "metadata": meta,
                "distance": distance
            })
        else:
            logger.debug("Чанк отфильтрован по дистанции: %.3f >= 1.5", distance)

    logger.info("Поиск завершён: найдено %d совпадений (из %d запрошенных, порог дистанции < 1.5)",
                len(matches), top_k)
    return matches