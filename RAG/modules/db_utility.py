# RAG/modules/db_utility.py
from datetime import datetime
from modules.reader import DocumentReader
from modules.chunker import semantic_chunking_vectors, query_vectorizing
import chromadb
import os
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

client = None
collection = None

reader = DocumentReader()


def reduce_vector_dimensionality(vectors, target_dim=384):
    """Уменьшает размерность эмбеддингов с помощью PCA, если это необходимо.
    Если scikit-learn недоступен или векторы уже имеют оптимальную размерность, возвращает исходные данные.

    Args:
        vectors: Список или массив numpy векторов.
        target_dim: Целевая размерность после уменьшения.

    Returns:
        Векторы с уменьшенной или исходной размерностью.
    """
    try:
        if not vectors or len(vectors) == 0:
            return vectors
        
        # Определяем текущую размерность векторов
        if isinstance(vectors[0], (list, tuple)):
            current_dim = len(vectors[0])
        else:
            current_dim = vectors[0].shape[0] if hasattr(vectors[0], 'shape') else 0

        if current_dim <= target_dim:
            return vectors
        
        # Пытаемся использовать PCA для уменьшения размерности
        try:
            from sklearn.decomposition import PCA
            vectors_array = np.array(vectors)
            pca = PCA(n_components=target_dim)
            reduced = pca.fit_transform(vectors_array)
            return reduced.tolist()
        except ImportError:
            return vectors
        except Exception as e:
            return vectors
    except Exception as e:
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
        client = chromadb.PersistentClient(path=str(db_path))

    if collection is None:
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
    return collection


def sync_document_version(
        document_id: int,
        version_id: int,
        title: str,
        content=None,
        file_path=None,
        effective_date=None,
        access_level: str = "all"
) -> int:
    """Синхронизирует конкретную версию документа в векторной базе данных.
    Разбивает контент на семантические чанки, удаляет старые чанки версии,
    добавляет новые с метаданными и обновляет BM25-индекс.

    Returns:
        Количество добавленных чанков.
    """
    try:
        if not content and file_path:
            content = reader.read(file_path)
        if not content:
            print(f"[SYNC] Warning: Empty content for doc {document_id} v{version_id}")
            return 0

        try:
            init_vectordb()
        except Exception as e:
            print(f"[SYNC] Vectordb init warning: {e}")
            return 0

        chunks, vectors = semantic_chunking_vectors(content)
        print(f"[DB] Документ ID={document_id} разбит на {len(chunks)} чанков", flush=True)
        if not chunks:
            print(f"[SYNC] Warning: No chunks generated for doc {document_id} v{version_id}")
            return 0

        vectors = reduce_vector_dimensionality(vectors)

        # Удаляем старые чанки текущей версии
        try:
            old_chunks = collection.get(
                where={"$and": [
                    {"document_id": {"$eq": document_id}},
                    {"version_id": {"$eq": version_id}}
                ]}
            )
            if old_chunks.get("ids"):
                collection.delete(ids=old_chunks["ids"])
        except Exception as e:
            print(f"[SYNC] Delete warning: {e}")

        # Формируем ID и метаданные для новых чанков
        ids = [f"doc_{document_id}_v{version_id}_c{i}" for i in range(len(chunks))]
        metadatas = [{
            "document_id": document_id,
            "version_id": version_id,
            "title": title,
            "chunk_index": i,
            "source": file_path or "content_only",
            "effective_date": effective_date or datetime.now().isoformat(),
            "access_level": access_level,
        } for i in range(len(chunks))]

        # Вставляем чанки, эмбеддинги и метаданные в Chroma
        collection.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadatas)

        # Обновляем BM25 индекс (ленивый импорт для избежания circular import)
        try:
            from modules.hybrid_search import update_index
            update_index()
        except Exception as e:
            print(f"[HYBRID] Index update skipped: {e}", flush=True)
        return len(chunks)
    except Exception as e:
        print(f"[SYNC] Critical error: {e}")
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
    try:
        init_vectordb()

        # Определяем фильтр по уровню доступа
        if user_role in ("admin", "hr"):
            where_filter = None
        else:
            where_filter = {"access_level": {"$eq": "all"}}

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

        return list(seen_docs.values())
    except Exception as e:
        print(f"[GET_DOCUMENTS] Error: {e}")
        return []


def search(query: str, top_k: int = 5, user_role: str = "employee"):
    """
    Семантический поиск в Chroma с фильтрацией по уровню доступа и дистанции.
    Кодирует запрос, применяет фильтр доступа, возвращает совпадения с расстоянием < 1.5.

    Args:
        query: Поисковый запрос.
        top_k: Максимальное количество результатов.
        user_role: Роль пользователя для фильтрации доступа.

    Returns:
        Список найденных чанков с метаданными и дистанцией.
    """
    init_vectordb()
    embedded = query_vectorizing(query)

    # Определяем фильтр по уровню доступа
    if user_role in ("admin", "hr"):
        where_filter = None
    else:
        where_filter = {"access_level": {"$eq": "all"}}

    results = collection.query(
        query_embeddings=[embedded],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    # Фильтруем результаты по порогу косинусного расстояния и собираем ответ
    matches = []
    for i in range(len(results["ids"][0])):
        if results["distances"][0][i] < 1.5:
            meta = results["metadatas"][0][i]
            meta["chunk_id"] = results["ids"][0][i]
            matches.append({
                "document": results["documents"][0][i],
                "metadata": meta,
                "distance": results["distances"][0][i]
            })
    print(f"[DB] Семантический поиск: найдено {len(matches)} совпадений (dist < 1.5)", flush=True)
    return matches