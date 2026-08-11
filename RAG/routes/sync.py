# RAG/routes/sync.py
import logging
from enum import Enum
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, File, UploadFile, Form, Query, Depends
from pydantic import BaseModel

from config import settings
from modules.auth import validate_service_token, require_service_token
from modules.db_utility import sync_document_version, init_vectordb

logger = logging.getLogger(__name__)
# Статусы синхронизации
class SyncStatus(str, Enum):
    PENDING = "pending"
    SYNCING = "syncing"
    SYNCED = "synced"
    ARCHIVED = "archived"
    ERROR = "error"

router = APIRouter(prefix="/rag", tags=["RAG Sync"])

# Кэш документов для быстрого доступа (document_id -> file_path и метаданные)
_document_cache = {}


class SyncDocumentRequest(BaseModel):
    """Запрос на синхронизацию."""
    document_id: int
    version_id: int
    title: str
    content: Optional[str] = None
    file_path: Optional[str] = None
    service_token: str


class SyncDocumentResponse(BaseModel):
    """Результат синхронизации."""
    success: bool
    document_id: int
    version_id: int
    chunks_created: int
    message: str


@router.post("/sync/document", response_model=SyncDocumentResponse)
async def sync_document(
    document_id: int = Form(...),
    version_id: int = Form(...),
    title: str = Form(...),
    callback_token: str = Form(...),
    access_level: str = Form("all"),
    file: UploadFile = File(...),
    token: str = Depends(require_service_token)
):
    """Синхронизирует документ версию в Chroma"""
    print(f"[RAG_SYNC] Document {document_id}, Version {version_id}, access_level={access_level}, File: {file.filename}")

    try:
        validate_service_token(token)

        content = await file.read()
        print(f"[Sync] Файл получен: {file.filename} ({len(content):,} байт)", flush=True)
        if not content:
            print(f"[RAG_SYNC] ERROR: File is empty")
            raise ValueError("File is empty")

        # Сохраняем во временный файл
        import tempfile
        temp_dir = tempfile.gettempdir()
        temp_file_path = Path(temp_dir) / f"doc_{document_id}_v{version_id}_{file.filename}"

        with open(temp_file_path, 'wb') as f:
            f.write(content)

        # Синхронизируем документ
        chunks_created = sync_document_version(
            document_id=document_id,
            version_id=version_id,
            title=title,
            content=None,
            file_path=str(temp_file_path),
            access_level=access_level,
            is_latest=True
        )
        print(f"[Sync] Индексация завершена. Создано {chunks_created} чанков", flush=True)
        chunks_created = chunks_created if isinstance(chunks_created, int) else 0

        # Удаляем временный файл
        try:
            temp_file_path.unlink()
        except Exception:
            pass

        # Отправляем callback в Backend
        try:
            cb_url = f"{settings.RAG_BACKEND_URL}/internal/rag/sync_result"
            print(f"[RAG_SYNC] Отправляем callback на: {cb_url}", flush=True)

            callback_payload = {
                "document_id": document_id,
                "version_id": version_id,
                "chunks_created": chunks_created,
                "sync_status": SyncStatus.SYNCED.value,
                "callback_token": callback_token
            }

            import httpx
            async with httpx.AsyncClient() as client:
                resp = await client.post(cb_url, json=callback_payload, timeout=30)
            print(f"[RAG_SYNC] Callback отправлен: {resp.status_code}", flush=True)
        except Exception as e:
            print(f"[RAG_SYNC] Callback ошибка: {e}")

        print(f"[Sync] Callback отправлен в Backend", flush=True)
        _document_cache[document_id] = {
            "document_id": document_id,
            "version_id": version_id,
            "title": title,
            "chunks_created": chunks_created,
            "access_level": access_level,
            "filename": file.filename,
        }
        return SyncDocumentResponse(
            success=True,
            document_id=document_id,
            version_id=version_id,
            chunks_created=chunks_created,
            message="Document synced successfully"
        )

    except Exception as e:
        print(f"[RAG_SYNC] ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/document/{document_id}")
async def get_document_info(document_id: int):
    """Получить информацию о документе из кэша RAG."""
    if document_id in _document_cache:
        return _document_cache[document_id]
    else:
        raise HTTPException(
            status_code=404,
            detail=f"Document {document_id} not in cache. It may not be synced yet."
        )


@router.delete("/sync/document/{document_id}")
async def delete_all_document_versions(
    document_id: int,
    service_token: str = Query(..., description="Service token for authentication")
):
    """Удаляет ВСЕ версии документа из Chroma"""
    print(f"[RAG_DELETE] Document {document_id} (all versions)")

    validate_service_token(service_token)

    try:
        collection = init_vectordb()  # Инициализируем коллекцию
        document_id = int(document_id)

        results = collection.get(
            where={"document_id": {"$eq": document_id}}
        )

        if results["ids"]:
            collection.delete(ids=results["ids"])
            deleted_count = len(results["ids"])
            print(f"[RAG_DELETE] Deleted {deleted_count} chunks")
        else:
            deleted_count = 0
            print(f"[RAG_DELETE] No chunks found for document {document_id}")

        return {
            "success": True,
            "document_id": document_id,
            "chunks_deleted": deleted_count,
            "message": f"Deleted {deleted_count} chunks"
        }

    except Exception as e:
        print(f"[RAG_DELETE] ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sync/document/{document_id}/version/{version_id}")
async def delete_document_version(
    document_id: int,
    version_id: int,
    service_token: str = Query(..., description="Service token for authentication")
):
    """Удаляет конкретную версию документа из Chroma"""
    print(f"[RAG_DELETE] Document {document_id}, Version {version_id}")

    validate_service_token(service_token)

    try:
        collection = init_vectordb()  # Инициализируем коллекцию
        document_id = int(document_id)
        version_id = int(version_id)

        results = collection.get(
            where={
                "$and": [
                    {"document_id": {"$eq": document_id}},
                    {"version_id": {"$eq": version_id}}
                ]
            }
        )

        if results["ids"]:
            collection.delete(ids=results["ids"])
            deleted_count = len(results["ids"])
            print(f"[RAG_DELETE] Deleted {deleted_count} chunks")
        else:
            deleted_count = 0
            print(f"[RAG_DELETE] No chunks found to delete")

        return {
            "success": True,
            "document_id": document_id,
            "version_id": version_id,
            "chunks_deleted": deleted_count,
            "message": f"Deleted {deleted_count} chunks"
        }

    except Exception as e:
        print(f"[RAG_DELETE] ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sync/documents")
async def list_indexed_documents(
    service_token: str = Query(..., description="Service token for authentication")
):
    """Получить список всех проиндексированных документов в ChromaDB"""
    validate_service_token(service_token)

    try:
        collection = init_vectordb()  # Инициализируем коллекцию
        all_data = collection.get(include=["metadatas"])

        document_ids = set()
        for meta in all_data.get("metadatas", []):
            if meta and "document_id" in meta:
                document_ids.add(meta["document_id"])

        return {
            "success": True,
            "total_chunks": len(all_data.get("ids", [])),
            "document_ids": sorted(list(document_ids)),
            "count": len(document_ids)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/sync/document/{document_id}/versions")
async def get_document_versions(
    document_id: int,
    service_token: str = Query(..., description="Service token for authentication")
):
    """Получить список всех версий документа в ChromaDB

    Возвращает информацию о каждой версии: version_id, количество чанков, is_latest
    """
    validate_service_token(service_token)

    try:
        collection = init_vectordb()
        document_id = int(document_id)

        # Получаем все чанки для этого документа
        results = collection.get(
            where={"document_id": {"$eq": document_id}},
            include=["metadatas"]
        )

        if not results.get("ids"):
            return {
                "success": True,
                "document_id": document_id,
                "versions": [],
                "count": 0
            }

        # Группируем по version_id
        version_info = {}
        for i, meta in enumerate(results.get("metadatas", [])):
            if meta and "version_id" in meta:
                vid = meta["version_id"]
                if vid not in version_info:
                    version_info[vid] = {
                        "version_id": vid,
                        "title": meta.get("title", ""),
                        "chunks_count": 0,
                        "is_latest": meta.get("is_latest", False),
                        "effective_date": meta.get("effective_date", "")
                    }
                version_info[vid]["chunks_count"] += 1

        versions_list = sorted(version_info.values(), key=lambda v: v["version_id"])

        return {
            "success": True,
            "document_id": document_id,
            "versions": versions_list,
            "count": len(versions_list)
        }

    except Exception as e:
        print(f"[GET_VERSIONS] ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))