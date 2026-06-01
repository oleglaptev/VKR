# RAG/routes/query.py
import json
import logging
import time
from typing import Optional, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.graph import get_rag_graph
from modules.auth import validate_service_token
from modules.llm_queue import get_llm_queue, init_llm_queue, is_simple_query

logger = logging.getLogger(__name__)

# Инициализируем очередь при импорте
init_llm_queue()

router = APIRouter(prefix="/rag", tags=["RAG Query"])


# Схемы данных

class PersonalData(BaseModel):
    """Персональные данные пользователя"""
    full_name: Optional[str] = None
    position: Optional[str] = None
    department: Optional[str] = None
    employee_id: Optional[int] = None
    role: Optional[str] = None


class ContextMessage(BaseModel):
    """Сообщение из диалога (role, content)."""
    role: str  # "user" или "assistant"
    content: str


class QueryRequest(BaseModel):
    """Запрос к RAG для асинхронной обработки (query, context, personal_data, service_token)."""
    query: str
    context: Optional[List[ContextMessage]] = None
    personal_data: Optional[PersonalData] = None  # Персональные данные пользователя
    service_token: Optional[str] = None  # Токен для Backend service-to-service auth (опционально)
    enable_thinking: bool = False  # Режим "thinking" для Qwen3
    employee_directory: Optional[List[PersonalData]] = None


# Эндпоинты

@router.post("/answer/queue")
async def queue_answer(request: QueryRequest):
    """Добавить запрос в очередь для асинхронной обработки LLM (параметры: request с service_token; возвращает: request_id).
    Pipeline:
    1. Валидация service_token в JSON (если RAG_SERVICE_TOKEN установлен в env)
    2. Добавление запроса в LLMQueue (maxsize=100) с контекстом и personal_data
    3. Возврат request_id для последующего polling
    
    Эндпоинты очереди:
    - POST /rag/answer/queue: добавить запрос
    - GET /rag/answer/queue/{request_id}: получить результат
    """
    # Валидируем service token
    validate_service_token(request.service_token)
    print(f"[API] Получен запрос в очередь: '{request.query[:50]}...'", flush=True)
    
    try:
        llm_queue = get_llm_queue()
        # Передаём полный контекст: query + context + personal_data + enable_thinking
        request_id = await llm_queue.add_request(
            request.query,
            context=request.context,
            personal_data=request.personal_data,
            enable_thinking=request.enable_thinking
        )
        print(f"[API] Запрос добавлен в очередь, ID: {request_id}", flush=True)
        return {
            "success": True,
            "request_id": request_id,
            "message": "Запрос добавлен в очередь"
        }
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/answer/queue/{request_id}")
async def get_queued_result(request_id: str):
    """Получить результат обработки запроса из очереди (параметры: request_id; возвращает: статус и результат).
    
    Возвращает:
    - 200 с результатом если обработан
    - 202 если в процессе (статус='processing')
    - 404 если истек TTL (30 минут) или не найден
    """
    try:
        llm_queue = get_llm_queue()
        result = await llm_queue.get_result(request_id)
        
        if result is None:
            raise HTTPException(status_code=404, detail=f"Request {request_id} not found or expired")
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/answer/stream")
async def sse_answer(request: Request, query_request: QueryRequest):
    # --- Аутентификация (без изменений) ---
    auth_header = request.headers.get("Authorization", "")
    token = None
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        if token.count('.') != 2:
            raise HTTPException(status_code=401, detail="Invalid token format")
    elif query_request.service_token:
        validate_service_token(query_request.service_token)
        token = query_request.service_token
    else:
        raise HTTPException(status_code=401, detail="Authorization required")


    if is_simple_query(query_request.query):
        print(
            f"[API] SSE: {'быстрый ответ (без поиска)' if is_simple_query(query_request.query) 
            else 'RAG-поиск + LLM'}",
            flush=True)
        async def fast_generator():
            greeting = "Привет! Я готов помочь с кадровыми вопросами. Что вас интересует?"
            yield f"event: chunk\ndata: {json.dumps({'text': greeting, 'index': 0})}\n"
            yield f"event: complete\ndata: {json.dumps({'response': greeting, 'sources': []})}\n"

        return StreamingResponse(
            fast_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}
        )
    graph = get_rag_graph()
    initial_state = {
        "query": query_request.query,
        "context": [msg.dict() for msg in query_request.context] if query_request.context else [],
        "personal_data": query_request.personal_data.dict() if query_request.personal_data else None,
        "user_role": (query_request.personal_data.role if query_request.personal_data
              and query_request.personal_data.role else "employee"),
        "enable_thinking": query_request.enable_thinking,
        "employee_directory": [emp.dict() for emp in
                               query_request.employee_directory] if query_request.employee_directory else [],
        "classification": "",
        "chunks": [],
        "available_documents": [],
        "llm_messages": [],
        "response_chunks": [],
        "final_response": "",
        "sources": [],
        "trace_id": f"req_{time.time():.0f}_{hash(query_request.query) % 10000}",
        "_start_time": time.time()
    }

    async def event_generator():
        try:
            thread_id = f"session_{request.client.host}_{hash(query_request.query)}"
            config = {"configurable": {"thread_id": thread_id}}
            async for event in graph.astream_events(initial_state, config=config, version="v2"):
                if event["event"] == "on_chain_start":
                    print(f"[SSE] Node started: {event['name']}", flush=True)
                if event["event"] == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if hasattr(chunk, "content") and chunk.content:
                        yield f"event: chunk\ndata: {json.dumps({'text': chunk.content, 'index': 0})}\n"
                if event["event"] == "on_chain_end" and event["name"] == "generate":
                    final_state = event["data"]["output"]
                    yield f"event: complete\ndata: {json.dumps({'response': final_state.get('final_response', ''), 'sources': final_state.get('sources', [])})}\n"
        except Exception as e:
            print(f"[SSE] ERROR: {e}", flush=True)
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}
    )


@router.get("/health")
async def health_check():
    """Проверка доступности RAG сервиса (параметры: нет; возвращает: status и service info)."""
    return {
        "status": "OK",
        "service": "RAG API"
    }
