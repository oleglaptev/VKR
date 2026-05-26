# RAG/agent/graph.py
import asyncio
import logging
import time
from typing import TypedDict, List, Dict, Any, Optional

from langgraph.graph import StateGraph, END, START
from openai import AsyncOpenAI

from modules.hybrid_search import hybrid_search
from modules.LLM import SYSTEM_MESSAGE, LLM_OPTIONS, MODEL
from modules.db_utility import get_available_documents
from config import settings

logger = logging.getLogger(__name__)

#Async-клиент для LangGraph
async_client = AsyncOpenAI(base_url=f"{settings.LLM_BASE_URL}/v1", api_key=settings.LLM_API_KEY)



class AgentState(TypedDict):
    """Схема состояния агента, передаваемая между узлами графа.
    Attributes:
        query: Текст пользовательского запроса.
        context: История диалога в виде списка сообщений.
        personal_data: Персональные данные текущего пользователя (если доступны).
        user_role: Роль пользователя в системе (employee, hr, admin).
        enable_thinking: Флаг включения режима рассуждений модели.
        classification: Категория запроса (greeting, personal, doc_list, overview,
                                           kb_search, employee_lookup).
        chunks: Найденные текстовые фрагменты из базы знаний.
        available_documents: Список документов, доступных пользователю.
        llm_messages: Сообщения, отформатированные под формат OpenAI Chat Completion.
        response_chunks: Список текстовых чанков, полученных в потоковом режиме.
        final_response: Финальный скомпонованный ответ агента.
        sources: Уникальные метаданные источников, использованных для генерации.
    """
    query: str
    context: List[Dict[str, str]]
    personal_data: Optional[Dict[str, Any]]
    user_role: str
    enable_thinking: bool
    classification: str
    chunks: List[Dict[str, Any]]
    available_documents: List[Dict[str, Any]]
    llm_messages: List[Dict[str, str]]
    response_chunks: List[str]
    final_response: str
    sources: List[Dict[str, Any]]
    employee_directory: Optional[List[Dict[str, Any]]] = None
    rewritten_query: Optional[str] = None
    retry_count: int = 0
    validation_passed: bool = False
    trace_id: str  # Уникальный ID сессии (генерировать в routes)
    _start_time: float = 0.0  # Внутреннее поле для замера
    _retrieval_start: float = 0.0
    _generation_start: float = 0.0



def _is_simple_query(q: str) -> bool:
    """Проверяет, является ли запрос простым приветствием или базовым сообщением."""
    normalized = q.lower().strip()
    simple = {'привет', 'здравствуйте', 'добрый день', 'пока', 'спасибо', 'ок', 'да', 'нет'}
    return normalized in simple or any(p in normalized for p in ['как дела', 'кто ты', 'что умеешь'])


async def rewrite_query(state: AgentState) -> dict:
    """
    Перефразирует запрос через LLM для улучшения качества поиска (только для kb_search/overview).
    Возвращает оригинал, если классификация не требует поиска или если LLM недоступен.
    """
    cls = state["classification"]
    if cls not in ("kb_search", "overview"):
        return {"rewritten_query": state["query"]}  # Пропускаем приветствия/личные запросы

    prompt = (
        f"Перефразируй следующий вопрос сотрудника для более точного поиска в HR-базе знаний. "
        f"Верни ТОЛЬКО перефразированный текст без пояснений, кавычек или лишних слов.\n\n"
        f"Исходный вопрос: {state['query']}"
    )

    try:
        resp = await async_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=64,
            extra_body={"options": {"num_predict": 64, "num_ctx": 1024}}
        )
        rewritten = resp.choices[0].message.content.strip()
        logger.info("Запрос перефразирован: '%s' → '%s'", state["query"], rewritten)
        return {"rewritten_query": rewritten if rewritten != "" else state["query"]}
    except Exception:
        logger.warning("Перефразирование пропущено (использован оригинал)")
        return {"rewritten_query": state["query"]}  # Фоллбэк на оригинал


def _is_personal(q: str) -> bool:
    """Проверяет, запрашивает ли пользователь информацию о себе."""
    return any(p in q.lower() for p in [
        'про меня', 'обо мне', 'моя должность', 'мой отдел', 'мои данные',
        'кто я', 'кто я такой', 'моя роль', 'какой у меня уровень доступа', 'мои права'
    ])

def _is_employee_lookup(q: str) -> bool:
    """Проверяет, ищет ли пользователь данные о другом сотруднике."""
    return any(p in q.lower() for p in [
        'кто такой', 'кто такая', 'данные сотрудника', 'информация о сотруднике',
        'должность сотрудника', 'где работает', 'отдел сотрудника'
    ])

def _is_doc_list(q: str) -> bool:
    """Проверяет, хочет ли пользователь увидеть список доступных документов."""
    return any(p in q.lower() for p in ['какие документы', 'список документов',
                                        'что есть в базе', 'что доступно'])


def _is_overview(q: str) -> bool:
    """Проверяет, запрашивает ли пользователь обзорное описание или содержание документа."""
    return any(p in q.lower() for p in ['расскажи про', 'содержание', 'опиши документ',
                                        'в общих чертах'])


def classify_query(state: AgentState) -> dict:
    """Классифицирует запрос пользователя по ключевым словам и возвращает категорию.
    Определяет маршрут обработки: приветствие, личные данные, поиск коллеги, список
    файлов, обзор или поиск по БЗ.
    """
    logger.debug("Классификация запроса: %s...", state["query"][:40])
    q = state["query"].lower().strip()
    if _is_simple_query(q): return {"classification": "greeting"}
    if _is_employee_lookup(q): return {"classification": "employee_lookup"}  # ✅ НОВОЕ
    if _is_personal(q): return {"classification": "personal"}
    if _is_doc_list(q): return {"classification": "doc_list"}
    if _is_overview(q): return {"classification": "overview"}
    return {"classification": "kb_search"}

def route_after_classify(state: AgentState) -> str:
    """Условная маршрутизация на основе классификации."""
    cls = state["classification"]
    if cls == "greeting":
        return "format"          # Приветствия → сразу в генерацию
    if cls == "doc_list":
        return "fetch"           # Список документов → fetch (он вернёт available_documents)
    if cls in ("kb_search", "overview"):
        return "rewrite"         # Поиск в БЗ → сначала перефразирование
    return "fetch"               # personal, employee_lookup → сразу в fetch

async def fetch_context(state: AgentState) -> dict:
    """Извлекает контекст в зависимости от классификации запроса.
    Асинхронно выполняет поиск в БЗ или получение списка документов,
    формирует списки чанков и уникальных источников.
    """
    state["_retrieval_start"] = time.time()
    cls = state["classification"]
    chunks, docs = [], []

    if cls in ("overview", "kb_search"):
        top_k = 10 if cls == "overview" else 5
        chunks = await hybrid_search(state.get("rewritten_query", state["query"]),
                                     top_k=top_k, user_role=state["user_role"])
        unique = {}
        for c in chunks:
            doc_id = c["metadata"].get("document_id")
            if doc_id not in unique:
                unique[doc_id] = c["metadata"]
        logger.info("Контекст загружен. Чанков: %d, Док.: %d", len(chunks), len(docs))
        retrieval_ms = (time.time() - state["_retrieval_start"]) * 1000
        return {"chunks": chunks, "sources": list(unique.values()), "retrieval_latency_ms": retrieval_ms }

    elif cls == "doc_list":
        docs = await asyncio.to_thread(get_available_documents, user_role=state["user_role"])
        logger.info("Получен список документов: %d шт.", len(docs))
        retrieval_ms = (time.time() - state["_retrieval_start"]) * 1000
        return {"available_documents": docs, "retrieval_latency_ms": retrieval_ms}

    # Fallback: если поиск не дал результатов, пробуем расширенный поиск или помечаем статус
    if cls in ("kb_search", "overview") and not chunks:
        logger.warning("Поиск не вернул результатов для запроса: %s", state.get("rewritten_query", state["query"])[:50])
        # Попробуем увеличить top_k или вернуть флаг для уточнения
        retrieval_ms = (time.time() - state["_retrieval_start"]) * 1000
        return {
            "chunks": [],
            "sources": [],
            "available_documents": [],
            "need_clarification": True,
            "retrieval_latency_ms": retrieval_ms
        }
    retrieval_ms = (time.time() - state["_retrieval_start"]) * 1000
    return {"chunks": chunks, "sources": [], "available_documents": [], "retrieval_latency_ms": retrieval_ms}


def format_prompt(state: AgentState) -> dict:
    """Формирует финальный список сообщений для LLM, включая системный промпт, историю,
    персональные данные, список документов и найденные чанки в зависимости от маршрута.
    """
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    for msg in state["context"][-5:]:
        messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})

    cls = state["classification"]
    role = state["user_role"]

    # Инжект персональных данных или блокировка доступа к коллегам
    if cls == "personal" and state["personal_data"]:
        pd = state["personal_data"]
        block = "=== ВАШИ ЛИЧНЫЕ ДАННЫЕ ===\n"
        block += f"ФИО: {pd.get('full_name', 'Не указано')}\n"
        block += f"Должность: {pd.get('position', 'Не указана')}\n"
        block += f"Отдел: {pd.get('department', 'Не указан')}\n"
        block += "Используйте эти данные ТОЛЬКО если сотрудник спрашивает о себе.\n"
        messages.append({"role": "user", "content": block})

    elif cls == "employee_lookup":
        if role in ("hr", "admin") and state.get("employee_directory"):
            dir_block = "=== СПРАВОЧНИК СОТРУДНИКОВ (ДОСТУПЕН HR/ADMIN) ===\n"
            for emp in state["employee_directory"]:
                dir_block += f"• {emp.get('full_name', '?')} | {emp.get('position', '?')} | {emp.get('department', '?')}\n"
            messages.append({"role": "user", "content": dir_block})
        else:
            messages.append({"role": "user",
                             "content": "ДОСТУП ЗАПРЕЩЁН. Запрос о другом сотруднике. Обычные сотрудники видят только свои данные. Ответьте вежливо, что информация недоступна, и предложите обратиться в HR."})

    # Добавляем список доступных документов
    if state["available_documents"]:
        doc_list = "Список доступных документов:\n" + \
                   "\n".join(f"• {d['title']}" for d in state["available_documents"])
        messages.append({"role": "user", "content": doc_list})

    # Добавляем найденные контекстные чанки
    if state["chunks"]:
        context_text = "Информация из документов:\n"
        for i, c in enumerate(state["chunks"][:6]):
            title = c["metadata"].get("title", "Документ")
            text = c["document"][:1200]
            context_text += f"[{title}]: {text}\n---\n"
        messages.append({"role": "user", "content": context_text})

    messages.append({"role": "user", "content": state["query"]})
    logger.info("Промпт собран: %d сообщений, режим: %s", len(messages), state['classification'])
    return {"llm_messages": messages}


async def generate_response(state: AgentState) -> dict:
    """
    Генерирует ответ через асинхронный LLM-клиент с потоковой передачей.
    Адаптирует системный промпт под режим рассуждений (thinking mode).
    Собирает чанки и финальный текст ответа.
    """
    state["_generation_start"] = time.time()
    enable_think = state["enable_thinking"]
    system_msg = state["llm_messages"][0]["content"]

    # Настраиваем системный промпт под режим мышления
    if enable_think:
        system_msg += "\nКРИТИЧЕСКИ ВАЖНО: Начинай ответ с <think>...</think> блока рассуждений."
    else:
        system_msg += "\nВАЖНО: Отвечай сразу, без тегов <think>. Используй префикс /no_think если поддерживается."

    messages = [{"role": "system", "content": system_msg}] + state["llm_messages"][1:]

    if not enable_think:
        messages[1]["content"] = "/no_think\n" + messages[1]["content"]

    chunks_collected = []
    final_text = ""

    # Запускаем потоковую генерацию
    logger.info("Старт генерации LLM (thinking: %s)...", enable_think)
    stream = await async_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=LLM_OPTIONS["temperature"],
        max_tokens=LLM_OPTIONS["num_predict"],
        stream=True,
        extra_body={
            "options": LLM_OPTIONS,
            "cache_prompt": True
        }
    )

    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content
            chunks_collected.append(text)
            final_text += text
    logger.info("Генерация завершена. Ответ: %d символов", len(final_text))
    generation_latency_ms = (time.time() - state["_generation_start"]) * 1000
    return {"response_chunks": chunks_collected,
            "final_response": final_text,
            "generation_latency_ms": generation_latency_ms}


def validate_response(state: AgentState) -> dict:
    """Проверяет качество ответа и решает: принять, повторить поиск или завершить."""
    cls = state["classification"]
    retry = state.get("retry_count", 0)
    resp = state.get("final_response", "").strip()

    # Критерии валидации
    has_sources = bool(state.get("sources"))
    is_too_short = len(resp) < 50
    is_vague = any(p in resp.lower() for p in ["не могу ответить", "нет информации", "обратитесь в hr"])

    # Если это поиск по БЗ и ответ слабый + есть лимит ретраев
    if cls in ("kb_search", "overview") and (is_too_short or is_vague or not has_sources):
        if retry < 2:
            return {"retry_count": retry + 1, "next_step": "rewrite"}
        else:
            return {"validation_passed": True, "next_step": "__end__"}
    logger.debug("Ответ прошёл валидацию")
    return {"validation_passed": True, "next_step": "__end__"}


def route_after_validate(state: AgentState) -> str:
    """Маршрутизация после проверки ответа."""
    if state.get("next_step") == "rewrite":
        return "rewrite"
    return "__end__"  # Завершение графа

'''
async def log_metrics_node(state: AgentState) -> dict:
    """Финальный узел: записывает метрики в БД."""
    try:
        total_ms = (time.time() - state.get("_start_time", time.time())) * 1000
        retrieval_ms = state.get("retrieval_latency_ms", 0)
        generation_ms = state.get("generation_latency_ms", 0)

        # Простая эвристика для context_precision (замените на ragas позже)
        chunks = len(state.get("chunks", []))
        sources = len(state.get("sources", []))
        context_prec = min(1.0, sources / max(1, chunks)) if chunks > 0 else 0.0

        # Faithfulness: эвристика по наличию источников и длине ответа
        resp = state.get("final_response", "")
        faith = 0.9 if (sources > 0 and len(resp) > 100 and "не могу" not in resp.lower()) else 0.5

        log_query_metrics(
            trace_id=state["trace_id"],
            query=state["query"][:500],  # Обрезаем длинные запросы
            user_role=state["user_role"],
            classification=state["classification"],
            chunks_retrieved=len(state.get("chunks", [])),
            response_length=len(resp),
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            context_precision=context_prec,
            faithfulness=faith,
            answer_relevance=0.8 if not resp.endswith("?") else 0.6
        )
    except Exception as e:
        logger.warning("Ошибка логирования метрик: %s", e)
    return {}  # Не меняем state
'''

def build_rag_graph():
    """Создаёт и компилирует динамический граф LangGraph с условными ветками и памятью."""
    builder = StateGraph(AgentState)

    # Регистрация узлов
    builder.add_node("classify", classify_query)
    builder.add_node("fetch", fetch_context)
    builder.add_node("format", format_prompt)
    builder.add_node("generate", generate_response)
    builder.add_node("rewrite", rewrite_query)
    builder.add_node("validate", validate_response)
    #builder.add_node("log_metrics", log_metrics_node)

    # Линейный старт
    builder.add_edge(START, "classify")

    # Условные ветки после классификации
    builder.add_conditional_edges(
        "classify",
        route_after_classify,
        {"rewrite": "rewrite", "fetch": "fetch", "format": "format"}
    )

    # Стандартные переходы
    builder.add_edge("rewrite", "fetch")
    builder.add_edge("fetch", "format")
    builder.add_edge("format", "generate")

    # Валидация после генерации
    builder.add_edge("generate", "validate")
    builder.add_conditional_edges(
        "validate",
        route_after_validate,
        {"rewrite": "rewrite", "__end__": END}
    )

    #builder.add_edge("log_metrics", END)

    # Активируем Checkpointer для сохранения сессий
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)


# Глобальный экземпляр (ленивая инициализация)
_rag_graph = None


def get_rag_graph():
    """Возвращает скомпилированный граф с использованием паттерна Singleton.
    Инициализирует граф при первом вызове и кэширует его для последующих обращений.
    """
    global _rag_graph
    if _rag_graph is None:
        _rag_graph = build_rag_graph()
    return _rag_graph