# RAG/agent/graph.py
import asyncio
import logging
import time
import re
from typing import TypedDict, List, Dict, Any, Optional

from langgraph.graph import StateGraph, END, START
from openai import AsyncOpenAI

from modules.hybrid_search import hybrid_search
from modules.LLM import SYSTEM_MESSAGE, LLM_OPTIONS, MODEL
from modules.db_utility import get_available_documents
from modules.metrics import log_metrics
from config import settings

logger = logging.getLogger(__name__)

#Async-клиент для LangGraph
async_client = AsyncOpenAI(base_url=f"{settings.LLM_BASE_URL}/v1", api_key=settings.LLM_API_KEY)


GRAMMAR_ERROR_PATTERNS = [
    # Падежные несогласования (Государственному Думе → Государственной Думе)
    r"(?i)Государственному\s+Думе",
    r"(?i)Совету\s+Федераци",  # "Согласно Совету Федераци" вместо "Федерации"
    r"(?i)согласно\s+\S+му\s+(Российской|Государственной)",  # "согласно ...му Российской"
    # Повторы слов ("принят принят", "указана указана")
    r"\b(\w+)\s+\1\b",
    # Неправильные окончания при цитировании
    r"(?i)Трудового кодекса(?:м|ов)\s+Российской\s+Федераци(?:й|е|ю)",
]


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

    retrieval_latency_ms: float
    generation_latency_ms: float

    employee_directory: Optional[List[Dict[str, Any]]]
    rewritten_query: Optional[str]
    retry_count: int
    validation_passed: bool
    trace_id: str
    _start_time: float
    _retrieval_start: float
    _generation_start: float
    need_clarification: bool
    _retry_reason: Optional[str]
    next_step: Optional[str]




def _is_simple_query(q: str) -> bool:
    """Проверяет, является ли запрос простым приветствием или базовым сообщением."""
    normalized = q.lower().strip()
    simple = {'привет', 'здравствуйте', 'добрый день', 'пока', 'спасибо', 'ок', 'да', 'нет'}
    return normalized in simple or any(p in normalized for p in ['как дела', 'кто ты', 'что умеешь'])


async def rewrite_query(state: AgentState) -> dict:
    """
    Перефразирует запрос через LLM для улучшения качества поиска.
    Содержит защиты от того, что LLM начнёт отвечать на вопрос вместо его перефразирования.
    """
    cls = state["classification"]
    if cls not in ("kb_search", "overview"):
        return {"rewritten_query": state["query"]}

    # ЗАЩИТА 1: Если запрос уже содержит чёткие мартеры фактологии, перефразирование часто вредит.
    # Оставляем оригинал, он лучше работает для векторного поиска.
    factual_markers = ["когда", "сколько", "дата", "принят", "статья", "пункт", "тк рф", "трудовой кодекс"]
    if any(marker in state["query"].lower() for marker in factual_markers):
        return {"rewritten_query": state["query"]}

    prompt = (
        f"Сформулируй краткий поисковый запрос (1-2 ключевые фразы) для поиска в базе знаний по следующему вопросу. "
        f"КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО отвечать на вопрос или добавлять объяснения. "
        f"Верни ТОЛЬКО ключевые слова. "
        f"Исходный вопрос: {state['query']}"
    )
    try:
        resp = await async_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # Понижаем температуру для строгости
            max_tokens=32,  # Ограничиваем длину, чтобы модель не успела "ответить"
            extra_body={"options": {"num_predict": 32, "num_ctx": 512}}
        )
        rewritten = resp.choices[0].message.content.strip()

        # ЗАЩИТА 2: Если LLM всё же сгенерировала длинный текст (ответ), откатываемся к оригиналу
        if len(rewritten) > len(state["query"]) + 15 or "?" not in state["query"] and len(rewritten) > 40:
            logger.warning("Rewrite слишком длинный или является ответом, используем оригинал: '%s'", rewritten[:50])
            return {"rewritten_query": state["query"]}

        logger.info("Запрос перефразирован: '%s' → '%s'", state["query"], rewritten)
        return {"rewritten_query": rewritten if rewritten else state["query"]}
    except Exception:
        logger.warning("Перефразирование пропущено (использован оригинал)")
        return {"rewritten_query": state["query"]}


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

def _has_grammar_issues(text: str) -> bool:
    """Проверяет текст на явные грамматические ошибки, характерные для малых LLM."""
    for pattern in GRAMMAR_ERROR_PATTERNS:
        if re.search(pattern, text):
            logger.warning("Обнаружена грамматическая ошибка по паттерну: %s", pattern)
            return True
    return False


def _has_quality_issues(text: str) -> dict:
    """Комплексная проверка качества ответа."""
    issues = {
        "grammar": _has_grammar_issues(text),
        "too_short": len(text) < 50,
        "repetitive": False,
        "no_substance": False,
    }

    # Проверка на повторяющиеся предложения
    sentences = [s.strip() for s in re.split(r'[.!?]\s+', text) if len(s.strip()) > 15]
    if len(sentences) >= 2:
        for i in range(len(sentences) - 1):
            if sentences[i].lower() == sentences[i + 1].lower():
                issues["repetitive"] = True
                break

    # Ответ без содержания
    words = re.findall(r'\w+', text)
    unique_words = set(words)
    if len(words) > 10 and len(unique_words) / len(words) < 0.4:
        issues["no_substance"] = True

    return issues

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
    """Извлекает контекст в зависимости от классификации запроса."""
    state["_retrieval_start"] = time.time()
    cls = state["classification"]

    # 1. Поиск по базе знаний или обзор документа
    if cls in ("overview", "kb_search"):
        top_k = 10 if cls == "overview" else 5
        chunks = await hybrid_search(
            state.get("rewritten_query", state["query"]),
            top_k=top_k,
            user_role=state["user_role"]
        )

        # ✅ ИСПРАВЛЕНИЕ: корректно собираем и возвращаем уникальные источники
        unique_sources = {}
        for c in chunks:
            doc_id = c["metadata"].get("document_id")
            if doc_id not in unique_sources:
                unique_sources[doc_id] = c["metadata"]

        logger.info("Контекст загружен. Чанков: %d, Источников: %d", len(chunks), len(unique_sources))
        retrieval_ms = (time.time() - state["_retrieval_start"]) * 1000

        if not chunks:
            logger.warning("Поиск не вернул результатов для запроса: %s",
                           state.get("rewritten_query", state["query"])[:50])
            return {
                "chunks": [],
                "sources": [],
                "available_documents": [],
                "need_clarification": True,
                "retrieval_latency_ms": retrieval_ms
            }

        # ✅ ВОЗВРАЩАЕМ И ЧАНКИ, И ИСТОЧНИКИ
        return {
            "chunks": chunks,
            "sources": list(unique_sources.values()),
            "available_documents": [],
            "retrieval_latency_ms": retrieval_ms
        }

    # 2. Запрос списка документов
    elif cls == "doc_list":
        docs = await asyncio.to_thread(get_available_documents, user_role=state["user_role"])
        logger.info("Получен список документов: %d шт.", len(docs))
        retrieval_ms = (time.time() - state["_retrieval_start"]) * 1000
        return {
            "available_documents": docs,
            "retrieval_latency_ms": retrieval_ms
        }

    # 3. Остальные классификации (personal, greeting, employee_lookup)
    retrieval_ms = (time.time() - state["_retrieval_start"]) * 1000
    return {
        "chunks": [],
        "sources": [],
        "available_documents": [],
        "retrieval_latency_ms": retrieval_ms
    }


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
        # ✅ НОВОЕ: инжектим ТОЛЬКО если есть хоть какие-то реальные данные
        has_real_data = any([
            pd.get("full_name"),
            pd.get("position"),
            pd.get("department")
        ])
        if has_real_data:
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
    if not state["chunks"] and cls in ("kb_search", "overview"):
        messages.append({
            "role": "user",
            "content": "⚠️ ВНИМАНИЕ: Поиск в базе знаний не дал результатов. Не используй свои общие знания. Ответь, что информации нет, и направь в HR."
        })
    retry_reason = state.get("_retry_reason")
    if retry_reason:
        correction_hints = {
            "grammar": (
                "⚠️ ПРЕДЫДУЩИЙ ОТВЕТ СОДЕРЖАЛ ГРАММАТИЧЕСКИЕ ОШИБКИ (несогласованные падежи). "
                "ИСПРАВЛЕНИЕ: цитируй названия документов и государственных органов ДОСЛОВНО, "
                "как они написаны в источниках. НЕ СКЛОНЯЙ их. "
                "Пример: правильно 'Согласно Государственной Думе', НЕ 'Согласно Государственному Думе'."
            ),
            "too_short": (
                "⚠️ ПРЕДЫДУЩИЙ ОТВЕТ БЫЛ СЛИШКОМ КОРОТКИМ. Дай развёрнутый ответ (3-5 предложений), "
                "включи цитату из документа и краткое пояснение."
            ),
            "repetitive": (
                "⚠️ ПРЕДЫДУЩИЙ ОТВЕТ СОДЕРЖАЛ ПОВТОРЫ. Перефразируй и убери дублирование."
            ),
            "no_sources": (
                "⚠️ В ПРЕДЫДУЩЕМ ОТВЕТЕ НЕ БЫЛО ССЫЛОК НА ИСТОЧНИКИ. Обязательно укажи "
                "название документа в формате: **Название документа**."
            ),
        }
        hint = correction_hints.get(retry_reason, "")
        if hint:
            messages.append({"role": "user", "content": hint})
            logger.info("📝 Добавлена корректирующая подсказка: %s", retry_reason)

    messages.append({"role": "user", "content": state["query"]})
    logger.info("Промпт собран: %d сообщений, режим=%s, retry=%s",
                len(messages), cls, retry_reason)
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
    return {
        "response_chunks": chunks_collected,
        "final_response": final_text,
        "sources": state.get("sources", []),
        "generation_latency_ms": generation_latency_ms,
    }


def validate_response(state: AgentState) -> dict:
    """Проверяет качество ответа и решает: принять, повторить или завершить."""
    cls = state["classification"]
    retry = state.get("retry_count", 0)
    resp = state.get("final_response", "").strip()
    has_sources = bool(state.get("sources"))

    # Вежливый отказ — всегда ОК
    is_refusal = any(p in resp.lower() for p in [
        "в базе знаний нет", "обратитесь в hr",
        "информация о вас не загружена", "нет доступа"
    ])
    if is_refusal:
        logger.debug("Ответ — вежливый отказ, пропускаем валидацию")
        return {"validation_passed": True, "next_step": "__end__", "_retry_reason": None}

    # Проверяем качество
    quality = _has_quality_issues(resp)

    # ✅ НОВОЕ: условия для ретрая (расширенные)
    should_retry = False
    retry_reason = ""

    if cls in ("kb_search", "overview"):
        # 1. Ответ пустой или слишком короткий
        if quality["too_short"]:
            should_retry = True
            retry_reason = "too_short"
        # 2. Нет источников (только в первом проходе, чтобы не зацикливаться)
        elif not has_sources and retry == 0:
            should_retry = True
            retry_reason = "no_sources"
        # 3. Грамматические ошибки (всего 1 попытка исправить)
        elif quality["grammar"] and retry < 1:
            should_retry = True
            retry_reason = "grammar"
        # 4. Повторы слов
        elif quality["repetitive"] and retry < 1:
            should_retry = True
            retry_reason = "repetitive"

    if should_retry and retry < 2:
        logger.info(
            "Ответ требует ретрая #%d (причина: %s). Длина=%d, sources=%d",
            retry + 1, retry_reason, len(resp), len(state.get("sources", []))
        )
        # ✅ КЛЮЧЕВОЕ: добавляем подсказку в состояние, чтобы следующий промпт был строже
        state["_retry_reason"] = retry_reason
        return {"retry_count": retry + 1, "next_step": "rewrite"}

    logger.debug("Ответ прошёл валидацию (retry=%d, issues=%s)", retry, quality)
    return {"validation_passed": True, "next_step": "__end__", "_retry_reason": None, }


def route_after_validate(state: AgentState) -> str:
    """Маршрутизация после проверки ответа."""
    if state.get("next_step") == "rewrite":
        return "rewrite"
    return "__end__"  # Завершение графа

def log_metrics_node(state: AgentState) -> dict:
    log_metrics(state)
    return {}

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
    builder.add_node("log_metrics", log_metrics_node)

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
        {"rewrite": "rewrite", "__end__": "log_metrics"}  # Успех → логирование
    )
    builder.add_edge("log_metrics", END)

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