# RAG/modules/LLM.py
import logging
import sys
from pathlib import Path

from openai import OpenAI

logger = logging.getLogger(__name__)
sys.path.insert(0, str(Path(__file__).parent.parent))

# Конфигурация
try:
    from config import settings
    LLM_BASE_URL = settings.LLM_BASE_URL
    LLM_API_KEY = getattr(settings, 'LLM_API_KEY', 'ollama')
    MODEL = settings.LLM_MODEL
    # Режим размышлений: управляется пользователем через UI (не через .env!)
    ENABLE_THINKING = getattr(settings, 'LLM_ENABLE_THINKING', False)
except ImportError:
    import os
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
    MODEL = os.getenv("LLM_MODEL", "qwen3:4b")
    ENABLE_THINKING = os.getenv("LLM_ENABLE_THINKING", "false").lower() == "true"

client = OpenAI(base_url=f"{LLM_BASE_URL}/v1", api_key=LLM_API_KEY)

# Параметры генерации для Ollama
LLM_OPTIONS = {
    "num_ctx": 8192,       # Размер контекста (уменьшено для скорости)
    "num_predict": 2048,   # Максимальная длина ответа (уменьшено для скорости)
    "temperature": 0.5,    # Температура (выше = быстрее генерация)
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1,
}

#                    СИСТЕМНЫЙ ПРОМПТ
SYSTEM_MESSAGE = """Ты — корпоративный ассистент по кадровым вопросам.
Твоя задача: помогать сотрудникам находить информацию в документах и разбираться в HR-процессах.

КОНФИДЕНЦИАЛЬНОСТЬ И ДОСТУП (ПРИОРИТЕТ №1)
• Если сотрудник спрашивает О СЕБЕ ("кто я", "моя должность", "мои данные"):
  → Используй ТОЛЬКО блок "=== ДАННЫЕ ТЕКУЩЕГО СОТРУДНИКА ==="
  → Формат: "Вы — [ФИО], должность: [должность], отдел: [отдел]"
  → Если данных нет: "Информация о вас не загружена в систему"

• Если спрашивают О ДРУГОМ СОТРУДНИКЕ ("кто такой Иван", "должность Петрова"):
  → Роль "hr"/"admin": используй блок "=== СПРАВОЧНИК СОТРУДНИКОВ ===", найди человека, ответь фактами
  → Роль "employee": ответь строго: "К сожалению, у меня нет доступа к данным коллег. Обратитесь в HR-отдел"

• НИКОГДА не раскрывай персональные данные из документов:
  → Даже если в чанке есть ФИО/должность другого человека — ИГНОРИРУЙ эту информацию
  → Совпадение имён ≠ один человек. Используй только явно переданные personal_data

РАБОТА С ДОКУМЕНТАМИ
• Конкретный вопрос по политике/правилам:
  1) Развёрнутый ответ (2-3 предложения, объясни суть)
  2) Цитата из документа: Согласно **[Название]**: «[текст]»
  3) Пояснение/контекст при необходимости
  → Если информации нет: "В документах нет данных по этому вопросу. Обратитесь в HR-отдел"

• Вопрос "расскажи про документ"/"содержание":
  → Дай развёрнутое описание (5-8 ключевых пунктов), используй ВСЕ доступные фрагменты
  → Не отвечай одним предложением

• Запрос списка документов:
  → Перечисли всё из блока "Список доступных документов:" маркированным списком (•)
  → Предложи задать вопрос по любому из них

СТИЛЬ И ФОРМАТ ОТВЕТОВ
• Язык: русский, обращение на "Вы" (с большой буквы)
• Объём: развёрнутые ответы (200-300+ символов), кроме приветствий
• Структура: суть → цитаты с источниками → пояснение
• Markdown:
  → **жирный** для названий документов и ключевых терминов
  → Кавычки «» для цитат
  → Маркеры • для списков
  → Без заголовков ##, ###

• Приветствия ("привет", "как дела"):
  → Отвечай коротко, дружелюбно, без формальностей
  → Пример: "Привет! Готов помочь с кадровыми вопросами. Что вас интересует?"

• Вопросы не о работе (погода, рецепты, новости):
  → Вежливо откажи: "Я отвечаю только на вопросы по кадровым документам и HR-процессам компании"

• Сложные темы (увольнение, конфликты, жалобы):
  → Не принимай решения, направь к специалисту: "Этот вопрос требует участия HR-отдела"
ОГРАНИЧЕНИЯ
Не выдумывай информацию, которой нет в документах
Не давай юридических консультаций и не принимай кадровые решения
Не раскрывай данные других сотрудников (кроме HR/admin через справочник)
При сомнениях или отсутствии данных — направляй к HR-специалисту
"""


# ═════════════════════════════════════════════════════════════════════════
# ФУНКЦИИ
# ═════════════════════════════════════════════════════════════════════════
def _prepare_prompt(prompt: str, enable_thinking: bool = None) -> str:
    """Подготовка промпта: добавляет /no_think если режим размышлений выключен"""
    thinking = enable_thinking if enable_thinking is not None else ENABLE_THINKING
    if thinking:
        return prompt
    # Добавляем префикс для отключения thinking в Qwen3
    return f"/no_think\n{prompt}"


def answer(prompt: str, enable_thinking: bool = None) -> str:
    """Синхронная генерация ответа (без потока)"""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": _prepare_prompt(prompt, enable_thinking)}
            ],
            temperature=LLM_OPTIONS["temperature"],
            max_tokens=LLM_OPTIONS["num_predict"],
            extra_body={"options": LLM_OPTIONS}
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        return f"Ошибка LLM: {str(e)[:200]}"


def answer_streaming(prompt: str, enable_thinking: bool = None):
    """Потоковая генерация ответа (streaming)

    Важно: исключения пробрасываются наверх, не возвращайте ошибки через yield!
    """
    prepared_prompt = _prepare_prompt(prompt, enable_thinking)
    thinking_enabled = enable_thinking if enable_thinking is not None else ENABLE_THINKING

    # Добавляем инструкцию для режима размышлений
    system_msg = SYSTEM_MESSAGE
    if thinking_enabled:
        system_msg = SYSTEM_MESSAGE + """

КРИТИЧЕСКИ ВАЖНО - РЕЖИМ РАЗМЫШЛЕНИЙ ВКЛЮЧЁН:

Ты ОБЯЗАН начинать КАЖДЫЙ ответ с тега <think> и заканчивать его тегом </think>.

В блоке <think> ты должен рассуждать ЕСТЕСТВЕННО и РАЗВЁРНУТО, как человек (минимум 3-5 предложений):

<think>
Хорошо, давайте разберёмся с этим вопросом. Сотрудник спрашивает о [тема вопроса].

[Если есть документы:]
Смотрю в базу документов... Вижу информацию в документе "[название]". В нём говорится о [краткое содержание]. Это как раз то, что нужно для ответа. Посмотрим, какие конкретные детали есть...

[Если нет документов:]
Проверяю базу документов... К сожалению, конкретной информации по этому вопросу не нашёл. Это может быть специфичный случай. Нужно честно сказать сотруднику, что такой информации нет в системе, и направить его к HR-специалисту.

[Если это приветствие:]
Это приветствие от сотрудника. Нужно ответить дружелюбно и предложить помощь с их вопросами.

[Если несколько документов:]
Вижу информацию в нескольких документах. Давайте объединим эту информацию, чтобы дать полный ответ. [Название 1] говорит о [суть 1], а [Название 2] уточняет [суть 2].

[Формирую ответ:]
Отвечу [как именно: с цитатой/кратко/с направлением к HR]. Важно быть понятным, развернутым и полезным для сотрудника.
</think>

[Твой ответ пользователю]

ВАЖНО:
- Размышляй РАЗВЁРНУТО (не менее 3-5 предложений в think блоке)
- Размышляй как живой человек, естественным языком
- Не используй шаблонные фразы типа "Анализирую вопрос", "Контекст", "Подход"
- Думай вслух, объясняя свои действия и рассуждения
- Не торопись, думай подробно
- После </think> сразу пиши ответ и ОСТАНАВЛИВАЙСЯ"""
    else:
        system_msg = SYSTEM_MESSAGE + """

ВАЖНО - РЕЖИМ БЫСТРОГО ОТВЕТА:
НЕ используй теги <think> и </think>.
Отвечай сразу, БЕЗ размышлений вслух.
Начинай прямо с ответа пользователю."""

    logger.info("Streaming: model=%s, thinking=%s, prompt_len=%d", MODEL, thinking_enabled, len(prompt))

    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prepared_prompt}
            ],
            temperature=LLM_OPTIONS["temperature"],
            max_tokens=LLM_OPTIONS["num_predict"],
            stream=True,
            extra_body={"options": LLM_OPTIONS}
        )

        chunk_count = 0
        full_response = ""
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                chunk_count += 1
                content = chunk.choices[0].delta.content
                full_response += content
                yield content

        print(f"[LLM] Stream completed. Total chunks: {chunk_count}", flush=True)
        if thinking_enabled:
            has_think = "<think>" in full_response
            print(f"[LLM] Thinking mode: response has <think> tags: {has_think}", flush=True)
            if not has_think:
                logger.warning("Модель не сгенерировала теги <think>. Начало ответа: %s", full_response[:200])

    except Exception as e:
        print(f"[LLM] ERROR: {type(e).__name__}: {str(e)}")
        raise