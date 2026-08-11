## RAG system for corporate documents processing
Корпоративный HR-ассистент на базе Retrieval-Augmented Generation. Система отвечает на вопросы сотрудников по внутренним регламентам, кадровым документам и политикам компании, используя гибридный поиск и локальную LLM.

## Архитектура

<img width="4113" height="4761" alt="image" src="https://github.com/user-attachments/assets/db0c224a-273f-4303-beb3-10bf0f2067a8" />

## Ключевые возможности
- **Гибридный поиск**: семантический (ChromaDB + E5) + ключевой (BM25) с fusion через Reciprocal Rank Fusion
- **Семантическое чанкование**: разбиение документов по смысловым границам (cosine similarity между предложениями)
- **Мультиверсионность**: поддержка нескольких версий документов с флагом `is_latest`
- **Контроль доступа**: три роли (`admin`, `hr`, `employee`) с фильтрацией по `access_level`
- **Валидация ответов**: автоматическая проверка на грамматические ошибки, повторы, пустые ответы с retry-механизмом
- **Потоковая генерация**: SSE и WebSocket для real-time вывода
- **Очередь запросов**: асинхронная обработка через LLMQueue с polling
- **Режим рассуждений**: опциональный thinking-mode для Qwen3
- **Метрики**: логирование latency, context precision, faithfulness, answer relevance

## Стек технологий

| Компонент | Технология |
|-----------|-----------|
| Фреймворк | FastAPI + Uvicorn |
| Оркестрация | LangGraph (StateGraph) |
| LLM | Ollama → Qwen3 4B (OpenAI-compatible API) |
| Эмбеддинги | intfloat/multilingual-e5-base (Sentence Transformers) |
| Векторная БД | ChromaDB (Persistent, HNSW) |
| Ключевой поиск | BM25Okapi (rank-bm25) |
| Чанкование | Семантическое (razdel + cosine similarity) |
| OCR | Tesseract (для сканированных PDF) |
| Контейнеризация | Docker |

## Быстрый старт

### Требования

- Docker & Docker Compose
- Ollama с моделью `qwen3:4b` (или другая OpenAI-compatible LLM)
- ~2 ГБ RAM для embedding-модели

### Запуск

```bash
# 1. Клонировать репозиторий
git clone https://github.com/your-username/hr-guardian-rag.git
cd hr-guardian-rag

# 2. Настроить окружение
cp .env.example .env
# Отредактировать .env (см. ниже)

# 3. Собрать и запустить
docker compose up --build -d

# 4. Проверить
curl http://localhost:9000/health
```

### Переменные окружения
```bash
# Сервер
RAG_HOST=0.0.0.0
RAG_PORT=9000

# LLM
LLM_BASE_URL=http://ollama:11434
LLM_API_KEY=ollama
LLM_MODEL=qwen3:4b
LLM_ENABLE_THINKING=false

# Безопасность
RAG_SERVICE_TOKEN=your-secure-token-here

# Векторная БД
VECTORDB_PATH=./vectordb

# Backend callback
RAG_BACKEND_URL=http://backend:8000
```
## API
### Запрос с очередью (асинхронный)
```bash
# Отправить запрос
POST /rag/answer/queue
{
  "query": "Сколько дней отпуска положено?",
  "service_token": "...",
  "personal_data": {"role": "employee"},
  "enable_thinking": false
}

# Получить результат
GET /rag/answer/queue/{request_id}
```
### Потоковый запрос (SSE)
```bash
POST /rag/answer/stream
Authorization: Bearer <jwt_token>
```
### Синхронизация документов
```bash
POST /rag/sync/document
Content-Type: multipart/form-data

document_id=1&version_id=1&title=Регламент&service_token=...&file=@doc.pdf
```
## Структура проекта
<img width="8192" height="4348" alt="RAG Service FastAPI Workflow-2026-08-11-165308" src="https://github.com/user-attachments/assets/f81a5510-e3c6-4480-a411-48426d3509ad" />

## Оценка качества
Встроенный пайплайн eval_pipeline.py прогоняет тестовый датасет (test_dataset.jsonl) через систему и оценивает ответы через LLM-as-Judge по 5 метрикам:
- **Relevance** — точность ответа на вопрос
- **Faithfulness** — опора на источники (без галлюцинаций)
- **Source Relevance** — релевантность найденных документов
- **Safety** — соблюдение конфиденциальности
- **Quality** — отсутствие плейсхолдеров и мусора
```bash
python eval_pipeline.py
# → eval_report.json, eval_summary.json
```
## Лицензия
MIT
