#!/bin/bash
#RAG/entrypoint.sh
set -e

echo "[RAG] Запуск RAG-системы..."

# Проверяем и гарантируем доступность embedding модели (используем cache_folder)
EMBEDDING_MODEL="intfloat/multilingual-e5-base"
CACHE_DIR="/app/models_cache"

echo "[RAG] Checking embedding model: $EMBEDDING_MODEL"
echo "[RAG] Cache directory: $CACHE_DIR"

# Показываем что есть в кеше для отладки
echo "[RAG] Cache contents:"
ls -la "$CACHE_DIR/" || echo "[RAG] Cache directory does not exist"

# Проверяем есть ли модель в кеше
MODEL_DIR="$CACHE_DIR/models--intfloat--multilingual-e5-base"
if [ -d "$MODEL_DIR" ]; then
    echo "[RAG] ✅ Embedding model already cached!"
else
    echo "[RAG] Embedding model not found in cache. Downloading..."
    echo "[RAG] This will take 2-3 minutes (~500MB download)..."
fi

# Загружаем модель (быстро если в кеше, долго если скачивает)
python3 << 'PYTHON_SCRIPT'
import os
import pathlib

os.environ["HF_HOME"] = "/app/models_cache"
os.environ["TRANSFORMERS_CACHE"] = "/app/models_cache"
os.environ["SENTENCE_TRANSFORMERS_CACHE"] = "/app/models_cache"

from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-base"
CACHE_DIR = pathlib.Path("/app/models_cache")
MODEL_CACHE_PATH = CACHE_DIR / "models--intfloat--multilingual-e5-base"

# Проверяем есть ли модель в кеше
model_exists = MODEL_CACHE_PATH.exists() and list(MODEL_CACHE_PATH.glob("snapshots/*"))

try:
    if model_exists:
        # Модель есть в кеше - загружаем оффлайн
        print("[RAG] Loading model from cache (offline mode)...")
        model = SentenceTransformer(MODEL, cache_folder="/app/models_cache", local_files_only=True)
    else:
        # Модели нет - скачиваем (требуется интернет)
        print("[RAG] Model not in cache, downloading (requires internet)...")
        model = SentenceTransformer(MODEL, cache_folder="/app/models_cache")

    print("[RAG] ✅ Embedding model ready!")
except Exception as e:
    print(f"[RAG] ❌ Failed to load embedding model: {e}")
    print("[RAG] Make sure you have internet connection for first-time download")
    exit(1)
PYTHON_SCRIPT

# Запускаем основное приложение
echo "[RAG] Starting uvicorn server..."
exec uvicorn --host 0.0.0.0 --port 9000 --workers 2 --forwarded-allow-ips "*" main:app
