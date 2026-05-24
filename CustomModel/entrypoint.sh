#!/bin/bash
set -e
echo "[OLLAMA] Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

echo "[OLLAMA] Waiting for server to start..."
sleep 5

MAIN_MODEL="${LLM_MODEL:-qwen2.5:3b}"

# Проверяем и подтягиваем основную модель
if ! ollama list 2>/dev/null | grep -q "$MAIN_MODEL"; then
  echo "[OLLAMA] Pulling $MAIN_MODEL..."
  ollama pull "$MAIN_MODEL"
fi

# ⚠️ Spec-модель пока не создаём — фича не готова в Ollama 0.24.0
# Когда поддержка появится, добавьте:
# SPEC_MODEL="${MAIN_MODEL}-spec"
# if ! ollama list | grep -q "$SPEC_MODEL"; then
#   ollama create --experimental "$SPEC_MODEL" -f /tmp/Modelfile.spec 2>/dev/null && export LLM_MODEL="$SPEC_MODEL"
# fi

export LLM_MODEL="$MAIN_MODEL"
echo "[OLLAMA] ✅ Active model: $LLM_MODEL"
echo "[OLLAMA] Server ready on :11434"

wait $OLLAMA_PID