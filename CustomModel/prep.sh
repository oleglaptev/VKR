#!/bin/sh
set -e

# Запускаем Ollama в фоне для подготовки образа
ollama serve &
sleep 10

MAIN_MODEL="${LLM_MODEL:-qwen2.5:3b}"

echo "[PREP] Pulling main model: $MAIN_MODEL"
ollama pull "$MAIN_MODEL"

# Когда поддержка появится, раскомментируйте блок ниже:
#
# DRAFT_MODEL="${LLM_DRAFT_MODEL:-qwen2.5:0.5b}"
# SPEC_MODEL="${MAIN_MODEL}-spec"
# echo "[PREP] Pulling draft model: $DRAFT_MODEL"
# ollama pull "$DRAFT_MODEL"
# cat > /tmp/Modelfile.spec <<EOF
# FROM $MAIN_MODEL
# DRAFT $DRAFT_MODEL
# EOF
# ollama create --experimental "$SPEC_MODEL" -f /tmp/Modelfile.spec 2>/dev/null || true
# rm -f /tmp/Modelfile.spec

echo "[PREP] ✅ Model $MAIN_MODEL ready."
kill $(pidof ollama) 2>/dev/null || true