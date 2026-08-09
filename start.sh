#!/bin/bash
# Run after landing on a GPU node: source start.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OLLAMA_HOST=127.0.0.1:11500
pgrep -f "ollama serve" >/dev/null || (ollama serve > ~/ollama.log 2>&1 &)
sleep 5
conda activate rag
cd ~/modern_rag
echo "Ready on $HOSTNAME"
echo "Run: python chat.py ~/modern_rag/docs --ollama-host http://127.0.0.1:11500 --ollama-model llama3.1 --device cuda"
