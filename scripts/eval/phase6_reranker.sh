#!/bin/bash
set -e

GOLD="/home/hanna/company-chatbot/app/data/eval/generation_gold.csv"
API_URL="http://localhost:8001/chat"
OLLAMA_URL="http://localhost:11434"
RESULTS_DIR="/home/hanna/company-chatbot/data/eval/resultsgb10"

run_test() {
    local test_id=$1
    local prefilter=$2
    local chat_k=$3
    local label=$4

    echo "=================================================="
    echo "TEST $test_id: PREFILTER=$prefilter CHAT_K=$chat_k label=$label"
    echo "=================================================="

    # Only change reranker parameters, keep everything else the same
    sed -i "s|^PREFILTER_FOR_RERANK=.*|PREFILTER_FOR_RERANK=$prefilter|" .env
    sed -i "s|^CHAT_K_RERANK=.*|CHAT_K_RERANK=$chat_k|" .env
    sed -i "s|^USE_RERANKER=.*|USE_RERANKER=true|" .env

    docker compose up -d --force-recreate api
    sleep 30

    python scripts/eval/Answer_eval_enhanced.py \
        --gold "$GOLD" \
        --api-url "$API_URL" \
        --ollama-url "$OLLAMA_URL" \
        --judge-model "llama3.1:8b" \
        --out-jsonl "$RESULTS_DIR/phase6_${test_id}.jsonl" \
        --use-judge

    echo "Test $test_id complete!"
}

cd /home/hanna/company-chatbot

# Same tests as Phase 3, now with llama3.1:8b
run_test "K10_baseline" 10 10 "K=10_baseline"
run_test "K6_assumed"   6  4  "K=6_current_assumed_optimal"
run_test "K4_minimal"   4  4  "K=4_minimal"
run_test "K15_high"     15 15 "K=15_high"

# Also test no reranker
sed -i "s|^USE_RERANKER=.*|USE_RERANKER=false|" .env
docker compose up -d --force-recreate api
sleep 30
python scripts/eval/Answer_eval_enhanced.py \
    --gold "$GOLD" \
    --api-url "$API_URL" \
    --ollama-url "$OLLAMA_URL" \
    --judge-model "llama3.1:8b" \
    --out-jsonl "$RESULTS_DIR/phase6_K0_noreranker.jsonl" \
    --use-judge
echo "No reranker test complete!"

# Restore K=6 at the end
sed -i "s|^PREFILTER_FOR_RERANK=.*|PREFILTER_FOR_RERANK=6|" .env
sed -i "s|^CHAT_K_RERANK=.*|CHAT_K_RERANK=4|" .env
sed -i "s|^USE_RERANKER=.*|USE_RERANKER=true|" .env
docker compose up -d --force-recreate api

echo "=================================================="
echo "PHASE 6 RERANKER COMPLETE!"
echo "Compare results vs Phase 3:"
echo "  Phase 3 winner (mistral): K=6 → 69% correctness, 9.9s"
echo "  Phase 6 winner (llama):   ???"
echo "=================================================="
