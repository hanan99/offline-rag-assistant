#!/bin/bash
set -e

GOLD="/home/hanna/company-chatbot/app/data/eval/generation_gold.csv"
API_URL="http://localhost:8001/chat"
OLLAMA_URL="http://localhost:11434"
RESULTS_DIR="/home/hanna/company-chatbot/data/eval/resultsgb10"

run_test() {
    local test_id=$1
    local collection=$2
    local embed_model=$3
    local llm=$4
    local strict_top=$5
    local strict_avg=$6
    local extra_flags=$7

    echo "=================================================="
    echo "TEST $test_id: collection=$collection llm=$llm threshold=$strict_top"
    echo "=================================================="

    sed -i "s|^QDRANT_COLLECTION=.*|QDRANT_COLLECTION=$collection|" .env
    sed -i "s|^EMBED_MODEL=.*|EMBED_MODEL=$embed_model|" .env
    sed -i "s|^LLM_MODEL=.*|LLM_MODEL=$llm|" .env
    sed -i "s|^STRICT_MIN_TOP_SCORE=.*|STRICT_MIN_TOP_SCORE=$strict_top|" .env
    sed -i "s|^STRICT_MIN_AVG_TOPK=.*|STRICT_MIN_AVG_TOPK=$strict_avg|" .env

    docker compose up -d --force-recreate api
    sleep 20

    python scripts/eval/Answer_eval_enhanced.py \
        --gold "$GOLD" \
        --api-url "$API_URL" \
        --ollama-url "$OLLAMA_URL" \
        --judge-model "llama3.1:8b" \
        --out-jsonl "$RESULTS_DIR/test_${test_id}_retry.jsonl" \
        $extra_flags

    echo "Test $test_id complete!"
}

cd /home/hanna/company-chatbot

# Re-run with lower threshold (0.15) for smaller models
run_test 3 "gb10_all_mpnet"         "/models/all-mpnet-base-v2"              "llama3.1:8b" "0.15" "0.10" "--use-judge"
run_test 4 "gb10_paraphrase_minilm" "/models/paraphrase-multilingual-minilm" "llama3.1:8b" "0.15" "0.10" "--use-judge"

echo "=================================================="
echo "PHASE A RETRY COMPLETE!"
echo "=================================================="
