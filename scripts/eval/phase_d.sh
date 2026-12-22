#!/bin/bash
set -e

GOLD="/home/hanna/company-chatbot/app/data/eval/generation_gold.csv"
API_URL="http://localhost:8001/chat"
OLLAMA_URL="http://localhost:11434"
RESULTS_DIR="/home/hanna/company-chatbot/data/eval/resultsgb10"
mkdir -p "$RESULTS_DIR"

# ⚠️ UPDATE ALL after Phase A, B, C results!
BEST_EMBED_COLLECTION="gb10_e5-large"
BEST_EMBED_MODEL="/models/hf/intfloat__multilingual-e5-large"
SECOND_EMBED_COLLECTION="gb10_bge_m3"
SECOND_EMBED_MODEL="/models/bge-m3"
BEST_LLM="llama3.1:8b"
SECOND_LLM="mistral-nemo:12b"
THIRD_LLM="gemma2:9b"
BEST_TOP="0.45"
BEST_AVG="0.30"
SECOND_TOP="0.70"
SECOND_AVG="0.55"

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
    sleep 30

    python scripts/eval/Answer_eval_enhanced.py \
        --gold "$GOLD" \
        --api-url "$API_URL" \
        --ollama-url "$OLLAMA_URL" \
        --judge-model "llama3.1:8b" \
        --out-jsonl "$RESULTS_DIR/test_${test_id}.jsonl" \
        $extra_flags

    echo "Test $test_id complete!"
}

cd /home/hanna/company-chatbot

run_test 12 "$SECOND_EMBED_COLLECTION" "$SECOND_EMBED_MODEL" "$BEST_LLM"    "$BEST_TOP"   "$BEST_AVG"   "--use-judge"
run_test 13 "$BEST_EMBED_COLLECTION"   "$BEST_EMBED_MODEL"   "$SECOND_LLM"  "$BEST_TOP"   "$BEST_AVG"   "--use-judge"
run_test 14 "$SECOND_EMBED_COLLECTION" "$SECOND_EMBED_MODEL" "$SECOND_LLM"  "$BEST_TOP"   "$BEST_AVG"   "--use-judge"
run_test 15 "$BEST_EMBED_COLLECTION"   "$BEST_EMBED_MODEL"   "$THIRD_LLM"   "$BEST_TOP"   "$BEST_AVG"   "--use-judge"
run_test 16 "$SECOND_EMBED_COLLECTION" "$SECOND_EMBED_MODEL" "$THIRD_LLM"   "$BEST_TOP"   "$BEST_AVG"   "--use-judge"
run_test 17 "$BEST_EMBED_COLLECTION"   "$BEST_EMBED_MODEL"   "$BEST_LLM"    "$SECOND_TOP" "$SECOND_AVG" "--use-judge"

echo "=================================================="
echo "PHASE D COMPLETE!"
echo "UPDATE phase_e.sh with confirmed best combination!"
echo "=================================================="
