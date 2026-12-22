#!/bin/bash
set -e

GOLD="/home/hanna/company-chatbot/app/data/eval/generation_gold.csv"
API_URL="http://localhost:8001/chat"
OLLAMA_URL="http://localhost:11434"
RESULTS_DIR="/home/hanna/company-chatbot/data/eval/resultsgb10"
mkdir -p "$RESULTS_DIR"

run_test() {
    local test_id=$1
    local collection=$2
    local embed_model=$3
    local llm=$4
    local strict_top=$5
    local strict_avg=$6
    local extra_flags=$7

    echo "=================================================="
    echo "TEST $test_id: collection=$collection llm=$llm"
    echo "=================================================="

    # Update .env
    sed -i "s|^QDRANT_COLLECTION=.*|QDRANT_COLLECTION=$collection|" .env
    sed -i "s|^EMBED_MODEL=.*|EMBED_MODEL=$embed_model|" .env
    sed -i "s|^LLM_MODEL=.*|LLM_MODEL=$llm|" .env
    sed -i "s|^STRICT_MIN_TOP_SCORE=.*|STRICT_MIN_TOP_SCORE=$strict_top|" .env
    sed -i "s|^STRICT_MIN_AVG_TOPK=.*|STRICT_MIN_AVG_TOPK=$strict_avg|" .env

    # Restart API
    docker compose restart api
    sleep 15

    # Run eval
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

# =====================
# PHASE A: Best Embedding (Fixed: llama3.1:8b + Medium threshold)
# =====================
run_test 1 "gb10_e5-large"           "/models/hf/intfloat__multilingual-e5-large" "llama3.1:8b" "0.45" "0.30" "--use-judge"
run_test 2 "gb10_bge_m3"             "/models/bge-m3"                              "llama3.1:8b" "0.45" "0.30" "--use-judge"
run_test 3 "gb10_all_mpnet"          "/models/all-mpnet-base-v2"                   "llama3.1:8b" "0.45" "0.30" "--use-judge"
run_test 4 "gb10_paraphrase_minilm"  "/models/paraphrase-multilingual-minilm"      "llama3.1:8b" "0.45" "0.30" "--use-judge"

echo "PHASE A COMPLETE - Check results and determine best embedding"
echo "Best embedding will be used in Phase B"

# =====================
# PHASE B: Best LLM (Fixed: best_embedding + Medium threshold)
# UPDATE best_embedding BELOW after Phase A
# =====================
BEST_EMBED_COLLECTION="gb10_bge_m3"       # UPDATE after Phase A
BEST_EMBED_MODEL="/models/bge-m3"          # UPDATE after Phase A

run_test 5 "$BEST_EMBED_COLLECTION" "$BEST_EMBED_MODEL" "mistral-nemo:12b" "0.45" "0.30" "--use-judge"
run_test 6 "$BEST_EMBED_COLLECTION" "$BEST_EMBED_MODEL" "gemma2:9b"        "0.45" "0.30" "--use-judge"
run_test 7 "$BEST_EMBED_COLLECTION" "$BEST_EMBED_MODEL" "mixtral:8x7b"     "0.45" "0.30" "--use-judge"
run_test 8 "$BEST_EMBED_COLLECTION" "$BEST_EMBED_MODEL" "neural-chat:7b"   "0.45" "0.30" "--use-judge"

echo "PHASE B COMPLETE - Check results and determine best LLM"

# =====================
# PHASE C: Best Threshold (Fixed: best_embedding + best_llm)
# UPDATE both below after Phase B
# =====================
BEST_LLM="llama3.1:8b"   # UPDATE after Phase B

run_test 9  "$BEST_EMBED_COLLECTION" "$BEST_EMBED_MODEL" "$BEST_LLM" "0.70" "0.55" "--use-judge"
run_test 10 "$BEST_EMBED_COLLECTION" "$BEST_EMBED_MODEL" "$BEST_LLM" "0.15" "0.10" "--use-judge"
run_test 11 "$BEST_EMBED_COLLECTION" "$BEST_EMBED_MODEL" "$BEST_LLM" "0"    "0"    "--use-judge"

echo "PHASE C COMPLETE - Check results and determine best threshold"
echo "ALL PHASES COMPLETE"
