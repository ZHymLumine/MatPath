#!/usr/bin/env bash
# Graph-CoT agent runner for material synthesis QA datasets.
#
# Ablation axes controlled by nested loops:
#   TOOL_MODE  : generic (4 tools) | material (20 tools)
#   PLAN_MODE  : none | rule | llm
#
# Results directory layout:
#   <RESULT_ROOT>/<model>/<dataset>/<tool_mode>_<plan_mode>/results[_mcq].jsonl

set -e

# ── Model ──────────────────────────────────────────────────────────────────────
LLM_VERSION="Qwen/Qwen2.5-7B-Instruct"
export CUDA_VISIBLE_DEVICES=7
export HF_TOKEN=${HF_TOKEN}

MAX_STEPS=10
# ── Configurable experiment axes (override via env vars) ───────────────────────
TOOL_MODES="${TOOL_MODES:-material}"
PLAN_MODES="${PLAN_MODES:-none rule}"
FORCE_RERUN="${FORCE_RERUN:-0}"

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GRAPH_ROOT="${SCRIPT_DIR}/../../../graphs"
DATA_ROOT="${SCRIPT_DIR}/../../data/processed_data"
RESULT_ROOT="${SCRIPT_DIR}/../results"
EVAL_SCRIPT="${SCRIPT_DIR}/../../eval.py"

SIMPLE_MODEL_NAME="${LLM_VERSION//\//-}"

# ── Unified data-file names ───────────────────────────────────────────────────
FREE_DATA_FILE="test.json"
MCQ_DATA_FILE="testt_mcq.json"
if [[ ! -f "${DATA_ROOT}/matprov/${MCQ_DATA_FILE}" ]]; then
    MCQ_DATA_FILE="test_mcq.json"
fi

# ── Helper: run agent then evaluate ───────────────────────────────────────────
# Args: DATASET DATA_PATH GRAPH_FILE SAVE_FILE MODE TOOL_MODE PLAN_MODE [extra flags]
run_and_eval() {
    local DATASET="$1"
    local DATA_PATH="$2"
    local GRAPH_FILE="$3"
    local SAVE_FILE="$4"
    local MODE="$5"
    local TOOL_MODE="$6"
    local PLAN_MODE="$7"
    shift 7

    mkdir -p "$(dirname "${SAVE_FILE}")"

    # Skip existing non-empty result files unless FORCE_RERUN=1.
    if [[ "${FORCE_RERUN}" != "1" && -s "${SAVE_FILE}" ]]; then
        echo ">>> Skip existing result: ${SAVE_FILE}"
        return
    fi

    echo ""
    echo ">>> Agent: ${DATASET} | mode=${MODE} | tools=${TOOL_MODE} | plan=${PLAN_MODE}"
    python "${SCRIPT_DIR}/../code/run.py" \
        --dataset     "${DATASET}" \
        --path        "${DATA_PATH}" \
        --graph_file  "${GRAPH_FILE}" \
        --save_file   "${SAVE_FILE}" \
        --llm_version "${LLM_VERSION}" \
        --max_steps   "${MAX_STEPS}" \
        --tool_mode   "${TOOL_MODE}" \
        --plan_mode   "${PLAN_MODE}" \
        "$@"

    # echo ">>> Evaluate: ${MODE} | tools=${TOOL_MODE} | plan=${PLAN_MODE}"
    # local EVAL_JSON="${SAVE_FILE%.jsonl}_eval.json"
    # python "${EVAL_SCRIPT}" \
    #     --result_file "${SAVE_FILE}" \
    #     --model       "${LLM_VERSION}" \
    #     --mode        "${MODE}" \
    #     --per_task \
    #     --save_json   "${EVAL_JSON}"
}

# ── Main loops ─────────────────────────────────────────────────────────────────
for DATASET in matprov matsyn25; do
    if [[ "${DATASET}" == "matprov" ]]; then
        GRAPH_FILE="${GRAPH_ROOT}/matprov_unified_graph.graphcot.json"
    else
        GRAPH_FILE="${GRAPH_ROOT}/matsyn25_unified_graph.graphcot.json"
    fi

    echo ""
    echo "======================================================================"
    echo " Dataset: ${DATASET} | Model: ${LLM_VERSION}"
    echo "======================================================================"

    for TOOL_MODE in ${TOOL_MODES}; do
        for PLAN_MODE in ${PLAN_MODES}; do
            VARIANT="${TOOL_MODE}_${PLAN_MODE}"
            RESULT_DIR="${RESULT_ROOT}/${SIMPLE_MODEL_NAME}/${DATASET}/${VARIANT}"

            echo ""
            echo "--- Variant: ${VARIANT} ---"

            # Free-generation
            run_and_eval \
                "${DATASET}" \
                "${DATA_ROOT}/${DATASET}" \
                "${GRAPH_FILE}" \
                "${RESULT_DIR}/results.jsonl" \
                "free" \
                "${TOOL_MODE}" \
                "${PLAN_MODE}" \
                --data_file "${DATA_ROOT}/${DATASET}/${FREE_DATA_FILE}"

            # MCQ
            run_and_eval \
                "${DATASET}" \
                "${DATA_ROOT}/${DATASET}" \
                "${GRAPH_FILE}" \
                "${RESULT_DIR}/results_mcq.jsonl" \
                "mcq" \
                "${TOOL_MODE}" \
                "${PLAN_MODE}" \
                --data_file "${DATA_ROOT}/${DATASET}/${MCQ_DATA_FILE}"
        done
    done
done

echo ""
echo "======================================================================"
echo " All done. Results under: ${RESULT_ROOT}/${SIMPLE_MODEL_NAME}/"
echo ""
echo " Variant naming: <tool_mode>_<plan_mode>"
echo "   generic_none     – 4 generic tools, no planning"
echo "   generic_rule     – 4 generic tools, rule-based plan"
echo "   generic_llm      – 4 generic tools, LLM-generated plan"
echo "   material_none    – 20 material tools, no planning"
echo "   material_rule    – 20 material tools, rule-based plan"
echo "   material_llm     – 20 material tools, LLM-generated plan"
echo "======================================================================"
