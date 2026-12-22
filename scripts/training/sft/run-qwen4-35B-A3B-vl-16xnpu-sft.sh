#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 SFT on 16 Ascend dies. Set HF_CHECKPOINT to the model directory.
# OpenSearch-VL: set TRAIN_JSONL (messages, tools, images), 50 steps by default.
# OpenR1-MM: set TRAIN_PARQUET (problem, solution, image), 200 steps by default.
# DATA_PATH can replace either path when DATASET is set explicitly.
# Optional overrides: NUM_STEPS, GLOBAL_BATCH_SIZE, SAVE_DIR, NPU_DEVICES.

set -e
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")

export ASCEND_COREDUMP_SIGNAL=none
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
export TMS_HOOK_MODE=preload
export HYDRA_FULL_ERROR=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}"
export RELAX_SFT_PREFETCH_RETRY="${RELAX_SFT_PREFETCH_RETRY:-1}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set HF_CHECKPOINT or MODEL_DIR}}"
if [[ -n "${TRAIN_JSONL:-}" && -n "${TRAIN_PARQUET:-}" ]]; then
    echo "Set only one of TRAIN_JSONL and TRAIN_PARQUET" >&2
    exit 1
fi
DATASET="${DATASET:-${TRAIN_PARQUET:+openr1mm}}"
DATASET="${DATASET:-opensearch-vl}"
case "$DATASET" in
    opensearch-vl)
        TRAIN_DATA="${TRAIN_JSONL:-${DATA_PATH:?Set TRAIN_JSONL or DATA_PATH}}"
        DATA_ARGS=(--input-key messages --tool-key tools --multimodal-keys '{"image":"images"}'
                   --sft-oversize-strategy keep)
        NUM_STEPS="${NUM_STEPS:-50}"
        ;;
    openr1mm)
        TRAIN_DATA="${TRAIN_PARQUET:-${DATA_PATH:?Set TRAIN_PARQUET or DATA_PATH}}"
        DATA_ARGS=(--input-key problem --label-key solution --multimodal-keys '{"image":"image"}'
                   --sft-oversize-strategy skip)
        NUM_STEPS="${NUM_STEPS:-200}"
        ;;
    *) echo "DATASET must be opensearch-vl or openr1mm" >&2; exit 1 ;;
esac
HF_CHECKPOINT="$(realpath -e -- "$HF_CHECKPOINT")"
TRAIN_DATA="$(realpath -e -- "$TRAIN_DATA")"
[[ -r "$HF_CHECKPOINT/config.json" ]] || { echo "Missing model config in $HF_CHECKPOINT" >&2; exit 1; }
[[ -f "$TRAIN_DATA" && -r "$TRAIN_DATA" ]] || { echo "Cannot read $TRAIN_DATA" >&2; exit 1; }
cd "${SCRIPT_DIR}/../../.."

if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${SCRIPT_DIR}/../../entrypoint/local-npu.sh"
fi
source "${SCRIPT_DIR}/../../models/qwen4-35B-A3B.sh"
MODEL_ARGS+=(--attention-output-gate --moe-shared-expert-gate)

EXP_NAME="qwen4-35B-A3B-${DATASET}-16xnpu"
RUN_NAME="${EXP_NAME}-${now}-$$"
OUT="${OUT:-${SAVE_DIR:-${EXP_DIR:-$PWD/exps}/checkpoints/${RUN_NAME}}}"
SEQ_LENGTH="${SEQ_LENGTH:-40960}"

TRAIN_ENV_JSON="$(printf '%s' \
    "{\"QWEN38_MEGA_MOE\":\"${QWEN38_MEGA_MOE:-1}\",\"QWEN38_HC_IMPL\":\"${QWEN38_HC_IMPL:-npu}\"," \
    "\"QWEN38_QSA_GROUP\":\"${QWEN38_QSA_GROUP:-1}\",\"QWEN38_QSA_INDEXER_IMPL\":\"${QWEN38_QSA_INDEXER_IMPL:-auto}\"," \
    '"QWEN4_EXP_PLE_TABLE_IN_DCP":"1"}')"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --trust-remote-code
   --megatron-to-hf-mode bridge
   --num-rollout "${NUM_STEPS}"
   --save "${OUT}/native"
   --save-interval "${SAVE_INTERVAL:-${NUM_STEPS}}"
   --save-hf "${OUT}/hf-{rollout_id}"
)

SFT_ARGS=(
   --loss-type sft
   --prompt-data "${TRAIN_DATA}"
   "${DATA_ARGS[@]}"
   --apply-chat-template
   --apply-chat-template-kwargs '{"preserve_thinking":true}'
   --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-1024}"
   --sft-invalid-multimodal-strategy error
   --rollout-max-context-len "${SEQ_LENGTH}"
   --seq-length "${SEQ_LENGTH}"
   --global-batch-size "${GLOBAL_BATCH_SIZE:-128}"
   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${SEQ_LENGTH}"
   --calculate-per-token-loss
   --per-rank-fetch
   --sft-prefetch-num-workers 2
   --sft-tq-timeout-minutes 90
)

MTP_ARGS=(
   --mtp-num-layers 0
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --pipeline-model-parallel-size 2
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1
   --moe-grouped-gemm
   --moe-router-score-function softmax
   --moe-token-dispatcher-type alltoall
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --recompute-loss-function
   --no-gradient-accumulation-fusion
   --sft-chunked-logits
   --sft-logits-chunk-size 1024
   --no-rope-fusion
   --colocate
   --no-offload-train
   --sequence-parallel
   --qkv-format thd
   --bf16
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR:-1e-5}"
   --lr-decay-style constant
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.999
   --clip-grad 1.0
   --use-distributed-optimizer
   --optimizer-cpu-offload
   --optimizer-offload-fraction 1.0
   --use-precision-aware-optimizer
)

MISC_ARGS=(
   --freeze-vision-model
   --freeze-vision-projection
   --freeze-params-name-list "'(^|\.)vision_model\.'" "'self_attention\.indexer\.'" "'\.ple\.ple_embedding\.weight$'"
   --seed 1234
   --attention-dropout 0
   --hidden-dropout 0
   --attention-backend flash
   --use-flash-attn
   --train-env-vars "${TRAIN_ENV_JSON}"
)

echo "${DATASET} input: ${TRAIN_DATA}"
echo "Checkpoint output: ${OUT}"
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOBS_ADDRESS:-http://${MASTER_ADDR:-127.0.0.1}:8265}" \
   --submission-id "${RUN_NAME}" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON:-"{}"}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"sft":[1,0],"actor":[1,16]}' \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 16 \
   --sft-max-in-flight-steps 1 \
   --num-data-storage-units 2 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${MTP_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "$@"
