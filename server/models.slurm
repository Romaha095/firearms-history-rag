#!/bin/bash
#SBATCH --job-name=firearms_models
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=shard:30
#SBATCH --output=firearms_models_%j.out
#SBATCH --error=firearms_models_%j.err
#SBATCH --time=02:00:00

set -Eeuo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
PYTHON="${RAG_PYTHON:-python}"
export RAG_MODELS_DIR="${RAG_MODELS_DIR:-$PWD/server/models}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export RAG_ANSWER_URL="http://127.0.0.1:${RAG_ANSWER_PORT:-8101}"
export RAG_JUDGE_URL="http://127.0.0.1:${RAG_JUDGE_PORT:-8102}"
RAG_ROLE="${RAG_ROLE:-}"
RAG_CONTEXT="${RAG_CONTEXT:-8192}"
RAG_GPU_UTILIZATION="${RAG_GPU_UTILIZATION:-0.94}"

if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "Start through Slurm with a GPU allocation; CUDA_VISIBLE_DEVICES is missing." >&2
    exit 1
fi
case "$RAG_ROLE" in
    answer|judge) required=("$RAG_ROLE") ;;
    retrieval) required=(embedding reranker) ;;
    *) echo "Set RAG_ROLE to answer, judge, or retrieval." >&2; exit 1 ;;
esac
for role in "${required[@]}"; do
    if [[ ! -f "$RAG_MODELS_DIR/$role/config.json" ]]; then
        echo "Missing $role model at $RAG_MODELS_DIR/$role. Download models before submitting the job." >&2
        exit 1
    fi
done
"$PYTHON" -c 'import torch; assert torch.cuda.device_count() == 1, "Expected one allocated CUDA device"; print("GPU:", torch.cuda.get_device_name(0))'
"$PYTHON" -c 'import vllm, sentence_transformers, fastapi, uvicorn; print("vLLM:", vllm.__version__, "sentence-transformers:", sentence_transformers.__version__)'
echo "Starting $RAG_ROLE on $(hostname); CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

case "$RAG_ROLE" in
    answer)
        exec "$PYTHON" -m vllm.entrypoints.openai.api_server \
            --model "$RAG_MODELS_DIR/answer" --served-model-name answer --host 127.0.0.1 \
            --port "${RAG_ANSWER_PORT:-8101}" --dtype bfloat16 --max-model-len "$RAG_CONTEXT" \
            --max-num-seqs 1 --gpu-memory-utilization "$RAG_GPU_UTILIZATION" \
            --kv-cache-dtype bfloat16 --language-model-only --enforce-eager
        ;;
    judge)
        exec "$PYTHON" -m vllm.entrypoints.openai.api_server \
            --model "$RAG_MODELS_DIR/judge" --served-model-name judge --host 127.0.0.1 \
            --port "${RAG_JUDGE_PORT:-8102}" --dtype bfloat16 --max-model-len "$RAG_CONTEXT" \
            --max-num-seqs 1 --gpu-memory-utilization "$RAG_GPU_UTILIZATION" \
            --kv-cache-dtype bfloat16 --language-model-only --no-disable-hybrid-kv-cache-manager --enforce-eager
        ;;
    retrieval)
        exec "$PYTHON" -m uvicorn server.model_api:app --host 127.0.0.1 --port "${RAG_API_PORT:-8000}"
        ;;
esac
