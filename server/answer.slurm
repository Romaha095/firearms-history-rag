#!/bin/bash
#SBATCH --job-name=firearms_answer
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=shard:30
#SBATCH --output=firearms_answer_%j.out
#SBATCH --error=firearms_answer_%j.err
#SBATCH --time=02:00:00

python -m vllm.entrypoints.openai.api_server --model models/answer --served-model-name answer --host 127.0.0.1 --port 8101 --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 --gpu-memory-utilization 0.94 --kv-cache-dtype bfloat16 --language-model-only --enforce-eager
