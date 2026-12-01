#!/bin/bash
#SBATCH --job-name=firearms_judge
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=shard:30
#SBATCH --output=firearms_judge_%j.out
#SBATCH --error=firearms_judge_%j.err
#SBATCH --time=02:00:00

python prepare_judge_config.py
python -m vllm.entrypoints.openai.api_server --model models/judge-q4/gemma-3-27b-it-q4_0.gguf --tokenizer models/judge-tokenizer --hf-config-path models/judge-text-config --served-model-name judge --host 127.0.0.1 --port 8102 --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 --gpu-memory-utilization 0.94 --kv-cache-dtype bfloat16 --no-disable-hybrid-kv-cache-manager
