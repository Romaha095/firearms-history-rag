#!/bin/bash
#SBATCH --job-name=firearms_evaluation
#SBATCH --output=firearms_evaluation_%j.out
#SBATCH --error=firearms_evaluation_%j.err
#SBATCH --time=02:00:00

python ../evaluation/known_cases.py --output "firearms-known-cases-${SLURM_JOB_ID}.jsonl" --models "Qwen3.5-27B GPTQ INT4; Gemma 3 27B QAT Q4_0 GGUF; Qwen3-Embedding-8B; Qwen3-Reranker-4B; exact checkpoint revisions not yet recorded"
