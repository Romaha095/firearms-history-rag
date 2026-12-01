#!/bin/bash
#SBATCH --job-name=firearms_retrieval
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=shard:30
#SBATCH --output=firearms_retrieval_%j.out
#SBATCH --error=firearms_retrieval_%j.err
#SBATCH --time=02:00:00

python -m uvicorn model_api:app --host 127.0.0.1 --port 8000
