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

export RAG_ROLE=judge
export RAG_PYTHON="$SLURM_SUBMIT_DIR/.venv-models/bin/python"
exec bash "$SLURM_SUBMIT_DIR/server/models.slurm"
