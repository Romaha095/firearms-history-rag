#!/bin/bash
#SBATCH --job-name=firearms_download
#SBATCH --output=firearms_download_%j.out
#SBATCH --error=firearms_download_%j.err
#SBATCH --time=12:00:00

cd "$SLURM_SUBMIT_DIR" || exit 1
exec .venv-models/bin/python server/download_models.py
