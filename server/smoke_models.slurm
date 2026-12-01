#!/bin/bash
#SBATCH --job-name=firearms_smoke
#SBATCH --output=firearms_smoke_%j.out
#SBATCH --error=firearms_smoke_%j.err
#SBATCH --time=00:10:00

cd "$SLURM_SUBMIT_DIR" || exit 1
exec .venv-models/bin/python server/smoke_models.py "$@"
