#!/bin/bash
#SBATCH --job-name=firearms_extract
#SBATCH --output=firearms_extract_%j.out
#SBATCH --error=firearms_extract_%j.err
#SBATCH --time=02:00:00

cd "$SLURM_SUBMIT_DIR" || exit 1
exec .venv-models/bin/python server/extract_pdf.py
