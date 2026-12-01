#!/bin/bash
#SBATCH --job-name=firearms_smoke
#SBATCH --output=firearms_smoke_%j.out
#SBATCH --error=firearms_smoke_%j.err
#SBATCH --time=00:10:00

python smoke_models.py "$@"
