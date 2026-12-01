#!/bin/bash
#SBATCH --job-name=firearms_index
#SBATCH --output=firearms_index_%j.out
#SBATCH --error=firearms_index_%j.err
#SBATCH --time=02:00:00

python build_index.py
