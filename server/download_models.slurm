#!/bin/bash
#SBATCH --job-name=model_download
#SBATCH --output=firearms_download_models.out
#SBATCH --error=firearms_download_models.err
#SBATCH --time=12:00:00

python download_models.py
