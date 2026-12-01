#!/bin/bash
#SBATCH --job-name=judge_download
#SBATCH --output=firearms_download_judge_%j.out
#SBATCH --error=firearms_download_judge_%j.err
#SBATCH --time=12:00:00

python download_models.py --roles judge
