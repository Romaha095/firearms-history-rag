#!/bin/bash
#SBATCH --job-name=answer_download
#SBATCH --output=firearms_download_answer_%j.out
#SBATCH --error=firearms_download_answer_%j.err
#SBATCH --time=12:00:00

python download_models.py --roles answer
