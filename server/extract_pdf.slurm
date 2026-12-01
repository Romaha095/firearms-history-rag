#!/bin/bash
#SBATCH --job-name=firearms_extract
#SBATCH --output=firearms_extract_%j.out
#SBATCH --error=firearms_extract_%j.err
#SBATCH --time=02:00:00

python extract_pdf.py
