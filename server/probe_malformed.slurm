#!/bin/bash
#SBATCH --job-name=firearms_format_probe
#SBATCH --output=firearms_format_probe_%j.out
#SBATCH --error=firearms_format_probe_%j.err
#SBATCH --time=00:20:00

python ../evaluation/probe_malformed.py "firearms-format-probe-${SLURM_JOB_ID}.json"
