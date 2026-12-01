#!/bin/bash
#SBATCH --job-name=firearms_chunk
#SBATCH --output=firearms_chunk_%j.out
#SBATCH --error=firearms_chunk_%j.err
#SBATCH --time=02:00:00

python chunk_text.py --input-dir artifacts/extraction --tokenizer models/embedding/tokenizer.json
