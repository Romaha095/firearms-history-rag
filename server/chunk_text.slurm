#!/bin/bash
#SBATCH --job-name=firearms_chunk
#SBATCH --output=firearms_chunk_%j.out
#SBATCH --error=firearms_chunk_%j.err
#SBATCH --time=02:00:00

cd "$SLURM_SUBMIT_DIR" || exit 1
if [[ $# -ne 1 ]]; then
    echo "Usage: sbatch server/chunk_text.slurm EXTRACTION_RUN_DIRECTORY" >&2
    exit 1
fi
exec .venv-models/bin/python server/chunk_text.py --input-dir "$1" --tokenizer server/models/embedding/tokenizer.json
