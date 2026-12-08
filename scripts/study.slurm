#!/bin/bash
#SBATCH --job-name=hallway
#SBATCH --array=0-399
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
set -eu
cd "${SLURM_SUBMIT_DIR}"
python -m src.run all --shard "$SLURM_ARRAY_TASK_ID" --shards 400 --output "${STUDY_OUTPUT:-outputs}"
