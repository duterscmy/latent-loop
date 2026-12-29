#!/bin/bash
#SBATCH --account=ehpc-reg-2026r01-278-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%j.out
# Runs command lines one after another on a GH200 with the transformers version Ouro needs (borrowed from llm-merge-loop).
# Submit from the repository root:  sbatch -J name -t 00:15:00 scripts/run_ouro.sbatch "command 1" "command 2"
set -eo pipefail
R=$SLURM_SUBMIT_DIR
cd "$R"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
export PYTHONPATH=$R/../llm-merge-loop/.cache/ouro-transformers-4.54.1:$R PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_MODULES_CACHE=$R/.cache/hf_modules
echo "job=$SLURM_JOB_ID node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for c in "$@"; do echo "[$(date +%T)] $c"; bash -eo pipefail -c "$c"; done
echo "[$(date +%T)] done"
