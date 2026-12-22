#!/bin/bash
#SBATCH --job-name=lora_training
#SBATCH --account=p_lv_llmsecrets
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --licenses=horse
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

module purge
module load release/24.10 GCCcore/13.3.0 Python/3.12.3
WS_DIR=$(ws_find -F horse llm-lab)
source $WS_DIR/venv/bin/activate
export HF_HOME=$WS_DIR/.cache/huggingface
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=NO

export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
# adapter to train: saq or mcq
TASK=saq
srun python -u code/train.py $TASK
