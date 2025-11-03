#!/bin/bash
#SBATCH -p gpu                       # Specify partition [Compute/Memory/GPU]
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH -t 00:10:00
#SBATCH -J lanta-ocr

# Usage: sbatch submit.sh <input_image_path> <output_text_path>

PROJECT_DIR="/project/thaisc/putt/lanta-ocr"

export HF_HUB_CACHE="$PROJECT_DIR/.cache/huggingface"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/huggingface"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

module load cray-python/3.11.7

source $PROJECT_DIR/venv/bin/activate

date

python $PROJECT_DIR/inference.py -i $1 -o $2

date
