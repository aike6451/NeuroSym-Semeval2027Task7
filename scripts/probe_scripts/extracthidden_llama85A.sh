#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=4GB
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00
#SBATCH --qos=blanca-clearlab2
#SBATCH --partition=blanca-clearlab2
#SBATCH --account=blanca-clearlab2
#SBATCH --output=wals85a_extract_%j.out
#SBATCH --error=wals85a_extract_%j.err

module purge
module load anaconda
conda activate semeval

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export HF_HOME=/projects/$USER/huggingface

cd "/projects/$USER/NeuroSym/CLaS-SemEval-2027-main"

python probing/extract_hidden85A.py \
    --data data/tatoeba_wals85A.csv \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --out artifacts/wals_85a \
    --batch-size 2 \
    --max-length 256 \
    --local-files-only
