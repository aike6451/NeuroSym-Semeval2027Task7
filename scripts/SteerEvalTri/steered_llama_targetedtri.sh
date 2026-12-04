#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=4GB
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --qos=blanca-clearlab2
#SBATCH --partition=blanca-clearlab2
#SBATCH --account=blanca-clearlab2
#SBATCH --out=logs/%j.log
#SBATCH --error=logs/%j.log

module purge
module load anaconda
conda activate semeval

export MKL_THREADING_LAYER=GNU

export HF_HOME=/projects/$USER/huggingface

cd "/projects/$USER/NeuroSym/CLaS-SemEval-2027-main"

python run_steered_targetedtrirev.py \
    --track t1 \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --instruction none \
    --language-directions artifacts/language_vectors/t1 \
    --language-alpha 6.0 \
    --direction artifacts/simple_probe_47a/directions/hi_vs_de.npy \
    --direction-2 artifacts/simple_probe_85a/directions/de_vs_hi.npy \
    --direction-3 artifacts/simple_probe_65a/directions/hi_vs_de.npy \
    --layer 15 \
    --layer-3 19 \
    --alpha 0.0 \
    --alpha-2 0.0 \
    --alpha-3 0.0 \
    --alpha-by-target "ar=0,de=0,en=0,es=0,fr=0,ja=0,zh=0,ru=0,hi=0,ko=0" \
    --alpha-2-by-target "ar=0,de=0,en=0,es=0,fr=0,ja=0,zh=0,ru=0,hi=0,ko=0" \
    --alpha-3-by-target "ar=1.0,de=1.0,en=-9.0,es=3.0,fr=7.0,ja=-3.0,zh=0,ru=3.0,hi=0,ko=-1.0"