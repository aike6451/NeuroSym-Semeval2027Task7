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
#SBATCH --out=logs/eval-aya-%j.log
#SBATCH --error=logs/eval-aya-%j.log

module purge
module load anaconda
conda activate semeval

cd "/projects/$USER/NeuroSym/CLaS-SemEval-2027-main"

python evaluate.py \
    --gen-dir generations/tiny-aya-global/t1/english \
    | tee evaluations_aya_t1.txt