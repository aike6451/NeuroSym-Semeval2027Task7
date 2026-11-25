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

python run_steeredrev.py \
    --track t1 \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --direction artifacts/simple_probe_65a/directions/hi_vs_de.npy \
    --layer 19 \
    --alpha -7.0 \
    --language-directions artifacts/language_vectors/t1 \
    --language-alpha 6.0