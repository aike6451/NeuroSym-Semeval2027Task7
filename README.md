# NeuroSym-Semeval2027Task7
CSCI7000 Course Project - Semeval 2027 CLaS task Entry

Required Models:
meta-llama/Llama-3.1-8B-Instruct
CohereLabs/tiny-aya-global

--All $USER instances refer to your CU User ID--

# CURC Setup:
1. Clone Github Repo to new path at CURC under: /projects/$USER/
2. ssh in to CURC, cd to folder location.
3. Create Python 3.12 Conda environment using: conda create -n semeval python=3.12 -y
4. Open up Confa environment using: conda activate semeval
5. Confirm correct version of Python using: python --version
6. Get latest version of PIP Install using: python -m pip install --upgrade pip
7. Install requirements using: pip install -r requirements.txt
8. Set up HF access token on your CURC user.

   8a. On your HF account go to Access Tokens/+Create New Token, make a token with the "Read" preset. Copy it.

   8b. Add to user setting on CURC. (I need to find out what file this was)

9. With your HF account, sign the Llama and Tiny Aya access forms here:

   https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct

   https://huggingface.co/CohereLabs/tiny-aya-global

# Running Model Generation:
1. Once ssh'ed into CURC (fresh, no Conda environments open) run jobs via generation scripts such as:

   sbatch /projects/$USER/NeuroSym/CLaS-SemEval-2027-main/scripts/baseline_aya.sh

   sbatch /projects/$USER/NeuroSym/CLaS-SemEval-2027-main/scripts/baseline_llama.sh

   1a. On first run of TinyAya and Llama, this script format will download the models to your directory at /projects/$USER/huggingface

2. This will output 90 .json files to CLaS-SemEval-2027-main/generations/

# Evaluation:
1. Once generation finished, run the respective evaluation script:

   sbatch /projects/$USER/NeuroSym/CLaS-SemEval-2027-main/scripts/eval_aya.sh

   sbatch /projects/$USER/NeuroSym/CLaS-SemEval-2027-main/scripts/eval_llama.sh

3. This will output:
   
   A summary file to folder root at CLaS-SemEval-2027-main/evaluation_model_track.txt.

   Actual scores .json to:
   
      CLaS-SemEval-2027-main/generations/tiny-aya-global/t1/
   
      CLaS-SemEval-2027-main/generations/Llama-3.1-8B-Instruct/t1/
