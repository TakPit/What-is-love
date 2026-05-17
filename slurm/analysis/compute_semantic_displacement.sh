#!/bin/bash

#SBATCH --job-name="compute_semantic_displacement"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud

#SBATCH --chdir=/home/3192105/nlp_project

#SBATCH --output=/home/3192105/nlp_project/logs/out/compute_semantic_displacement_%j.out
#SBATCH --error=/home/3192105/nlp_project/logs/err/compute_semantic_displacement_%j.err

#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00

### Commands

set -euo pipefail

cd /home/3192105/nlp_project

mkdir -p results/displacement/sgns/run2

source nlp_proj_env/bin/activate

python src/analysis/compute_semantic_displacement.py \
  --aligned-run-dir results/alignment/sgns/run2/sgns_baseline_mc20_w4_d300_e5_1970_2010_clear1 \
  --output-dir results/displacement/sgns/run2/sgns_baseline_mc20_w4_d300_e5_1970_2010_clear1 \
  --decades 1970,1980,1990,2000,2010 \
  --targets love,heart,baby,kiss,touch,forever,mine,desire,hurt,broken
