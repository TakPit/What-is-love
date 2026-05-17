#!/bin/bash

#SBATCH --job-name="train_sgns_decades"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud

#SBATCH --chdir=/home/3192105/nlp_project

#SBATCH --output=logs/out/%x_%j.out
#SBATCH --error=logs/err/%x_%j.err

#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00

### Commands

set -euo pipefail

cd /home/3192105/nlp_project

mkdir -p results/training/sgns/run2

source nlp_proj_env/bin/activate

python src/training/train_sgns_decades.py \
  --input-dir results/tables/prepare_lyrics/clear1/sentences_by_decade \
  --output-dir results/training/sgns/run2 \
  --run-name sgns_baseline_mc20_w4_d300_e5_1970_2010_clear1 \
  --decades 1970,1980,1990,2000,2010 \
  --vector-size 300 \
  --window 4 \
  --min-count 20 \
  --epochs 5 \
  --negative 5 \
  --sample 1e-4 \
  --workers 4
