#!/bin/bash

#SBATCH --job-name="sanity_check_corpus"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud

#SBATCH --chdir=/home/3192105/nlp_project

#SBATCH --output=logs/out/%x_%j.out
#SBATCH --error=logs/err/%x_%j.err

#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00

### Commands

set -euo pipefail

cd /home/3192105/nlp_project

mkdir -p results/tables/sanity_check_corpus

source nlp_proj_env/bin/activate

python src/exploration/sanity_check_corpus.py \
  --input-dir results/tables/prepare_lyrics/sentences_by_decade \
  --output-dir results/tables/sanity_check_corpus \
  --targets "love,heart,baby,kiss,touch,forever,mine,desire,hurt,broken" \
  --thresholds "5,10,20,50"