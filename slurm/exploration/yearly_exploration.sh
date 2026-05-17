#!/bin/bash

#SBATCH --job-name="yearly_exploration"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud

#SBATCH --chdir=/home/3192105/nlp_project

#SBATCH --output=logs/out/%x_%j.out
#SBATCH --error=logs/err/%x_%j.err

#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
##SBATCH --gpus=1

### Commands

set -euo pipefail

cd /home/3192105/nlp_project

source nlp_proj_env/bin/activate

echo "Running on host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python)"
python --version

python src/exploration/yearly_exploration.py \
  --input-glob "data/genius-lyrics-cleaned/*.parquet" \
  --output-csv "results/tables/term_counts_by_year.csv"

echo "Done."