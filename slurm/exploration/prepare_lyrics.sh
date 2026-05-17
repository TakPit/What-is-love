#!/bin/bash

#SBATCH --job-name="prepare_lyrics"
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

mkdir -p /home/3192105/nlp_project/results/tables/prepare_lyrics/clear1

source nlp_proj_env/bin/activate

echo "Running on host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python)"
python --version

python src/exploration/prepare_lyrics.py \
  --input-dir data/genius-lyrics-cleaned \
  --output-dir /home/3192105/nlp_project/results/tables/prepare_lyrics/clear1 \
  --min-year 1960 \
  --max-year 2019 \
  --example-rows 100 \
  --dedup-adjacent-lines
