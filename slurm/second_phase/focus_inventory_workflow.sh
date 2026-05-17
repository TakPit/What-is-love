#!/bin/bash

#SBATCH --job-name="focus_inventory_workflow"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --chdir=/home/3192105/nlp_project
#SBATCH --output=/home/3192105/nlp_project/logs/out/focus_inventory_workflow_%j.out
#SBATCH --error=/home/3192105/nlp_project/logs/err/focus_inventory_workflow_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail

cd /home/3192105/nlp_project

source nlp_proj_env/bin/activate

# CHANGE ONLY THESE TWO FOR A NEW RUN.
RUN_NAME="try1"
MIN_COUNT=20

CONFIG="results/second_phase/focus_inventory/focus_inventory_config1.json"
ALIGNED_ROOT="results/alignment/sgns/run2/sgns_baseline_mc20_w4_d300_e5_1970_2010_clear1"
OUTPUT_DIR="results/second_phase/focus_inventory/${RUN_NAME}"

mkdir -p "$OUTPUT_DIR"

python src/second_phase/focus_inventory_workflow.py \
  --config "$CONFIG" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  --aligned-root "$ALIGNED_ROOT" \
  --embedding-template "{decade}/model/{decade}.kv" \
  --freq-template "{decade}/reports/{decade}.vocab.csv" \
  --min-count "$MIN_COUNT" \
  --overwrite
