#!/bin/bash

#SBATCH --job-name="run_focus_axes"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud

#SBATCH --chdir=/home/3192105/nlp_project
#SBATCH --output=/home/3192105/nlp_project/logs/out/run_focus_axes_%j.out
#SBATCH --error=/home/3192105/nlp_project/logs/err/run_focus_axes_%j.err

#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail

cd /home/3192105/nlp_project
source nlp_proj_env/bin/activate

# Change these values for a new run.
RUN_NAME="try1"

CONFIG="results/second_phase/focus_inventory/${RUN_NAME}/focus_inventory_config1.json"
ITEM_SUMMARY="results/second_phase/focus_inventory/${RUN_NAME}/${RUN_NAME}.item_summary.csv"
ALIGNED_ROOT="results/alignment/sgns/run2/sgns_baseline_mc20_w4_d300_e5_1970_2010_clear1"
OUTPUT_DIR="results/second_phase/focus_axes/${RUN_NAME}"

mkdir -p "$OUTPUT_DIR"

python src/second_phase/run_focus_axes.py \
  --config "$CONFIG" \
  --item-summary "$ITEM_SUMMARY" \
  --aligned-root "$ALIGNED_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  --embedding-template "{decade}/model/{decade}.kv" \
  --overwrite
