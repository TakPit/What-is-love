#!/bin/bash

#SBATCH --job-name="run_semantic_axes"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --chdir=/home/3192105/nlp_project
#SBATCH --output=/home/3192105/nlp_project/logs/out/run_semantic_axes_%j.out
#SBATCH --error=/home/3192105/nlp_project/logs/err/run_semantic_axes_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

REPO_DIR="/home/3192105/nlp_project"
cd "$REPO_DIR"

source nlp_proj_env/bin/activate


BIN_EDGES="1980,1990,2000,2010,2020"
BASE_RUN_ID="$(echo "${BIN_EDGES}" | tr ',' '_')"
RUN_ID_SUFFIX="__genre_balanced_pop-rock-rb-country-rap_seed47"
RUN_ID="${BASE_RUN_ID}${RUN_ID_SUFFIX}"

PHASE1_READY_JSON="results/phase1/alignment/sgns/${RUN_ID}/phase2_ready.json"

CONFIG="results/phase2/semantic_axes_preparation/semantic_axes_config4.json"
OUTPUT_ROOT="results/phase2/semantic_axes"

NEIGHBORS_K=15
PAIR_MODE="targets_only"
PAIR_WORDS_FILE=""
OVERWRITE=1

CMD=(
  python src/phase2/run_semantic_axes.py
  --config "$CONFIG"
  --phase1-ready-json "$PHASE1_READY_JSON"
  --output-root "$OUTPUT_ROOT"
  --neighbors-k "$NEIGHBORS_K"
  --pair-mode "$PAIR_MODE"
)

if [[ -n "$PAIR_WORDS_FILE" ]]; then
  CMD+=(--pair-words-file "$PAIR_WORDS_FILE")
fi

if [[ "$OVERWRITE" == "1" ]]; then
  CMD+=(--overwrite)
fi

"${CMD[@]}"
