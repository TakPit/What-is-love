#!/bin/bash

#SBATCH --job-name="align_and_displace"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --chdir=/home/3192105/nlp_project
#SBATCH --output=/home/3192105/nlp_project/logs/out/align_and_displace_%j.out
#SBATCH --error=/home/3192105/nlp_project/logs/err/align_and_displace_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00

set -euo pipefail

cd /home/3192105/nlp_project
source nlp_proj_env/bin/activate

# Target words
TARGETS="love,heart,baby,kiss,touch,forever,mine,desire,hurt,broken"

# Alignment settings.
ANCHOR_MIN_COUNT=100
MAX_ANCHOR_WORDS=20000
EVAL_FRACTION=0.10
MIN_EVAL_WORDS=500
MAX_EVAL_WORDS=2000
NORMALIZE_FOR_OP=1
TARGET_NEIGHBORS_TOPN=20

# Displacement settings.
PAIR_MIN_COUNT=100
STABLE_MIN_COUNT=100
NEIGHBORS_TOPN=20
INSPECT_TOP_K_PER_PAIR=50
INSPECT_TOP_K_RANGE=100

# Safety.
OVERWRITE=0

# Directories
BIN_EDGES="1980,1990,2000,2010,2020"
BASE_RUN_ID="$(echo "${BIN_EDGES}" | tr ',' '_')"
RUN_ID_SUFFIX="__genre_balanced_pop-rock-rb-country-rap_seed47"
RUN_ID="${BASE_RUN_ID}${RUN_ID_SUFFIX}"

INPUT_RUN_DIR="results/phase1/training/sgns/${RUN_ID}"
ALIGNMENT_OUTPUT_DIR="results/phase1/alignment/sgns/${RUN_ID}"
DISPLACEMENT_OUTPUT_DIR="results/phase1/displacement/sgns/${RUN_ID}"

mkdir -p "results/phase1/alignment/sgns"
mkdir -p "results/phase1/displacement/sgns"

if [[ "${OVERWRITE}" == "1" ]]; then
  rm -rf "${ALIGNMENT_OUTPUT_DIR}" "${DISPLACEMENT_OUTPUT_DIR}"
fi

CMD=(
  python src/phase1/align_and_displace.py
  --input-run-dir "${INPUT_RUN_DIR}"
  --alignment-output-dir "${ALIGNMENT_OUTPUT_DIR}"
  --displacement-output-dir "${DISPLACEMENT_OUTPUT_DIR}"
  --targets "${TARGETS}"
  --anchor-min-count "${ANCHOR_MIN_COUNT}"
  --max-anchor-words "${MAX_ANCHOR_WORDS}"
  --eval-fraction "${EVAL_FRACTION}"
  --min-eval-words "${MIN_EVAL_WORDS}"
  --max-eval-words "${MAX_EVAL_WORDS}"
  --target-neighbors-topn "${TARGET_NEIGHBORS_TOPN}"
  --pair-min-count "${PAIR_MIN_COUNT}"
  --stable-min-count "${STABLE_MIN_COUNT}"
  --neighbors-topn "${NEIGHBORS_TOPN}"
  --inspect-top-k-per-pair "${INSPECT_TOP_K_PER_PAIR}"
  --inspect-top-k-range "${INSPECT_TOP_K_RANGE}"
)

if [[ "${NORMALIZE_FOR_OP}" == "1" ]]; then
  CMD+=(--normalize-for-op)
fi

if [[ "${OVERWRITE}" == "1" ]]; then
  CMD+=(--overwrite)
fi

"${CMD[@]}"
