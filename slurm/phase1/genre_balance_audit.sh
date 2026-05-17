#!/bin/bash

#SBATCH --job-name="genre_balance_audit"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud

#SBATCH --chdir=/home/3192105/nlp_project

#SBATCH --output=logs/out/%x_%j.out
#SBATCH --error=logs/err/%x_%j.err

#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -euo pipefail

cd /home/3192105/nlp_project

# ------------------------------------------------------------
# Main audit setting: start from the 1970s to reduce the 1960s bottleneck.
# Half-open bins:
#   [1970,1980), [1980,1990), ... [2010,2020)
# which correspond to 1970_1979, 1980_1989, ..., 2010_2019
# ------------------------------------------------------------
BIN_EDGES="1970,1980,1990,2000,2010,2020"
BASE_RUN_ID="$(echo "${BIN_EDGES}" | tr ',' '_')"
RUN_ID_SUFFIX="_v1"
RUN_ID="${BASE_RUN_ID}${RUN_ID_SUFFIX}"

INPUT_DIR="data/genius-lyrics-cleaned"
OUTPUT_ROOT="results/phase1/genre_balance_audit"
OUT_DIR="${OUTPUT_ROOT}/${RUN_ID}"

mkdir -p "${OUTPUT_ROOT}"
mkdir -p "${OUT_DIR}"

source nlp_proj_env/bin/activate

echo "Running on host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(which python)"
python --version
echo "BIN_EDGES=${BIN_EDGES}"
echo "RUN_ID=${RUN_ID}"
echo "INPUT_DIR=${INPUT_DIR}"
echo "OUT_DIR=${OUT_DIR}"
echo "NOTE: if configs/phase1/genre_mapping_v1.json or configs/genre_mapping_v1.json exists,"
echo "      the script will auto-load it and write collapsed + strategy outputs in the same run."

python src/phase1/genre_balance_audit.py \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUT_DIR}" \
  --bin-edges "${BIN_EDGES}"
