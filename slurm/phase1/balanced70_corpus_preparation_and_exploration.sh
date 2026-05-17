#!/bin/bash

#SBATCH --job-name="corpus_prep_explore"
#SBATCH --account=3192105
#SBATCH --partition=stud
#SBATCH --qos=stud

#SBATCH --chdir=/home/3192105/nlp_project

#SBATCH --output=logs/out/%x_%j.out
#SBATCH --error=logs/err/%x_%j.err

#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

cd /home/3192105/nlp_project

# ------------------------------------------------------------
# Interpreted as half-open bins:
#   [1970,1980), [1980,1990), ... [2010,2020)
# which correspond to 1970_1979, 1980_1989, ..., 2010_2019
# ------------------------------------------------------------
BIN_EDGES="1980,1990,2000,2010,2020"
BASE_RUN_ID="$(echo "${BIN_EDGES}" | tr ',' '_')"

# ------------------------------------------------------------
# Choose one of:
#   BALANCE_MODE="equal_tokens"       -> bin balancing only
#   BALANCE_MODE="genre_fixed_quotas" -> pooled genre-balanced run
# ------------------------------------------------------------
BALANCE_MODE="genre_fixed_quotas"
BALANCE_STRATIFY_BY="tag"
BALANCE_SEED=47

GENRE_KEEP="pop,rock,rb,country,rap"
GENRE_SONG_QUOTAS="pop:55817,rock:25645,rb:5044,country:4510,rap:3338"

if [[ "${BALANCE_MODE}" == "equal_tokens" ]]; then
  RUN_ID_SUFFIX="__equal_tokens_stratify-${BALANCE_STRATIFY_BY}_seed${BALANCE_SEED}"
else
  RUN_ID_SUFFIX="__genre_balanced_pop-rock-rb-country-rap_seed${BALANCE_SEED}"
fi

RUN_ID="${BASE_RUN_ID}${RUN_ID_SUFFIX}"
OUT_DIR="results/phase1/corpus_preparation_and_exploration/${RUN_ID}"

mkdir -p "${OUT_DIR}"

source nlp_proj_env/bin/activate
echo "Working directory: $(pwd)"
echo "Python: $(which python)"
python --version
echo "BIN_EDGES=${BIN_EDGES}"
echo "BALANCE_MODE=${BALANCE_MODE}"
echo "BALANCE_STRATIFY_BY=${BALANCE_STRATIFY_BY}"
echo "GENRE_KEEP=${GENRE_KEEP}"
echo "GENRE_SONG_QUOTAS=${GENRE_SONG_QUOTAS}"
echo "BALANCE_SEED=${BALANCE_SEED}"
echo "OUT_DIR=${OUT_DIR}"

python src/phase1/corpus_preparation_and_exploration.py \
  --input-dir data/genius-lyrics-cleaned \
  --output-dir "${OUT_DIR}" \
  --bin-edges "${BIN_EDGES}" \
  --targets "love,heart,baby,kiss,touch,forever,mine,desire,hurt,broken" \
  --thresholds "5,10,20,50" \
  --top-n 100 \
  --balance-mode "${BALANCE_MODE}" \
  --balance-stratify-by "${BALANCE_STRATIFY_BY}" \
  --balance-seed "${BALANCE_SEED}" \
  --genre-keep "${GENRE_KEEP}" \
  --genre-song-quotas "${GENRE_SONG_QUOTAS}" \
  --dedup-adjacent-lines
