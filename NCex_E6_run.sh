#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=120:00:00
#SBATCH --output=%x.%j.out
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang

# ─────────────────────────────────────────────────────────────────────────────
# NCex E6, one Slurm job per variant: train -> metrics on every split -> xai, in this order, on one GPU, so each variant
# takes one slot of NC_submit_all.sh's MAX_SLURM. The steps are the unchanged NCex_E6_train.sh / NCex_E6_eval.sh, run
# with bash inside this job (their #SBATCH lines are ignored).
#   sbatch NCex_E6_run.sh <RUN_ID> <MODEL> <VARIANT> <DATASET> <SPLITS> [XAI...]
#   SPLITS  comma list of val | test, e.g. val,test
#   XAI     zero or more of NCEX_XAI_METHODS (trained variants only)
#   VARIANT frozen | segloss<λ>: train, then metrics, then xai
#           full | stage1: no training (the reference checkpoint / the Stage-I network), metrics only, no xai
#           (NC_submit_all.sh submits these with --time=02:00:00)
# Resume: a step whose output exists is skipped (train: train_done; metrics: the part CSV; xai: its done marker), so a
#   rerun after a TIMEOUT / failure goes on where it stopped. A train run in this job reruns every later step (their old
#   outputs are stale). RERUN_DONE=1 reruns everything.
# Exit: 1 if the training fails (nothing after it runs) or any metrics step failed (the others still run), so merge
#   (afterok) never runs on missing parts. A failed xai only logs [error]: merge needs the metrics, and its missing done
#   marker makes the next NC_submit_all.sh resubmit this job ([resume] ... COMPLETED but its output is missing), which
#   then skips the finished train / metrics and reruns the xai.
# Wall time: training up to 48 h (NCex_E6_train.sh) + metrics (minutes) + xai (up to 72 h) -> 120 h.
# multi-seed: SEED=<k> [SEED_MODE=split|train] sbatch ... (the steps read the same SEED; RUN_SUFFIX for the done-tests)
# ─────────────────────────────────────────────────────────────────────────────
source ./NCex_sbatch_common.sh || exit 1
source ./multiseed_env.sh || exit 1   # RUN_SUFFIX of this seed's outputs
usage() { echo "usage: sbatch $0 <RUN_ID> <MODEL> <VARIANT> <DATASET> <val|test[,...]> [XAI...]" >&2; exit 1; }
[ $# -ge 5 ] || usage
RUN_ID=$1; MODEL_TAG=$2; VARIANT=$3; DATASET=$4; SPLITS=${5//,/ }
shift 5
XAIS=("$@")

# every check before any step runs
nc_name_ok RUN_ID "${RUN_ID}" && nc_name_ok DATASET "${DATASET}" || exit 1
[[ "${DATASET}" == *binary* ]] || { echo "DATASET ${DATASET} is not binary (--nb_classes 2 is hardcoded)" >&2; exit 1; }
case "${VARIANT}" in
    stage1) [ "${MODEL_TAG}" = "SAIL" ] || { echo "stage1 is SAIL's Stage-I network: MODEL must be SAIL" >&2; exit 1; } ;;
    *)      e6_variant_ok "${MODEL_TAG}" "${VARIANT}" || exit 1 ;;
esac
[ -n "${SPLITS// /}" ] || usage
for S in ${SPLITS}; do
    case "$S" in val|test) ;; *) echo "Bad split '$S' (val|test)" >&2; exit 1 ;; esac
done
for X in "${XAIS[@]}"; do
    nc_in_list "$X" "${NCEX_XAI_METHODS[@]}" || { echo "Unknown XAI method '$X' (${NCEX_XAI_METHODS[*]})" >&2; exit 1; }
done
case "${VARIANT}" in full|stage1)
    [ ${#XAIS[@]} -eq 0 ] || { echo "no xai for ${VARIANT} (E6 runs xai on trained variants only)" >&2; exit 1; } ;;
esac

redo() { [ "${RERUN_DONE:-0}" = "1" ] || [ "${TRAINED}" = "1" ]; }   # rerun a step even if its output exists
TRAINED=0
case "${VARIANT}" in
    full|stage1) ;;
    *)
        if [ "${RERUN_DONE:-0}" != "1" ] &&
            train_done "$(e6_ckpt_dir "${RUN_ID}" "${MODEL_TAG}" "${VARIANT}" "${DATASET}")" "$(e6_epochs "${MODEL_TAG}")"; then
            echo "== [skip] train done: ${MODEL_TAG} ${VARIANT}"
        else
            echo "== train ${MODEL_TAG} ${VARIANT}"
            bash NCex_E6_train.sh "${RUN_ID}" "${MODEL_TAG}" "${VARIANT}" "${DATASET}" ||
                { echo "[error] train failed: ${MODEL_TAG} ${VARIANT}" >&2; exit 1; }
            TRAINED=1
        fi ;;
esac

RC=0
for S in ${SPLITS}; do
    if ! redo && [ -f "$(e6_part_csv "${RUN_ID}" "${MODEL_TAG}" "${VARIANT}" "${DATASET}" "$S")" ]; then
        echo "== [skip] metrics done: ${MODEL_TAG} ${VARIANT} $S"; continue
    fi
    echo "== metrics ${MODEL_TAG} ${VARIANT} $S"
    bash NCex_E6_eval.sh "${RUN_ID}" metrics "${MODEL_TAG}" "${VARIANT}" "$S" "${DATASET}" ||
        { echo "[error] metrics failed: ${MODEL_TAG} ${VARIANT} $S" >&2; RC=1; }
done
for X in "${XAIS[@]}"; do
    if ! redo && [ -f "$(e6_xai_marker "${RUN_ID}" "${MODEL_TAG}" "${VARIANT}" "${DATASET}" "$X")" ]; then
        echo "== [skip] xai done: ${MODEL_TAG} ${VARIANT} $X"; continue
    fi
    echo "== xai ${MODEL_TAG} ${VARIANT} $X"
    # not in RC: merge (afterok) needs the metrics only; the missing marker makes NC_submit_all.sh resubmit this job
    bash NCex_E6_eval.sh "${RUN_ID}" xai "${MODEL_TAG}" "${VARIANT}" "$X" "${DATASET}" ||
        echo "[error] xai failed: ${MODEL_TAG} ${VARIANT} $X (no done marker; rerun NC_submit_all.sh)" >&2
done
exit ${RC}
