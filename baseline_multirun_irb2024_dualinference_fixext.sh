#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=%x.%j.out
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang

date;hostname;pwd

module load conda
conda activate retfound_new

# Dual (late-fusion) inference on the LINEAR-PROBE checkpoints of the OCT and CFP RETFound models, all 17 tasks.
# The linear-probe checkpoints were trained with (ADDCMD=--fix_extractor, ADDCMD2=""):
#   $MODEL_DIR/<TASK>_all_split-IRB2024_v5-all-RETFound_mae_nature{OCT,CFP}-{OCT,CFP}-bs16ep50lr5e-4optadamw-roc_auceval-trsub<SUBSETNUM>---fix_extractor-/checkpoint-best.pth
# Results go to --task <TASK>_all_split-IRB2024_v5-all-DualViT-OCT-bs16ep50lr5e-4optadamw-defaulteval-trsub<SUBSETNUM>-fixext/
#
# Usage:
#   sbatch baseline_multirun_irb2024_dualinference_fixext.sh infernce_retfound_UFirb2024v5_dualvit_fixext.sh 0              # one job, tasks run sequentially (like the original wrapper)
#   bash   baseline_multirun_irb2024_dualinference_fixext.sh infernce_retfound_UFirb2024v5_dualvit_fixext.sh 0 sbatch      # one sbatch per task (run from the login node)
#   bash   baseline_multirun_irb2024_dualinference_fixext.sh infernce_retfound_UFirb2024v5_dualvit_fixext.sh 0 sbatch add  # group: all|main|add|sys
# Inline mode submitted through the guard (skipped if a job with that name is queued/running, GUARD_MAX_* caps apply if you set them):
#   python3 slurm_guard.py submit -- sbatch -J rfdual_lp_all baseline_multirun_irb2024_dualinference_fixext.sh infernce_retfound_UFirb2024v5_dualvit_fixext.sh 0
#
# Finished / running tasks are skipped (./slurm_guard.py): a task whose job (rfdual_lp_<task>) is queued/running, whose
# wandb run (project RETFound_MAE, name = the --task string above, matched exactly) is running, or which finished on
# wandb with test_roc_auc is not run (inline) / not submitted (sbatch); in sbatch mode a task over a
# GUARD_MAX_* cap you set (none by default) is held. Re-run later to continue. Environment:
#   DRY_RUN=1 (print only; all checks are still made)  MODEL_DIR=<dir> (linear-probe checkpoints, default below)
#   GUARD=0 (no checks)  GUARD_FORCE=1 (run anyway)  GUARD_WANDB=0  GUARD_LIMIT=0  GUARD_ON_LIMIT=hold|wait
#   GUARD_MAX_GPUS/CPUS/MEM/JOBS/SUBMIT (caps you set; none = no limit)  GUARD_PYTHON (default python3)  GUARD_WANDB_PYTHON (python with wandb)

SCRIPT=${1:-"infernce_retfound_UFirb2024v5_dualvit_fixext.sh"}
SUBSETNUM=${2:-"0"} # 0, 500, 1000
RUNMODE=${3:-"inline"} # inline | sbatch
GROUP=${4:-"all"}
export DRY_RUN=${DRY_RUN:-0}
MODEL="DualViT"
FINETUNED_MODEL="DualViT_natureOCT"
LR="5e-4"
weight_decay="0.05"
Eval_score="default"
Modality="OCT" # CFP, OCT, OCT_CFP
MODEL_DIR=${MODEL_DIR:-"/orange/ruogu.fang/tienyuchang/RETfound_results"}
# suffix of the linear-probe checkpoint dir: -trsub<SUBSETNUM>-<ADDCMD>-<ADDCMD2>/ with ADDCMD=--fix_extractor and empty ADDCMD2
LP_SUFFIX="-trsub${SUBSETNUM}---fix_extractor-"

NUM_K=0

MAIN_DATASETS=(AMD_all_split Cataract_all_split DR_all_split Glaucoma_all_split DR_binary_all_split Glaucoma_binary_all_split)
MAIN_CLASSES=(2 2 6 6 2 2)
ADD_DATASETS=(DME_all_split CSR_all_split Drusen_all_split ERM_all_split MH_all_split CRVO_CRAO_all_split PVD_all_split RNV_all_split DME_binary_all_split)
ADD_CLASSES=(5 2 2 2 2 2 2 2 2)
SYS_DATASETS=(Diabetes_all_split DKD_all_split)
SYS_CLASSES=(2 2)
case "$GROUP" in
    all)  DATASETS=("${MAIN_DATASETS[@]}" "${ADD_DATASETS[@]}" "${SYS_DATASETS[@]}"); CLASSES=("${MAIN_CLASSES[@]}" "${ADD_CLASSES[@]}" "${SYS_CLASSES[@]}") ;;
    main) DATASETS=("${MAIN_DATASETS[@]}"); CLASSES=("${MAIN_CLASSES[@]}") ;;
    add)  DATASETS=("${ADD_DATASETS[@]}");  CLASSES=("${ADD_CLASSES[@]}") ;;
    sys)  DATASETS=("${SYS_DATASETS[@]}");  CLASSES=("${SYS_CLASSES[@]}") ;;
    *) echo "ERROR: group must be all|main|add|sys (got '$GROUP')" >&2; exit 1 ;;
esac

# ---- submission guard (./slurm_guard.py; under sbatch $0 is a spool copy, so also look in the submit dir) ------------
if [ -z "${GUARD_PY:-}" ]; then
    for _g in "$(dirname "$0")/slurm_guard.py" "${SLURM_SUBMIT_DIR:-.}/slurm_guard.py" ./slurm_guard.py; do
        if [ -f "$_g" ]; then GUARD_PY="$_g"; break; fi
    done
fi
guard() { "${GUARD_PYTHON:-python3}" "${GUARD_PY:-slurm_guard.py}" "$@"; }
export GUARD_RUN_ID="run$$-$(date +%s)"   # one id per launcher run: GUARD_MAX_SUBMIT and DRY_RUN totals count this run only
rx_escape() { printf '%s' "$1" | sed 's/[][\.*^$+?(){}|]/\\&/g'; }
G_SUB=0; G_FIN=0; G_RUN=0; G_HELD=0; G_FAIL=0; G_STOP=""; N_NOCKPT=0
guard_count() {  # $1 = exit code of slurm_guard.py; returns 1 when the launcher must stop
    case "$1" in
        0)  G_SUB=$((G_SUB + 1)) ;;
        10) G_FIN=$((G_FIN + 1)) ;;
        11) G_RUN=$((G_RUN + 1)) ;;
        20) G_HELD=$((G_HELD + 1)) ;;   # over a GUARD_MAX_* cap you set: reported, go on with the next task
        40) G_FAIL=$((G_FAIL + 1)) ;;
        *)  G_FAIL=$((G_FAIL + 1)); G_STOP="guard error (exit $1)"; return 1 ;;
    esac
}
guard_summary() {
    local verb=submitted
    if [ "$RUNMODE" != "sbatch" ]; then verb=ran; fi
    if [ "$DRY_RUN" = "1" ]; then
        if [ "$RUNMODE" = "sbatch" ]; then verb="would submit"; else verb="would run"; fi
    fi
    local msg="SUMMARY: $verb $G_SUB | skipped finished $G_FIN | skipped running/queued $G_RUN | held by cap $G_HELD | checkpoints missing $N_NOCKPT"
    [ "$G_FAIL" -gt 0 ] && msg="$msg | failed $G_FAIL"
    [ "$G_HELD" -gt 0 ] && msg="$msg | held tasks: re-run this command later (or raise the cap)"
    [ -n "$G_STOP" ] && msg="$msg | stopped early ($G_STOP)"
    [ -n "$G_STOP" ] || [ "$N_NOCKPT" -gt 0 ] && msg="$msg | re-run this command later; finished and running tasks are skipped"
    echo "$msg"
}
script_var() {  # <script> <var>: value of the first `var=value` line (quotes stripped)
    sed -n "s/^$2=[\"']\{0,1\}\([^\"' ]*\).*/\1/p" "$1" 2>/dev/null | tr -d '\r' | head -1
}
# wandb run name = --task of the inference script (main_dualmodel_inference.py: name = args.task)
TASK_TEMPLATE='--task $STUDY-${data_type}-all-$FINETUNED_MODEL-${Modality}-bs${BATCH_SIZE}ep${Epochs}lr${LR}opt${OPTIMIZER}-${Eval_score}eval-trsub${SUBSETNUM}-fixext/ '
S_DT=$(script_var "$SCRIPT" data_type); S_FM=$(script_var "$SCRIPT" FINETUNED_MODEL); S_BS=$(script_var "$SCRIPT" BATCH_SIZE)
S_EP=$(script_var "$SCRIPT" Epochs); S_OPT=$(script_var "$SCRIPT" OPTIMIZER)
WANDB_OK=1
if ! grep -qF -- "$TASK_TEMPLATE" "$SCRIPT" 2>/dev/null || [ -z "$S_DT" ] || [ -z "$S_FM" ] || [ -z "$S_BS" ] || [ -z "$S_EP" ] || [ -z "$S_OPT" ]; then
    echo "WARNING: $SCRIPT does not have the expected --task template: wandb check disabled (SLURM job-name check only)" >&2
    WANDB_OK=0
fi

for i in "${!DATASETS[@]}"
do
    DATASET="${DATASETS[$i]}"
    NUM_CLASS="${CLASSES[$i]}"
    OCT_CKPT="$MODEL_DIR/$DATASET-IRB2024_v5-all-RETFound_mae_natureOCT-OCT-bs16ep50lr5e-4optadamw-roc_auceval${LP_SUFFIX}/checkpoint-best.pth"
    CFP_CKPT="$MODEL_DIR/$DATASET-IRB2024_v5-all-RETFound_mae_natureCFP-CFP-bs16ep50lr5e-4optadamw-roc_auceval${LP_SUFFIX}/checkpoint-best.pth"
    if [ ! -f "$OCT_CKPT" ] || [ ! -f "$CFP_CKPT" ]; then
        echo "WARNING: skipping $DATASET, linear-probe checkpoint missing:"
        [ -f "$OCT_CKPT" ] || echo "  $OCT_CKPT"
        [ -f "$CFP_CKPT" ] || echo "  $CFP_CKPT"
        N_NOCKPT=$((N_NOCKPT + 1))
        continue
    fi
    echo "Running dataset: $DATASET with num_class=$NUM_CLASS (RUNMODE=$RUNMODE)"
    JOB="rfdual_lp_${DATASET%_all_split}"
    FILTER=()
    if [ "$WANDB_OK" = "1" ]; then
        RUN_NAME="${DATASET}-${S_DT}-all-${S_FM}-${Modality}-bs${S_BS}ep${S_EP}lr${LR}opt${S_OPT}-${Eval_score}eval-trsub${SUBSETNUM}-fixext/"
        FILTER=(--wandb-project RETFound_MAE --wandb-metric test_roc_auc --wandb-regex "^$(rx_escape "$RUN_NAME")\$")
    fi
    if [ "$RUNMODE" = "sbatch" ]; then
        guard submit "${FILTER[@]}" -- sbatch --job-name=$JOB $SCRIPT $DATASET $OCT_CKPT $CFP_CKPT $LR $NUM_CLASS $weight_decay $Eval_score $Modality $SUBSETNUM
        rc=$?
        guard_count $rc || break
    else
        guard check --job-name "$JOB" "${FILTER[@]}"
        rc=$?
        guard_count $rc || break
        [ $rc -eq 0 ] || continue
        echo "bash $SCRIPT $DATASET $OCT_CKPT $CFP_CKPT $LR $NUM_CLASS $weight_decay $Eval_score $Modality $SUBSETNUM"
        if [ "$DRY_RUN" != "1" ]; then
            bash $SCRIPT $DATASET $OCT_CKPT $CFP_CKPT $LR $NUM_CLASS $weight_decay $Eval_score $Modality $SUBSETNUM
        fi
    fi
done
guard_summary
