#! /bin/bash
# Submit one sbatch per task for all 17 UF benchmark tasks (main 6 + add 9 + systemic 2; no PD, no *_filtered/*_fbinary).
# Same positional interface as baseline_multirun_irb2024.sh (positional 5 = Num_CLASS is accepted but ignored: the class
# count is set per task below). Optional 13th argument selects a group: all (default) | main | add | sys.
#
# Linear probing = pass --fix_extractor as ADDCMD. The per-task script then writes to
#   <TASK>_all_split-IRB2024_v5-all-<FINETUNED_MODEL>-<Modality>-bs16ep50lr5e-4optadamw-<Eval_score>eval-trsub<SUBSETNUM>---fix_extractor-/
# (wandb run name = the same string).
#
#bash baseline_multirun_irb2024_17tasks.sh finetune_retfound_UFbenchmark_irb2024v5.sh RETFound_mae RETFound_mae_natureOCT 5e-4 2 0.05 roc_auc OCT 0 --fix_extractor
#bash baseline_multirun_irb2024_17tasks.sh finetune_retfound_UFbenchmark_irb2024v5.sh RETFound_mae RETFound_mae_natureCFP 5e-4 2 0.05 roc_auc CFP 0 --fix_extractor
#bash baseline_multirun_irb2024_17tasks.sh finetune_retfound_UFbenchmark_irb2024v5.sh RETFound_mae RETFound_mae_natureOCT 5e-4 2 0.05 roc_auc OCT 0 --fix_extractor "" "" add
#
# Every sbatch goes through ./slurm_guard.py, so the command can simply be re-run: a task whose job
# (rf_<Modality>_<task>[_lp]) is queued/running, whose wandb run (project RETFound_MAE, run name = the --task string
# above, matched exactly) is running, or which finished on wandb with test_roc_auc is skipped; failed runs are
# resubmitted. A task over a GUARD_MAX_* cap you set (none by default) is held and reported. Environment:
#   DRY_RUN=1 (print only; all checks are still made)
#   GUARD=0 (plain sbatch)  GUARD_FORCE=1 (resubmit anyway)  GUARD_WANDB=0  GUARD_LIMIT=0  GUARD_ON_LIMIT=hold|wait
#   GUARD_MAX_GPUS/CPUS/MEM/JOBS/SUBMIT (caps you set; none = no limit)  GUARD_PYTHON (default python3)  GUARD_WANDB_PYTHON (python with wandb)

SCRIPT=${1:?"usage: bash $0 <per-task script> [MODEL] [FINETUNED_MODEL] [LR] [Num_CLASS(ignored)] [weight_decay] [Eval_score] [Modality] [SUBSETNUM] [ADDCMD] [ADDCMD2] [ADDCMD3] [group: all|main|add|sys]"}
MODEL=${2:-"RETFound_mae"}
FINETUNED_MODEL=${3:-"RETFound_mae_natureOCT"}
LR=${4:-"5e-4"}
Num_CLASS=${5:-"2"}   # ignored, kept for interface compatibility
weight_decay=${6:-"0.05"}
Eval_score=${7:-"default"}
Modality=${8:-"OCT"} # CFP, OCT, OCT_CFP
SUBSETNUM=${9:-0} # 0, 500, 1000
ADDCMD=${10:-""}
ADDCMD2=${11:-""}
ADDCMD3=${12:-""}
GROUP=${13:-"all"}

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

TAG=""
case "$ADDCMD$ADDCMD2$ADDCMD3" in *fix_extractor*) TAG="_lp" ;; esac
export DRY_RUN=${DRY_RUN:-0}

# ---- submission guard (./slurm_guard.py) -----------------------------------------------------------------------------
GUARD_PY=${GUARD_PY:-"$(dirname "$0")/slurm_guard.py"}
guard() { "${GUARD_PYTHON:-python3}" "$GUARD_PY" "$@"; }
export GUARD_RUN_ID="run$$-$(date +%s)"   # one id per launcher run: GUARD_MAX_SUBMIT and DRY_RUN totals count this run only
rx_escape() { printf '%s' "$1" | sed 's/[][\.*^$+?(){}|]/\\&/g'; }
G_SUB=0; G_FIN=0; G_RUN=0; G_HELD=0; G_FAIL=0; G_STOP=""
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
    local verb=submitted; [ "$DRY_RUN" = "1" ] && verb="would submit"
    local msg="SUMMARY: $verb $G_SUB | skipped finished $G_FIN | skipped running/queued $G_RUN | held by cap $G_HELD"
    [ "$G_FAIL" -gt 0 ] && msg="$msg | failed $G_FAIL"
    [ "$G_HELD" -gt 0 ] && msg="$msg | held tasks: re-run this command later (or raise the cap)"
    [ -n "$G_STOP" ] && msg="$msg | stopped early ($G_STOP): re-run this command later; finished and running tasks are skipped"
    echo "$msg"
}
script_var() {  # <script> <var>: value of the first `var=value` line (quotes stripped)
    sed -n "s/^$2=[\"']\{0,1\}\([^\"' ]*\).*/\1/p" "$1" 2>/dev/null | tr -d '\r' | head -1
}
# wandb run name = --task of the per-task script (main_finetune.py: name = args.task); constants read from the script
TASK_TEMPLATE='--task $STUDY-${data_type}-all-$FINETUNED_MODEL-${Modality}-bs${BATCH_SIZE}ep${Epochs}lr${LR}opt${OPTIMIZER}-${Eval_score}eval-trsub${SUBSETNUM}-$ADDCMD-$ADDCMD2/ '
S_DT=$(script_var "$SCRIPT" data_type); S_BS=$(script_var "$SCRIPT" BATCH_SIZE)
S_EP=$(script_var "$SCRIPT" Epochs); S_OPT=$(script_var "$SCRIPT" OPTIMIZER)
WANDB_OK=1
if ! grep -qF -- "$TASK_TEMPLATE" "$SCRIPT" 2>/dev/null || [ -z "$S_DT" ] || [ -z "$S_BS" ] || [ -z "$S_EP" ] || [ -z "$S_OPT" ]; then
    echo "WARNING: $SCRIPT does not have the expected --task template: wandb check disabled (SLURM job-name check only)" >&2
    WANDB_OK=0
fi

for i in "${!DATASETS[@]}"
do
    DATASET="${DATASETS[$i]}"
    NUM_CLASS="${CLASSES[$i]}"
    echo "Running dataset: $DATASET with num_class=$NUM_CLASS"
    FILTER=()
    if [ "$WANDB_OK" = "1" ]; then
        RUN_NAME="${DATASET}-${S_DT}-all-${FINETUNED_MODEL}-${Modality}-bs${S_BS}ep${S_EP}lr${LR}opt${S_OPT}-${Eval_score}eval-trsub${SUBSETNUM}-${ADDCMD}-${ADDCMD2}/"
        FILTER=(--wandb-project RETFound_MAE --wandb-metric test_roc_auc --wandb-regex "^$(rx_escape "$RUN_NAME")\$")
    fi
    # Submit the job to Slurm (empty ADDCMD* are intentionally unquoted so they vanish)
    guard submit "${FILTER[@]}" -- sbatch --job-name=rf_${Modality}_${DATASET%_all_split}${TAG} $SCRIPT $DATASET $MODEL $FINETUNED_MODEL $LR $NUM_CLASS $weight_decay $Eval_score $Modality $SUBSETNUM $ADDCMD $ADDCMD2 $ADDCMD3
    rc=$?
    guard_count $rc || break
done
guard_summary
