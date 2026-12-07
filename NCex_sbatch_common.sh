# NCex_sbatch_common.sh: shared paths, model flags, reference checkpoints and the submit helper of the NCex revision
# scripts (E4 sanity, E5 planted cheat, E6 anatomy retention). Sourced, never run: source ./NCex_sbatch_common.sh
# Environment knobs: RESULTS_ROOT_OVERRIDE, SAIL_EPOCHS, BASE_EPOCHS. sbatch passes the caller's environment to the job
# (--export=ALL is its default), so a value exported in the submitting shell also reaches E4/E5 jobs submitted from it.
RESULTS_ROOT=${RESULTS_ROOT_OVERRIDE:-/orange/ruogu.fang/tienyuchang/RETfound_XAI_results}
CKPT_DIR=/orange/ruogu.fang/tienyuchang/RETfound_results
SEG_CKPT=/blue/ruogu.fang/tienyuchang/RETFound_MAE/Seg_checkpoints/best_model_multiclass_resnet50_new.pth
THICKNESS_DIR=/orange/ruogu.fang/tienyuchang/IRB2024_OCT_thickness/Data/
THICKNESS_CSV=/orange/ruogu.fang/tienyuchang/IRB2024_OCT_thickness/thickness_map.csv
UF_IMG_DIR=/orange/ruogu.fang/tienyuchang/IRB2024_imgs_paired/
UF_TYPE=IRB2024_v5_all
# uf_csv <dataset>: the UF split CSV. SPLIT_DIR comes from multiseed_env.sh in the scripts that source it (E6);
# E4/E5 call it as `SPLIT_DIR= uf_csv ...` (the original tune8-eval2 split)
uf_csv() { echo "/orange/ruogu.fang/tienyuchang/OCTRFF_Data/data/UF-cohort/${UF_TYPE}/split/${SPLIT_DIR:-tune8-eval2}/$1.csv"; }
NCEX_MODELS=(SAIL ResNet-50 RETFound EffNet-B4 ViT-B16)
NCEX_BASELINES=(ResNet-50 RETFound EffNet-B4 ViT-B16)

# SAIL = SMP fuse (finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh paper configuration)
SAIL_ARCH_FLAGS="--model SMP --finetune ${SEG_CKPT} --input_size 512 --SMPMode fuse --smp_fuse_mode weighted_sum --smp_alpha 0.5 --smp_size_match decoder_to_encoder --fusion_dim 9 --align pre --enc_idx -2 --dec_idx -1 --smp_classifier conv --seg_mask --smp_learnable_alpha"
SAIL_EVAL_FLAGS="${SAIL_ARCH_FLAGS} --target_module head --select_index -1"
SAIL_EPOCHS=${SAIL_EPOCHS:-100}
SAIL_TRAIN_FLAGS="--savemodel --global_pool --batch_size 16 --world_size 1 --epochs ${SAIL_EPOCHS} --lr 5e-4 --optimizer adamw --layer_decay 0.65 --weight_decay 1e-4 --drop_path 0.0 --num_workers 8 --smp_alpha_type scalar ${SAIL_ARCH_FLAGS}"
# baselines (finetune_retfound_UFbenchmark_irb2024v5_full.sh paper hyperparameters): add --model/--finetune/--input_size
BASE_EPOCHS=${BASE_EPOCHS:-50}
BASE_TRAIN_FLAGS="--savemodel --global_pool --batch_size 16 --world_size 1 --epochs ${BASE_EPOCHS} --lr 5e-4 --optimizer adamw --layer_decay 0.65 --weight_decay 0.05 --drop_path 0.2 --num_workers 16"

baseline_spec() { # <tag> -> "<MODEL> <FINETUNED_MODEL> <INPUT_SIZE>" (native input size: EffNet-B4 at 380)
    case "$1" in
        ResNet-50) echo "resnet-50 microsoft/resnet-50 224" ;;
        RETFound)  echo "RETFound_mae RETFound_mae_natureOCT 224" ;;
        EffNet-B4) echo "timm_efficientnet-b4 timm_efficientnet-b4 380" ;;
        ViT-B16)   echo "vit-base-patch16-224 google/vit-base-patch16-224-in21k 224" ;;
        *) echo "Unknown baseline $1" >&2; return 1 ;;
    esac
}

# e6_train_size <tag> <native size>: E6 trains and scores baselines at the size of their reference (`full`)
# checkpoints, so full vs frozen differ only in what is trained. The paper / multiseed base runs
# (finetune_retfound_UFbenchmark_irb2024v5_full*.sh) hardcode --input_size 224, EffNet-B4 included; XAI keeps the
# native size, as the paper XAI evals do.
e6_train_size() { if [ "$1" = "EffNet-B4" ]; then echo 224; else echo "$2"; fi; }

# --- E6 (anatomy retention after Stage II): argument checks and checkpoint layout, shared by NCex_E6_train.sh, the
# E6 eval and NC_submit_all.sh (which can run the checks on the login node, before anything is submitted)
# nc_name_ok <what> <value>: a run id / dataset name usable in a path and a job name (not . / .., no leading - or .)
nc_name_ok() {
    [[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || {
        echo "Bad $1 '$2' (allowed: letters, digits, . _ -; starting with a letter or digit)" >&2; return 1; }
}
# nc_in_list <value> <items...>: <value> equals one of the items (exact element match)
nc_in_list() {
    local x=$1 v
    shift
    for v in "$@"; do [ "$v" = "$x" ] && return 0; done
    return 1
}
# lambda_ok <lambda>: a positive decimal written canonically (0.1 0.3 1 2.5 10; not .3 0.30 1.0 01 1e-1 0 -1), so a
# seg-loss weight has exactly one spelling and one run / checkpoint name
lambda_ok() { [[ "$1" =~ ^(0|[1-9][0-9]*)(\.[0-9]*[1-9])?$ ]] && [ "$1" != "0" ]; }
# e6_variant_ok <MODEL> <VARIANT>: MODEL in NCEX_MODELS; VARIANT full | frozen | segloss<lambda> (SAIL only, lambda_ok)
e6_variant_ok() {
    nc_in_list "$1" "${NCEX_MODELS[@]}" || { echo "Unknown model '$1' (${NCEX_MODELS[*]})" >&2; return 1; }
    case "$2" in
        full|frozen) ;;
        segloss*)
            [ "$1" = "SAIL" ] || { echo "segloss<lambda> is SAIL only (got $1)" >&2; return 1; }
            lambda_ok "${2#segloss}" || {
                echo "Bad seg-loss weight in $2 (segloss<lambda>, lambda > 0 written canonically: 0.3 1 2.5, not .3 0.30 1.0)" >&2
                return 1; } ;;
        *) echo "Unknown variant '$2' (full|frozen|segloss<lambda>)" >&2; return 1 ;;
    esac
}
# Checkpoint of one E6 training run: $(e6_ckpt_dir ...)/checkpoint-best.pth. The train script passes
# --task "$(e6_task ...)/" --output_dir "$(e6_ckpt_root ...)"; the main appends RUN_SUFFIX (util/multiseed.py
# apply_seed_suffix, before the trailing /) and writes to output_dir/task/
e6_ckpt_root() { echo "${RESULTS_ROOT}/NCex/E6/$1/checkpoints"; }                       # <RUN_ID>
e6_task()      { echo "NCex_E6-$1-$2-$3"; }                                             # <MODEL> <VARIANT> <DATASET>
e6_ckpt_dir()  { echo "$(e6_ckpt_root "$1")/$(e6_task "$2" "$3" "$4")${RUN_SUFFIX}"; }  # <RUN_ID> <MODEL> <VARIANT> <DATASET>; RUN_SUFFIX: multiseed_env.sh
e6_epochs()    { if [ "$1" = "SAIL" ]; then echo "${SAIL_EPOCHS}"; else echo "${BASE_EPOCHS}"; fi; }   # <MODEL>
# the outputs the done-tests look for: the metrics part CSV and the xai marker NCex_E6_eval.sh touches (RUN_SUFFIX too)
e6_part_csv()   { echo "${RESULTS_ROOT}/NCex/E6/$1/parts/$(e6_task "$2" "$3" "$4")${RUN_SUFFIX}-$5.csv"; }  # <RUN_ID> <MODEL> <VARIANT> <DATASET> <SPLIT>
e6_xai_marker() { echo "${RESULTS_ROOT}/NCex/E6/$1/xai/done/$2_$3_$4${RUN_SUFFIX}_$5"; }                    # <RUN_ID> <MODEL> <VARIANT> <DATASET> <XAI>
# e6_xai_task <RUN_ID> <MODEL> <VARIANT> <DATASET> <XAI>: the --task override of the E6 XAI eval. main_XAI_evaluation.py
# keeps only the first two '-' fields of --task (study, data type) and rebuilds the rest from the model flags, then
# appends the seed: so field 1 = the E6 run (model, variant, dataset) and field 2 = RUN_ID, each with '-' -> '_'.
# So a RUN_ID / DATASET spelled a-b and one spelled a_b share the wandb run name (their output dirs stay separate)
e6_xai_task() { local t; t=$(e6_task "$2" "$3" "$4"); echo "${t//-/_}-${1//-/_}-XAI$5-EVAL/"; }
# --xai values main_XAI_evaluation.py implements (its if/elif chain; tests pin the two lists together)
# e6_wandb_flags <RUN_ID>: E6 training and XAI runs log to the project / group of the E6 eval runs (NCex_common.py
# init_wandb: project NCex_SAIL_revision, group E6-<RUN_ID>), so every E6 result sits in one wandb group
e6_wandb_flags() { echo "--wandb_project NCex_SAIL_revision --wandb_group E6-$1"; }
NCEX_XAI_METHODS=(rise attn gradcam gradcamv2 scorecam hirescam gradcam++ crp lxt tf_attr)

# Reference ("full", paper recipe) checkpoints. Two layouts (plan section 0, A10):
#   original run (RUN_SUFFIX empty): the paper runs read by NCex_E4_sanity.sh
#   multi-seed run: multiseed_run_all.sh smp_run / base_run + RUN_SUFFIX
SAIL_SUFFIX="fuse-smpweighted_sum-pre-9-fea-2-1-0.5-decoder_to_encoder-conv---seg_mask---smp_learnable_alpha-"
SAIL_MS_SUFFIX="fuse-smpweighted_sum-pre-9-fea-2-1-0.5-decoder_to_encoder-conv-alphascalar---seg_mask---smp_learnable_alpha-"
SAIL_PAPER_CKPT_UF_DME="${CKPT_DIR}/DME_binary_all_split-${UF_TYPE}-all-${SEG_CKPT}-OCT-bs16ep100lr5e-4optadamw-defaulteval-trsub0-${SAIL_SUFFIX}/checkpoint-best.pth"
ref_ckpt() { # <model tag> <UF dataset> [RUN_SUFFIX from the environment]
    local spec model ft size
    if [ "$1" = "SAIL" ]; then
        if [ -z "${RUN_SUFFIX}" ]; then
            echo "${CKPT_DIR}/$2-${UF_TYPE}-all-${SEG_CKPT}-OCT-bs16ep100lr5e-4optadamw-defaulteval-trsub0-${SAIL_SUFFIX}/checkpoint-best.pth"
        else
            echo "${CKPT_DIR}/$2-${UF_TYPE}-all-${SEG_CKPT}-OCT-bs16ep100lr5e-4optadamw-defaulteval-trsub0-${SAIL_MS_SUFFIX}${RUN_SUFFIX}/checkpoint-best.pth"
        fi
        return
    fi
    spec=$(baseline_spec "$1") || return 1
    read -r model ft size <<< "${spec}"
    if [ -z "${RUN_SUFFIX}" ]; then
        echo "${CKPT_DIR}/$2-${UF_TYPE}-all-${ft}-OCT-bs16ep50lr5e-4optadamw-defaulteval-trsub0--/checkpoint-best.pth"
    else
        echo "${CKPT_DIR}/$2-${UF_TYPE}-all-${ft}-OCT-bs32ep50lr5e-4optadamw-defaulteval-trsub0--${RUN_SUFFIX}/checkpoint-best.pth"
    fi
}

nc_setup_job() { # <conda env>
    date; hostname; pwd
    module load conda
    conda activate "$1"
    MASTER_PORT=$(expr 10000 + $(echo -n ${SLURM_JOBID:-0} | tail -c 4))
}
# train_done <task output dir> <epochs>: checkpoint-best.pth exists and log.txt reached the last epoch
train_done() { [ -f "$1/checkpoint-best.pth" ] && grep -q "\"epoch\": $(($2 - 1))[,}]" "$1/log.txt" 2>/dev/null; }
# nc_submit <job-name> <done-test> <sbatch args...>: prints the job id; prints nothing (status 0) if skipped.
#   <done-test> is eval'ed (empty = never done); quote the values in it, e.g.
#     nc_submit "$N" "train_done $(printf %q "$D") 50" ...
#   A job already queued/running under <job-name> is skipped: the match is on the job name only, so job names must be
#   unique per run, seed and variant.
#   Fails (message on stderr, status 1) when sbatch fails or prints no job id; callers must check it, e.g.
#     JID=$(nc_submit ...) || exit 1
#   DRY_RUN=1: no sbatch, prints dry_<job-name>. RERUN_DONE=1: ignore the done-test.
nc_submit() {
    local name=$1 done_test=$2 jid
    shift 2
    if [ "${RERUN_DONE:-0}" != "1" ] && [ -n "$done_test" ] && eval "$done_test"; then
        echo "[skip] done: $name" >&2; return 0
    fi
    if command -v squeue >/dev/null 2>&1 && squeue -u "${USER:-$(whoami)}" -h -o %j | grep -Fxq -- "$name"; then
        echo "[skip] queued: $name" >&2; return 0
    fi
    # NC_LIMIT (NC_submit_all.sh's MAX_SLURM; a shell variable, so the job scripts never see it): no new job once this
    # user's queue (pending + running; in a dry run plus the NC_DRY_SUBMITTED jobs it would have added) holds that many
    if [ "${NC_LIMIT:-0}" -gt 0 ]; then
        local count
        count=$(nc_queue_count)
        [ "${DRY_RUN:-0}" = "1" ] && count=$((count + ${NC_DRY_SUBMITTED:-0}))
        if [ "$count" -ge "${NC_LIMIT}" ]; then
            echo "[limit] $name: $count jobs in the queue >= MAX_SLURM=${NC_LIMIT}" >&2; return 3
        fi
    fi
    if [ "${DRY_RUN:-0}" = "1" ]; then echo "[dry] sbatch --job-name=$name $*" >&2; echo "dry_${name}"; return 0; fi
    if ! jid=$(sbatch --parsable --job-name="$name" "$@"); then
        echo "[error] sbatch failed: $name" >&2; return 1
    fi
    jid=${jid%%;*}   # --parsable prints <id> or <id>;<cluster>
    if [ -z "$jid" ]; then echo "[error] sbatch printed no job id: $name" >&2; return 1; fi
    echo "$jid"
}
# nc_queue_count: number of this user's jobs in the queue (pending + running); 0 without squeue
nc_queue_count() {
    command -v squeue >/dev/null 2>&1 || { echo 0; return 0; }
    squeue -u "${USER:-$(whoami)}" -h -o %i 2>/dev/null | grep -c .
}
# dep_flag <job ids...>: --dependency=afterok:<id>:<id> over the non-empty ids, nothing if there are none
dep_flag() {
    local ids
    ids=$(printf ':%s' "$@" | sed 's/::*/:/g; s/:$//')
    if [ -n "$ids" ]; then echo "--dependency=afterok${ids}"; fi
}
