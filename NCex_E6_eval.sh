#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang

# ─────────────────────────────────────────────────────────────────────────────
# NCex E6 evaluation: is the representation still anatomy-aware after Stage II? One job per call; the chaining (train
# -> metrics / xai -> merge -> select | aggregate) lives in NC_submit_all.sh.
#   sbatch NCex_E6_eval.sh <RUN_ID> metrics <MODEL> <VARIANT> <SPLIT> [DATASET=DME_binary_all_split]
#   sbatch NCex_E6_eval.sh <RUN_ID> xai     <MODEL> <VARIANT> <XAI>   [DATASET=DME_binary_all_split]
#   sbatch NCex_E6_eval.sh <RUN_ID> merge | aggregate
#   sbatch NCex_E6_eval.sh <RUN_ID> select [DATASET=DME_binary_all_split]
# xai: submit with --time=72:00:00 (NC_submit_all.sh does)
#   MODEL    SAIL | ResNet-50 | RETFound | EffNet-B4 | ViT-B16
#   VARIANT  full        the reference Stage-II checkpoint, NOT an E6 retrain: ref_ckpt (NCex_sbatch_common.sh) = the
#                        paper run at the original seed, the multiseed_run_all.sh run (+ RUN_SUFFIX) with SEED
#            frozen      NCex_E6_train.sh --fix_extractor --frozen_eval   } $(e6_ckpt_dir <RUN_ID> <MODEL> <VARIANT>
#            segloss<λ>  NCex_E6_train.sh --seg_distill_weight λ (SAIL)   }   <DATASET>)/checkpoint-best.pth
#            stage1      metrics only, MODEL=SAIL: the Stage-I seg network itself (--seg_ckpt_path), no --resume
#   SPLIT    val | test (select reads val, aggregate reads test)
#   XAI      one of NCEX_XAI_METHODS (main_XAI_evaluation.py --xai), e.g. hirescam. xai runs frozen | segloss<λ> only:
#            full is the reference checkpoint, already XAI-evaluated by the paper / multiseed_run_all.sh evals (read those);
#            an E6 xai run on it would match their wandb done-key (util/multiseed.py: config resume|xai|data_path) and
#            make multiseed_run_all.sh skip its own eval, so it is rejected
#   RUN_ID, DATASET  letters, digits, . _ - (nc_name_ok); DATASET binary (--nb_classes 2 is hardcoded)
#   Every check runs before nc_setup_job / conda / python, so a bad call fails at once; NC_submit_all.sh can run the
#   same NCex_sbatch_common.sh checks (nc_name_ok, e6_variant_ok, nc_in_list) on the login node before submitting.
# metrics -> python NCex_E6_eval.py --mode run (AUROC, Dice vs GT / Stage I, CKA to Stage I)
# xai     -> the existing XAI eval scripts, unchanged: finetune_retfound_UFbenchmark_v5_eval_smp_full.sh (SAIL, paper
#            flags, STEP_PIXELS 1024 as multiseed_run_all.sh) / finetune_retfound_UFbenchmark_v5_eval_full2.sh
#            (baselines, STEP_PIXELS = input size as baseline_multirun_XAI_eval_full.sh). Appended last, so it wins:
#            --task $(e6_xai_task ...) --output_dir/--log_dir <E6 dir>/xai/... --no_save_heatmaps (no heatmap /
#            metric cache: the cache is keyed on the task name). main_XAI_evaluation.py rebuilds the task from its first
#            two '-' fields, hence e6_xai_task's form; wandb project NCex_SAIL_revision, group E6-<RUN_ID> (e6_wandb_flags), run name e.g.
#            NCex_E6_SAIL_frozen_DME_binary_all_split-<RUN_ID>-best_model_multiclass_resnet50_new-hirescam-fuse-...-s1952
#            e6_xai_task turns '-' into '_': a RUN_ID / DATASET spelled a-b and one spelled a_b share a wandb run name
#            (their output dirs, <E6 dir>/xai/, stay separate)
# multi-seed: SEED=<k> [SEED_MODE=split|train] sbatch ... for metrics / xai (multiseed_env.sh: split CSV, seed flags
#             and RUN_SUFFIX of the checkpoint). merge / select / aggregate take no seed flags: merge reads every
#             seed's part, select uses the original seed's val rows, aggregate groups the test rows over seeds.
# Results: ${RESULTS_ROOT}/NCex/E6/<RUN_ID>/
#   parts/NCex_E6-<MODEL>-<VARIANT>-<DATASET><RUN_SUFFIX>-<SPLIT>.csv, configs/, examples/   (metrics)
#   anatomy.csv, config.yaml (merge); lambda_grid.csv, selected_lambda.txt (select: the canonical λ*, e.g. "1")
#   anatomy_multiseed.csv (aggregate); xai/output_dir, xai/output_logs (xai)
#   xai/done/<MODEL>_<VARIANT>_<DATASET><RUN_SUFFIX>_<XAI>   (empty marker, touched when the xai child exits 0;
#   NC_submit_all.sh uses it as the xai done-test)
# ─────────────────────────────────────────────────────────────────────────────
source ./NCex_sbatch_common.sh || exit 1
source ./multiseed_env.sh || exit 1   # SPLIT_DIR (read by uf_csv and the XAI scripts) SEED_ARGS RUN_SUFFIX
RUN_ID=$1; STAGE=$2
usage() {
    echo "usage: sbatch $0 <RUN_ID> metrics <MODEL> <VARIANT> <val|test> [DATASET]" >&2
    echo "       sbatch $0 <RUN_ID> xai <MODEL> <VARIANT> <XAI> [DATASET]" >&2
    echo "       sbatch $0 <RUN_ID> merge|aggregate    |    sbatch $0 <RUN_ID> select [DATASET]" >&2
    exit 1
}
dataset_ok() {
    nc_name_ok DATASET "$1" || return 1
    [[ "$1" == *binary* ]] || { echo "DATASET $1 is not binary (--nb_classes 2 is hardcoded)" >&2; return 1; }
}
[ -n "${RUN_ID}" ] && [ -n "${STAGE}" ] || usage
nc_name_ok RUN_ID "${RUN_ID}" || exit 1

case "${STAGE}" in
    metrics|xai)
        MODEL_TAG=$3; VARIANT=$4; ARG=$5; DATASET=${6:-DME_binary_all_split}
        [ -n "${MODEL_TAG}" ] && [ -n "${VARIANT}" ] && [ -n "${ARG}" ] && [ $# -le 6 ] || usage
        dataset_ok "${DATASET}" || exit 1
        if [ "${VARIANT}" = "stage1" ]; then
            [ "${STAGE}" = "metrics" ] || { echo "stage1 has no classifier: metrics only, no xai" >&2; exit 1; }
            [ "${MODEL_TAG}" = "SAIL" ] || {
                echo "stage1 is SAIL's Stage-I network: MODEL must be SAIL (got ${MODEL_TAG})" >&2; exit 1; }
        else
            e6_variant_ok "${MODEL_TAG}" "${VARIANT}" || exit 1
        fi
        if [ "${STAGE}" = "xai" ] && [ "${VARIANT}" = "full" ]; then
            echo "xai on full is not run by E6: full is the reference checkpoint (ref_ckpt), already XAI-evaluated by the" \
                "paper / multiseed_run_all.sh evals; use those results. (An E6 run on the same checkpoint, CSV and method" \
                "would make multiseed_run_all.sh treat its own eval as done: util/multiseed.py matches wandb runs on" \
                "config resume|xai|data_path.)" >&2
            exit 1
        fi
        if [ "${STAGE}" = "metrics" ]; then
            SPLIT=${ARG}
            case "${SPLIT}" in val|test) ;; *) echo "Bad split '${SPLIT}' (val|test)" >&2; exit 1 ;; esac
        else
            XAI=${ARG}
            nc_in_list "${XAI}" "${NCEX_XAI_METHODS[@]}" || {
                echo "Unknown XAI method '${XAI}' (${NCEX_XAI_METHODS[*]})" >&2; exit 1; }
        fi ;;
    merge|aggregate) [ $# -eq 2 ] || usage ;;
    select)
        [ $# -le 3 ] || usage
        DATASET=${3:-DME_binary_all_split}
        dataset_ok "${DATASET}" || exit 1 ;;
    *) echo "Unknown stage '${STAGE}' (metrics|xai|merge|select|aggregate)" >&2; usage ;;
esac

E6_DIR=${RESULTS_ROOT}/NCex/E6/${RUN_ID}
if [ "${STAGE}" = "metrics" ] || [ "${STAGE}" = "xai" ]; then
    if [ "${MODEL_TAG}" = "SAIL" ]; then
        MODEL_FLAGS="${SAIL_EVAL_FLAGS}"
    else
        SPEC=$(baseline_spec "${MODEL_TAG}") || exit 1
        read -r MODEL FINETUNED_MODEL INPUT_SIZE <<< "${SPEC}"
        # metrics at the training size (224 for EffNet-B4, like its reference checkpoints); xai keeps INPUT_SIZE
        MODEL_FLAGS="--model ${MODEL} --finetune ${FINETUNED_MODEL} --input_size $(e6_train_size "${MODEL_TAG}" "${INPUT_SIZE}")"
    fi
    case "${VARIANT}" in
        stage1) CKPT="" ;;
        full)   CKPT=$(ref_ckpt "${MODEL_TAG}" "${DATASET}") || exit 1 ;;
        *)      CKPT=$(e6_ckpt_dir "${RUN_ID}" "${MODEL_TAG}" "${VARIANT}" "${DATASET}") || exit 1
                CKPT="${CKPT}/checkpoint-best.pth" ;;
    esac
fi

# flag strings are expanded unquoted on purpose; every value in them is validated above or fixed (no spaces)
case "${STAGE}" in
    metrics)
        RESUME=""; [ -n "${CKPT}" ] && RESUME="--resume ${CKPT}"
        nc_setup_job octxai
        TIMM_FUSED_ATTN=0 python NCex_E6_eval.py --mode run --model_tag ${MODEL_TAG} --variant_tag ${VARIANT} \
            --dataset_tag ${DATASET} --split ${SPLIT} --data_path $(uf_csv "${DATASET}") ${MODEL_FLAGS} ${RESUME} \
            --run_id ${RUN_ID} --results_root ${RESULTS_ROOT} --modality OCT --nb_classes 2 --disease_class 1 \
            --batch_size 8 --num_workers 8 --img_dir ${UF_IMG_DIR} --thickness_dir ${THICKNESS_DIR} \
            --thickness_csv ${THICKNESS_CSV} --seg_ckpt_path ${SEG_CKPT} ${SEED_ARGS} ;;
    xai)
        # the eval scripts do their own module load / conda activate octxai / source multiseed_env.sh (SEED is in the
        # environment, so they read the same split and pass the same SEED_ARGS) and append this override last
        OVERRIDE="--task $(e6_xai_task "${RUN_ID}" "${MODEL_TAG}" "${VARIANT}" "${DATASET}" "${XAI}") --output_dir ${E6_DIR}/xai/output_dir --log_dir ${E6_DIR}/xai/output_logs --no_save_heatmaps $(e6_wandb_flags "${RUN_ID}")"
        if [ "${MODEL_TAG}" = "SAIL" ]; then
            # $1-$20 = the paper SAIL eval (SAIL_EVAL_FLAGS), $21 $22 = ADDCMD/ADDCMD2, $23 = ADDCMD3 (the override)
            bash finetune_retfound_UFbenchmark_v5_eval_smp_full.sh "${DATASET}" SMP "${SEG_CKPT}" "${CKPT}" 2 512 \
                "${XAI}" 1024 "${THICKNESS_DIR}" fuse weighted_sum 0.5 decoder_to_encoder 9 pre -2 -1 head -1 conv \
                --seg_mask --smp_learnable_alpha "${OVERRIDE}"
        else
            # $8 STEP_PIXELS = the input size (baseline_multirun_XAI_eval_full.sh); $9 ADD_WORDS must stay empty (it
            # also goes into the script's --task string), $10 ADD_WORDS2 = the override (CLI only, last)
            bash finetune_retfound_UFbenchmark_v5_eval_full2.sh "${DATASET}" "${MODEL}" "${FINETUNED_MODEL}" "${CKPT}" 2 \
                "${INPUT_SIZE}" "${XAI}" "${INPUT_SIZE}" "" "${OVERRIDE}"
        fi
        RC=$?
        # done marker for NC_submit_all.sh (the XAI results themselves go to wandb); the child's exit code is kept
        if [ ${RC} -eq 0 ]; then
            mkdir -p "${E6_DIR}/xai/done" && touch "${E6_DIR}/xai/done/${MODEL_TAG}_${VARIANT}_${DATASET}${RUN_SUFFIX}_${XAI}"
        fi
        exit ${RC} ;;
    merge|aggregate)
        nc_setup_job octxai
        python NCex_E6_eval.py --mode ${STAGE} --run_id ${RUN_ID} --results_root ${RESULTS_ROOT} ;;
    select)
        nc_setup_job octxai
        python NCex_E6_eval.py --mode select --run_id ${RUN_ID} --results_root ${RESULTS_ROOT} --dataset_tag ${DATASET} ;;
esac
