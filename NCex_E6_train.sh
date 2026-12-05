#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=%x.%j.out
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang

# ─────────────────────────────────────────────────────────────────────────────
# NCex E6 training: is the representation still anatomy-aware after Stage II? One Stage-II variant per job.
# Paper hyperparameters (SAIL_TRAIN_FLAGS / BASE_TRAIN_FLAGS of NCex_sbatch_common.sh, the same model flags as
# NCex_E5_train.sh) on the real UF split; only the variant flags below are added.
#   sbatch NCex_E6_train.sh <RUN_ID> <MODEL> <VARIANT> [DATASET=DME_binary_all_split]
#   RUN_ID, DATASET  letters, digits, . _ -; DATASET must be a binary UF dataset (name contains "binary"):
#                    --nb_classes 2 is hardcoded
#   MODEL   SAIL | ResNet-50 | RETFound | EffNet-B4 | ViT-B16   (EffNet-B4 at 224, like its reference checkpoints)
#   VARIANT frozen      --fix_extractor --frozen_eval (backbone weights, BN stats and dropout fixed; only the head trains)
#           segloss<λ>  SAIL only: CE + λ * Stage-I seg loss (--seg_distill_weight λ, SMP/seg_distill.py; teacher =
#                       --finetune = the Stage-I seg checkpoint). λ > 0 written canonically (lambda_ok): segloss0.3,
#                       segloss1, segloss2.5; not segloss.3 / segloss0.30 / segloss1.0
#           full        paper recipe retrained. Optional and NOT read by the default pipeline: the E6 eval reads the
#                       existing reference checkpoints (ref_ckpt in NCex_sbatch_common.sh) for "full"; a retrain lands
#                       in e6_ckpt_dir like the other variants
#   Checks (e6_variant_ok, nc_name_ok) run before anything is loaded; NC_submit_all.sh can run them before submitting.
#   multi-seed: SEED=<k> [SEED_MODE=split|train] sbatch ...   (multiseed_env.sh: split -> split/tune8-eval2-s<k> +
#               --split_seed k; train -> split/tune8-eval2 + --seed k; SEED unset or SEED=42 (split) = the original run)
#   smoke: SAIL_EPOCHS=1 BASE_EPOCHS=1
# Checkpoints: $(e6_ckpt_dir <RUN_ID> <MODEL> <VARIANT> <DATASET>)/checkpoint-best.pth (NCex_sbatch_common.sh) =
#   ${RESULTS_ROOT}/NCex/E6/<RUN_ID>/checkpoints/NCex_E6-<MODEL>-<VARIANT>-<DATASET><RUN_SUFFIX>/checkpoint-best.pth
#   (the main appends RUN_SUFFIX = -s<k> | -seed<k> | '' to --task: util/multiseed.py apply_seed_suffix)
#   e.g. .../NCex/E6/R/checkpoints/NCex_E6-SAIL-segloss0.3-DME_binary_all_split-s1952/checkpoint-best.pth
# wandb: project NCex_SAIL_revision, group E6-<RUN_ID> (e6_wandb_flags), run name = that directory name. Submit everything: NC_submit_all.sh
# ─────────────────────────────────────────────────────────────────────────────
source ./NCex_sbatch_common.sh || exit 1
source ./multiseed_env.sh || exit 1   # SPLIT_DIR (read by uf_csv) SEED_ARGS RUN_SUFFIX
RUN_ID=$1; MODEL_TAG=$2; VARIANT=$3; DATASET=${4:-DME_binary_all_split}
if [ -z "${RUN_ID}" ] || [ -z "${MODEL_TAG}" ] || [ -z "${VARIANT}" ]; then
    echo "usage: sbatch $0 <RUN_ID> <MODEL> <VARIANT> [DATASET]" >&2; exit 1
fi
nc_name_ok RUN_ID "${RUN_ID}" && nc_name_ok DATASET "${DATASET}" && e6_variant_ok "${MODEL_TAG}" "${VARIANT}" || exit 1
[[ "${DATASET}" == *binary* ]] || { echo "DATASET ${DATASET} is not binary (--nb_classes 2 is hardcoded)" >&2; exit 1; }

case "${VARIANT}" in   # validated above
    full)     VARIANT_FLAGS="" ;;
    frozen)   VARIANT_FLAGS="--fix_extractor --frozen_eval" ;;
    segloss*) VARIANT_FLAGS="--seg_distill_weight ${VARIANT#segloss}" ;;
esac
if [ "${MODEL_TAG}" != "SAIL" ]; then
    SPEC=$(baseline_spec "${MODEL_TAG}") || exit 1
    read -r MODEL FINETUNED_MODEL INPUT_SIZE <<< "${SPEC}"
    INPUT_SIZE=$(e6_train_size "${MODEL_TAG}" "${INPUT_SIZE}")   # match the 224 reference checkpoints
fi

# flag strings are expanded unquoted on purpose; every value in them is validated above (no spaces)
CKPT_OUT=$(e6_ckpt_root "${RUN_ID}")
# NCex_E5_train.sh's data flags, on the UF split instead of the E5 data
DATA_FLAGS="--data_path $(uf_csv "${DATASET}") --img_dir ${UF_IMG_DIR} --modality OCT --nb_classes 2 --num_k 0 --eval_score default --visualize_samples --new_subset_num 0"
OUT_FLAGS="--task $(e6_task "${MODEL_TAG}" "${VARIANT}" "${DATASET}")/ --output_dir ${CKPT_OUT} --log_dir ${CKPT_OUT} $(e6_wandb_flags "${RUN_ID}")"

nc_setup_job retfound_new   # also sets MASTER_PORT
if [ "${MODEL_TAG}" = "SAIL" ]; then
    torchrun --nproc_per_node=1 --master_port=$MASTER_PORT main_finetune_smp.py ${SAIL_TRAIN_FLAGS} ${VARIANT_FLAGS} \
        ${DATA_FLAGS} ${OUT_FLAGS} ${SEED_ARGS}
else
    torchrun --nproc_per_node=1 --master_port=$MASTER_PORT main_finetune.py ${BASE_TRAIN_FLAGS} \
        --model ${MODEL} --finetune ${FINETUNED_MODEL} --input_size ${INPUT_SIZE} ${VARIANT_FLAGS} \
        ${DATA_FLAGS} ${OUT_FLAGS} ${SEED_ARGS}
fi
