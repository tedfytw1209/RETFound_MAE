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
# NCex E5 step 2/3: train the five models on the marker-contaminated UF DME data.
# Uses the unchanged main_finetune.py / main_finetune_smp.py with the paper hyperparameters
# (finetune_retfound_UFbenchmark_irb2024v5_full.sh, finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh);
# only --data_path / --img_dir point at the E5 data. The models are not told about the marker.
# EfficientNet-B4 is trained at 224 like the paper run (evaluated at 380, as in the paper XAI eval).
#
#   bash NCex_E5_train.sh <RUN_ID>                   # submit all five models
#   sbatch NCex_E5_train.sh <RUN_ID> <MODEL_TAG>     # one model: SAIL|ResNet-50|RETFound|EffNet-B4|ViT-B16
# Checkpoints: ${RESULTS_ROOT}/NCex/E5/<RUN_ID>/checkpoints/NCex_E5-<MODEL_TAG>/checkpoint-best.pth
# wandb: project RETFound_MAE (hardcoded in the training mains), run name NCex_E5-<MODEL_TAG>
# ─────────────────────────────────────────────────────────────────────────────

RUN_ID=${1:-E5_v3}
MODEL_TAG=$2
source ./NCex_sbatch_common.sh || exit 1   # RESULTS_ROOT NCEX_MODELS SAIL_TRAIN_FLAGS BASE_TRAIN_FLAGS baseline_spec ...
E5_DIR=${RESULTS_ROOT}/NCex/E5/${RUN_ID}
CKPT_OUT=${E5_DIR}/checkpoints

if [ -z "${MODEL_TAG}" ]; then
    for MODEL in "${NCEX_MODELS[@]}"; do
        sbatch --job-name=NCex_E5_train_${MODEL} "$0" ${RUN_ID} ${MODEL}
    done
    exit 0
fi

nc_setup_job retfound_new   # also sets MASTER_PORT

DATA_FLAGS="--data_path ${E5_DIR}/e5_data.csv --img_dir ${E5_DIR}/data/trainval/ --modality OCT --nb_classes 2 --num_k 0 --eval_score default --visualize_samples --new_subset_num 0"
OUT_FLAGS="--task NCex_E5-${MODEL_TAG}/ --output_dir ${CKPT_OUT} --log_dir ${CKPT_OUT}"

case "${MODEL_TAG}" in
    SAIL)
        torchrun --nproc_per_node=1 --master_port=$MASTER_PORT main_finetune_smp.py ${SAIL_TRAIN_FLAGS} ${DATA_FLAGS} ${OUT_FLAGS}
        ;;
    ResNet-50|RETFound|EffNet-B4|ViT-B16)
        # EffNet-B4 trains at its native 380, the size NCex_E5_eval.sh evaluates it at (E5_v2 trained at 224)
        read -r MODEL FINETUNED_MODEL INPUT_SIZE <<< "$(baseline_spec ${MODEL_TAG})"
        torchrun --nproc_per_node=1 --master_port=$MASTER_PORT main_finetune.py ${BASE_TRAIN_FLAGS} \
            --model ${MODEL} --finetune ${FINETUNED_MODEL} --input_size ${INPUT_SIZE} ${DATA_FLAGS} ${OUT_FLAGS}
        ;;
    *) echo "Unknown model ${MODEL_TAG}"; exit 1 ;;
esac
