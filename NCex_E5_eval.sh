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
# NCex E5 step 3/3: evaluate the E5-trained models on T1 (clean), T2 (all marked), T3 (healthy marked).
# cheat_reliance = AUROC(T1) - AUROC(T3); on T2 (and on T1 as the clean control at the same box):
# marker_mass, pointing_hit, marker_pct (vs other retina locations) for Grad-CAM, Grad-CAM++, HiResCAM.
#
#   bash NCex_E5_eval.sh <RUN_ID>                 # five model jobs -> merge (afterok)
#   sbatch NCex_E5_eval.sh <RUN_ID> <MODEL_TAG>   # one model: SAIL|ResNet-50|RETFound|EffNet-B4|ViT-B16
#   sbatch NCex_E5_eval.sh <RUN_ID> merge
# Results: ${RESULTS_ROOT}/NCex/E5/<RUN_ID>/{shortcut.csv,shortcut_summary.csv,SAIL_vs_baselines.csv,config.yaml,examples/,parts/,configs/}
# ─────────────────────────────────────────────────────────────────────────────

RUN_ID=${1:-E5_v3}
MODEL_TAG=$2
source ./NCex_sbatch_common.sh || exit 1   # RESULTS_ROOT NCEX_MODELS SAIL_EVAL_FLAGS baseline_spec ...
CKPT_OUT=${RESULTS_ROOT}/NCex/E5/${RUN_ID}/checkpoints
COMMON="--run_id ${RUN_ID} --results_root ${RESULTS_ROOT} --modality OCT --nb_classes 2 --disease_class 1 --batch_size 8 --num_workers 8"

if [ -z "${MODEL_TAG}" ]; then
    JOBS=""
    for MODEL in "${NCEX_MODELS[@]}"; do
        JID=$(sbatch --parsable --job-name=NCex_E5_eval_${MODEL} "$0" ${RUN_ID} ${MODEL})
        JOBS="${JOBS}:${JID}"
    done
    sbatch --job-name=NCex_E5_merge --dependency=afterok${JOBS} "$0" ${RUN_ID} merge
    exit 0
fi

nc_setup_job octxai

RESUME="--resume ${CKPT_OUT}/NCex_E5-${MODEL_TAG}/checkpoint-best.pth"
case "${MODEL_TAG}" in
    SAIL) FLAGS="${SAIL_EVAL_FLAGS} ${RESUME}" ;;
    ResNet-50|RETFound|EffNet-B4|ViT-B16)
        read -r MODEL FINETUNED_MODEL INPUT_SIZE <<< "$(baseline_spec ${MODEL_TAG})"
        FLAGS="--model ${MODEL} --finetune ${FINETUNED_MODEL} --input_size ${INPUT_SIZE} ${RESUME}" ;;
    merge)
        python NCex_E5_eval.py --mode merge ${COMMON}
        exit 0 ;;
    *) echo "Unknown model ${MODEL_TAG}"; exit 1 ;;
esac

TIMM_FUSED_ATTN=0 python NCex_E5_eval.py --mode run --model_tag ${MODEL_TAG} ${FLAGS} ${COMMON}
