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
# NCex E4: saliency sanity checks (Test A cascading re-init, Test B disease vs healthy logit).
# Models: SAIL, ResNet-50, RETFound, EfficientNet-B4, ViT-B/16 at their native input sizes.
# Data:   100 test scans (50/50) from UF DME and from OCTDL ERM, the same scans for every model.
#
# Launch everything (samples -> 10 model jobs -> merge, chained with afterok):
#   bash NCex_E4_sanity.sh                     # RUN_ID defaults to E4_<date>
#   RUN_ID=E4_debug N_PER_CLASS=5 bash NCex_E4_sanity.sh
# Pre-flight (login node, no job): bash NCex_E4_sanity.sh check
# Single stages (what the launcher submits):
#   sbatch NCex_E4_sanity.sh samples <UF_DME|OCTDL_ERM> <RUN_ID>
#   sbatch NCex_E4_sanity.sh run <SAIL|ResNet-50|RETFound|EffNet-B4|ViT-B16> <UF_DME|OCTDL_ERM> <RUN_ID>
#   sbatch NCex_E4_sanity.sh merge <RUN_ID>
# Results: ${RESULTS_ROOT}/NCex/E4/<RUN_ID>/{sanity.csv,config.yaml,examples/,parts/,configs/}
# ─────────────────────────────────────────────────────────────────────────────

source ./NCex_sbatch_common.sh || exit 1   # RESULTS_ROOT CKPT_DIR SEG_CKPT NCEX_MODELS SAIL_EVAL_FLAGS SAIL_SUFFIX ...
N_PER_CLASS=${N_PER_CLASS:-50}
DATASETS=(UF_DME OCTDL_ERM)

dataset_flags() {
    # $1=dataset tag -> data flags
    case "$1" in
        UF_DME)    echo "--data_path $(SPLIT_DIR= uf_csv DME_binary_all_split) --img_dir ${UF_IMG_DIR}" ;;
        OCTDL_ERM) echo "--data_path /orange/ruogu.fang/tienyuchang/OCTDL/ERM_all.csv --img_dir /orange/ruogu.fang/tienyuchang/OCTDL/" ;;
        *) echo "Unknown dataset $1" >&2; exit 1 ;;
    esac
}

baseline_resume() {
    # $1=dataset tag $2=model tag $3=FINETUNED_MODEL -> paper checkpoint (same paths as baseline_multirun_XAI_eval_full.sh / KDD_public_transfer_UF_baselines.sh)
    case "$1" in
        UF_DME)    RUN_SUFFIX= ref_ckpt "$2" DME_binary_all_split ;;
        OCTDL_ERM) echo "${CKPT_DIR}/ERM_all-OCTDL-all-$3-OCT-bs16ep50lr5e-4optadamw-defaulteval--/checkpoint-best.pth" ;;
    esac
}

model_flags() {
    # $1=model tag $2=dataset tag -> model flags incl. --resume
    case "$1" in
        SAIL)
            case "$2" in
                UF_DME)    RESUME=$(RUN_SUFFIX= ref_ckpt SAIL DME_binary_all_split) ;;
                OCTDL_ERM) RESUME="${CKPT_DIR}/ERM_all-OCTDL-all-${SEG_CKPT}-OCT-bs16ep50lr1e-4optadamw-defaulteval-trsub0-${SAIL_SUFFIX}/checkpoint-best.pth" ;;
            esac
            echo "${SAIL_EVAL_FLAGS} --resume ${RESUME}" ;;
        ResNet-50|RETFound|EffNet-B4|ViT-B16)
            local MODEL FINETUNED_MODEL INPUT_SIZE   # the caller's MODEL loop variable stays
            read -r MODEL FINETUNED_MODEL INPUT_SIZE <<< "$(baseline_spec $1)"
            echo "--model ${MODEL} --finetune ${FINETUNED_MODEL} --input_size ${INPUT_SIZE} --resume $(baseline_resume $2 $1 ${FINETUNED_MODEL})" ;;
        *) echo "Unknown model $1" >&2; exit 1 ;;
    esac
}

COMMON="--nb_classes 2 --batch_size 8 --num_workers 8 --results_root ${RESULTS_ROOT} --n_per_class ${N_PER_CLASS}"

flag_value() {
    # $1=flag string $2=flag name -> value following the flag
    echo "$1" | awk -v k="$2" '{for (i = 1; i < NF; i++) if ($i == k) print $(i + 1)}'
}

STAGE=$1
if [ "${STAGE}" == "check" ]; then
    # ── pre-flight: every data CSV, image dir and checkpoint exists (no job submitted) ──
    N_MISSING=0
    for DATASET in "${DATASETS[@]}"; do
        DFLAGS=$(dataset_flags ${DATASET})
        for P in "$(flag_value "${DFLAGS}" --data_path)" "$(flag_value "${DFLAGS}" --img_dir)"; do
            if [ -e "${P}" ]; then echo "OK      ${DATASET} data ${P}"; else echo "MISSING ${DATASET} data ${P}"; N_MISSING=$((N_MISSING + 1)); fi
        done
        for MODEL in "${NCEX_MODELS[@]}"; do
            P=$(flag_value "$(model_flags ${MODEL} ${DATASET})" --resume)
            if [ -f "${P}" ]; then echo "OK      ${MODEL}/${DATASET} ${P}"; else echo "MISSING ${MODEL}/${DATASET} ${P}"; N_MISSING=$((N_MISSING + 1)); fi
        done
    done
    if [ -f "${SEG_CKPT}" ]; then echo "OK      Stage-I ${SEG_CKPT}"; else echo "MISSING Stage-I ${SEG_CKPT}"; N_MISSING=$((N_MISSING + 1)); fi
    echo "${N_MISSING} missing"
    exit ${N_MISSING}
fi
if [ -z "${STAGE}" ]; then
    # ── launcher ──
    RUN_ID=${RUN_ID:-E4_$(date +%Y%m%d_%H%M)}
    echo "Submitting E4 run ${RUN_ID}"
    SAMPLE_JOBS=""
    for DATASET in "${DATASETS[@]}"; do
        JID=$(sbatch --parsable --job-name=NCex_E4_samples "$0" samples ${DATASET} ${RUN_ID})
        SAMPLE_JOBS="${SAMPLE_JOBS}:${JID}"
    done
    RUN_JOBS=""
    for DATASET in "${DATASETS[@]}"; do
        for MODEL in "${NCEX_MODELS[@]}"; do
            JID=$(sbatch --parsable --job-name=NCex_E4_${MODEL}_${DATASET} --dependency=afterok${SAMPLE_JOBS} "$0" run ${MODEL} ${DATASET} ${RUN_ID})
            RUN_JOBS="${RUN_JOBS}:${JID}"
        done
    done
    sbatch --job-name=NCex_E4_merge --dependency=afterok${RUN_JOBS} "$0" merge ${RUN_ID}
    exit 0
fi

nc_setup_job octxai

case "${STAGE}" in
    samples)
        DATASET=$2; RUN_ID=$3
        python NCex_E4_sanity.py --mode samples --run_id ${RUN_ID} --dataset_tag ${DATASET} $(dataset_flags ${DATASET}) ${COMMON} --input_size 224
        ;;
    run)
        MODEL=$2; DATASET=$3; RUN_ID=$4
        TIMM_FUSED_ATTN=0 python NCex_E4_sanity.py --mode run --run_id ${RUN_ID} --model_tag ${MODEL} --dataset_tag ${DATASET} $(dataset_flags ${DATASET}) $(model_flags ${MODEL} ${DATASET}) ${COMMON}
        ;;
    merge)
        RUN_ID=$2
        python NCex_E4_sanity.py --mode merge --run_id ${RUN_ID} ${COMMON}
        ;;
    *) echo "Unknown stage ${STAGE}"; exit 1 ;;
esac
