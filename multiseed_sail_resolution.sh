#!/bin/bash
# multiseed_sail_resolution.sh — SAIL fusion-resolution ablation (ONLY=sail-res of multiseed_run_all.sh).
# SAIL fuses at 32x32 (enc layer3 + seg mask, 512 input). Variants (RES_VARIANTS in multiseed_run_all.sh):
#   r1-16 / r1-8   enc -2 / dec -1, both avg-pooled to 16x16 / 8x8 in the fusion head (--smp_size_match pool16 / pool8)
#   r2-16 / r2-8   enc -1 / dec -1 (layer4, 16x16): decoder_to_encoder (16x16) / pool8 (8x8)
# Each stage covers every dataset: UF (DME_binary AMD Glaucoma_binary ERM), OCTDL (DME AMD ERM), CellData (DME).
#   train      UF + OCTDL + CellData trainings of every variant
#   eval       XAI eval of each finished training, one Slurm job per method (RES_XAI, default gradcamv2 hirescam
#              gradcam++ rise): UF test split, OCTDL / CellData in-domain
#   transfer   the UF checkpoints XAI-evaluated on the same-disease public split (DME -> OCTDL + CellData, AMD, ERM -> OCTDL),
#              one Slurm job per method as in eval
#   lesion     layer maps of the OCTDL DME models on the full OCTDL test split
# Seeds: default 42 = the original run (UF split tune8-eval2, public data without a seed); give others to run them too.
#   bash multiseed_sail_resolution.sh train                            # original run
#   bash multiseed_sail_resolution.sh eval                             # once the trainings finished (unfinished ones are skipped)
#   bash multiseed_sail_resolution.sh transfer "1952 5235 8234 8386"   # the other seeds, one after another
#   bash multiseed_sail_resolution.sh train "42 1952 5235 8234 8386"   # original run first, then the seeds
#   DRY_RUN=1 bash multiseed_sail_resolution.sh train                  # print the jobs, submit nothing
#   RES_VARIANTS="r2-8:-1:-1:pool8" DATASETS="DME_binary_all_split" bash multiseed_sail_resolution.sh train
# Every multiseed_run_all.sh option applies (MAX_SLURM, RERUN_DONE, CHECK_CKPT, SEED_MODE, ...); rerunning skips what is
# done or queued.
STAGE=${1:-train}
SEEDS=${2:-42}
case "$STAGE" in
    train|eval|transfer|lesion) ;;
    *) echo "usage: bash multiseed_sail_resolution.sh <train|eval|transfer|lesion> [\"SEEDS\" (default 42 = original run)]" >&2
       exit 1 ;;
esac
RC=0
for SEED in $SEEDS; do
    echo "=== sail-res $STAGE, seed $SEED ==="
    ONLY=sail-res bash multiseed_run_all.sh "$SEED" "$STAGE" || RC=1
done
exit $RC
