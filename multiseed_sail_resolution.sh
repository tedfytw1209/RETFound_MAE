#!/bin/bash
# multiseed_sail_resolution.sh — SAIL fusion-resolution ablation (ONLY=sail-res of multiseed_run_all.sh).
# SAIL fuses at 32x32 (enc layer3 + seg mask, 512 input). Variants (RES_VARIANTS in multiseed_run_all.sh):
#   r1-16 / r1-8   enc -2 / dec -1, both avg-pooled to 16x16 / 8x8 in the fusion head (--smp_size_match pool16 / pool8)
#   r2-16 / r2-8   enc -1 / dec -1 (layer4, 16x16): decoder_to_encoder (16x16) / pool8 (8x8)
# Each stage covers every dataset: UF (DME_binary AMD Glaucoma_binary ERM), OCTDL (DME AMD ERM), CellData (DME).
#   train      UF + OCTDL + CellData trainings of every variant
#   eval       XAI eval of each finished training, one Slurm job per method (RES_XAI, default gradcamv2 (= Grad-CAM)
#              hirescam gradcam++; RES_XAI="gradcamv2 hirescam gradcam++ rise" adds rise): UF test split, OCTDL / CellData in-domain
#   transfer   the UF checkpoints XAI-evaluated on the same-disease public split (DME -> OCTDL + CellData, AMD, ERM -> OCTDL),
#              one Slurm job per method as in eval
#   lesion     layer maps of the OCTDL DME models on the full OCTDL test split
# Seeds: default 42 = the original run (UF split tune8-eval2, public data without a seed); give others to run them too.
#   bash multiseed_sail_resolution.sh train                            # original run
#   bash multiseed_sail_resolution.sh eval                             # once the trainings finished (unfinished ones are skipped)
#   bash multiseed_sail_resolution.sh transfer "1952 5235 8234 8386"   # the other seeds, one after another
#   bash multiseed_sail_resolution.sh train "42 1952 5235 8234 8386"   # original run first, then the seeds
#   DRY_RUN=1 bash multiseed_sail_resolution.sh train                  # print the jobs, submit nothing
#   MAX_SLURM=300 bash multiseed_sail_resolution.sh eval "42 1952"    # stop at 300 queued jobs; rerun later to go on
#   RES_VARIANTS="r2-8:-1:-1:pool8" DATASETS="DME_binary_all_split" bash multiseed_sail_resolution.sh train
# Every multiseed_run_all.sh option applies (RERUN_DONE, CHECK_CKPT, SEED_MODE, RES_XAI, ...).
#
# MAX_SLURM=N (0 = no limit, the default; as NC_submit_all.sh): never let your queue (squeue, pending + running, every job
#   of yours) go above N. At the limit nothing more is submitted, the seeds not reached yet are not started, and the
#   summary counts what is left: rerun the same command later to go on. DRY_RUN=1 counts its would-be submissions across
#   seeds, so a dry run stops where the real one would.
# Resume (multiseed_run_all.sh submit): rerunning the same command submits only what is missing:
#   finished (wandb FINISHED with test_* metrics, else SLURM COMPLETED with every XAI evaluation in its log)  -> skipped
#   queued or running (squeue, or a wandb run still running)                                                  -> skipped
#   last attempt FAILED / CANCELLED / TIMEOUT / OUT_OF_MEMORY / ..., or a wandb run that did not finish       -> [resume] resubmitted
#   eval / transfer / lesion whose training has not finished                                                  -> not ready (rerun later)
#   never submitted                                                                                           -> submitted
# (the original run, seed 42, is decided by SLURM alone: wandb is not read for it)
STAGE=${1:-train}
SEEDS=${2:-42}
MAX_SLURM=${MAX_SLURM:-0}
DRY_RUN=${DRY_RUN:-0}
usage() {
    echo "usage: bash multiseed_sail_resolution.sh <train|eval|transfer|lesion> [\"SEEDS\" (default 42 = original run)]" >&2
    exit 1
}

# ── validation, before anything is submitted ──
[ $# -le 2 ] || usage
case "$STAGE" in train|eval|transfer|lesion) ;; *) usage ;; esac
[[ "$MAX_SLURM" =~ ^[0-9]+$ ]] || { echo "[error] MAX_SLURM must be a non-negative integer (0 = no limit), got '$MAX_SLURM'" >&2; exit 1; }
[ -n "${SEEDS// /}" ] || { echo "[error] no seeds given" >&2; exit 1; }
for SEED in $SEEDS; do
    [[ "$SEED" =~ ^[0-9]+$ ]] || { echo "[error] bad seed '$SEED' (digits only)" >&2; exit 1; }
done
export MAX_SLURM DRY_RUN

TALLY=$(mktemp) || exit 1
trap 'rm -f "$TALLY"' EXIT
RC=0
LIMIT_SEED=""
NOT_STARTED=""
DRY_BASE=0
for SEED in $SEEDS; do
    if [ -n "$LIMIT_SEED" ]; then
        NOT_STARTED="$NOT_STARTED $SEED"
        continue
    fi
    echo "=== sail-res $STAGE, seed $SEED ==="
    LINES=$(grep -c . "$TALLY")
    if ! MS_TALLY=$TALLY MS_DRY_BASE=$DRY_BASE ONLY=sail-res bash multiseed_run_all.sh "$SEED" "$STAGE"; then
        echo "[error] sail-res $STAGE, seed $SEED: multiseed_run_all.sh failed" >&2
        RC=1
        continue
    fi
    if [ "$(grep -c . "$TALLY")" -le "$LINES" ]; then
        echo "[error] sail-res $STAGE, seed $SEED: no counts reported" >&2
        RC=1
        continue
    fi
    read -r _ SUB _ _ _ _ _ HIT < <(tail -n 1 "$TALLY")
    DRY_BASE=$((DRY_BASE + SUB))
    [ "$HIT" = "1" ] && LIMIT_SEED=$SEED
done

# ── summary over every seed ──
read -r S R D Q N L < <(awk '{ s += $2; r += $3; d += $4; q += $5; n += $6; l += $7 }
    END { print s + 0, r + 0, d + 0, q + 0, n + 0, l + 0 }' "$TALLY")
DRY=""
[ "$DRY_RUN" = "1" ] && DRY=" (DRY_RUN=1)"
echo "multiseed_sail_resolution $STAGE$DRY, seeds $SEEDS: $S submitted ($R of them rerun after a failed / cancelled /" \
    "incomplete attempt), $D skipped (done), $Q skipped (queued/running), $N not ready (training not finished)"
if [ -n "$LIMIT_SEED" ]; then
    echo "  $L left at seed $LIMIT_SEED${NOT_STARTED:+, seeds not started:$NOT_STARTED}: MAX_SLURM=$MAX_SLURM reached," \
        "rerun the same command later to continue"
fi
if [ "$N" -gt 0 ]; then
    echo "  rerun the same command once the trainings finish to submit the $N not-ready job(s)"
fi
exit $RC
