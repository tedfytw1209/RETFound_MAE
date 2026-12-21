#!/bin/bash
# multiseed_run_all.sh — submit every multi-seed experiment for ONE seed.
#   baseline seeds: 1952 5235 8234 8386
#   bash multiseed_run_all.sh 1952 train     # UF baselines + UF SMP + UF sail-enc + OCTDL/CellData baselines + OCTDL SAIL
#   bash multiseed_run_all.sh 1952 eval      # UF XAI eval (after the train jobs finish: it skips runs that are not ready yet)
#   bash multiseed_run_all.sh 1952 transfer  # UF -> public transfer: the UF checkpoints of this seed, XAI-evaluated on the
#                                            # same-disease public split (as KDD_UF_transfer_public_baselines.sh / _smp.sh)
#   bash multiseed_run_all.sh 1952 lesion    # lesion alignment: layer maps of the OCTDL-trained models of this seed on
#                                            # the full OCTDL test split (as run_xai_layermap_multirun_octdl_testset.sh)
#   bash multiseed_run_all.sh 1952 lesion-xf # transfer lesion alignment: the same layer maps, of the UF models of this
#                                            # seed applied to OCTDL (task OCTDL_DME-xfUF-s<k>; after the UF trainings)
#   bash multiseed_run_all.sh 42 transfer    # the same two on the original (default-seed) checkpoints: jobs ms-orig-...,
#   bash multiseed_run_all.sh 42 lesion      # SEED unset in them; OCTDL baselines read from $MODEL_DIR (PUB_MODEL_DIR)
#   bash multiseed_run_all.sh 42 lesion-xf   # (lesion-xf: task OCTDL_DME-xfUF)
#   DRY_RUN=1 bash multiseed_run_all.sh 1952 train   # print the commands, submit nothing
# env: SEED_MODE=split|train   UF seed mode (default split); OCTDL/CellData always vary the training seed only
#      DATASETS="..."          UF datasets (default: DME_binary AMD Glaucoma_binary ERM)
#      OCTDL_STUDIES="..."     OCTDL studies trained in the train stage: 4 baselines + SAIL each (default: DME_all AMD_all ERM_all)
#      CELLDATA_STUDIES="..."  CellData (OCT2017) studies trained in the train stage: 4 baselines each (default: DME_all;
#                              OCT2017 has no AMD/ERM)
#      LESION_STUDIES="..."    OCTDL studies of the lesion / lesion-xf layer maps (default: DME_all; each must be in
#                              OCTDL_STUDIES for lesion, and have a same-disease UF dataset for lesion-xf)
#      PUB_MODEL_DIR=DIR       where the OCTDL/CellData baseline trainings write their run dirs (they pass no --output_dir:
#                              default ./output_dir of the directory this is run from, which is where their jobs start;
#                              for seed 42 (the original run) default $MODEL_DIR, where those runs were moved)
#      MAX_SLURM=N             never let your queue (squeue, pending + running) go above N jobs: stop and report what is left
#      MS_TALLY=<file>         append "<seed> submitted resumed done queued not_ready left limit_hit" (for a seed loop)
#      MS_DRY_BASE=N           DRY_RUN + MAX_SLURM: N jobs already "submitted" by earlier calls of the same dry run
#      MS_WANDB_TAGS=a,b       wandb tags of the runs this call submits (WANDB_TAGS in the job env, read by wandb.init).
#                              Default: "main,multiseed" for the eval stage (UF XAI eval, incl. its sail-enc jobs), as the
#                              earlier runs of it were tagged by hand; none for the other stages and for ONLY=sail-res.
#                              MS_WANDB_TAGS= (empty) tags nothing
#      RERUN_DONE=1            resubmit jobs that already finished (default: skip them)
#      WANDB_CHECK=0           do not read wandb (default: read it when it can be queried; WANDB_ENTITY=<team> if needed)
#      CHECK_CKPT=0            eval: submit even if the checkpoint is not there yet / the training job is still running
#      ONLY=sail-enc           run only the sail-enc jobs (default: all; see multiseed_sail_enc_tmp.sh)
#      SAIL_ENC_XAI="rise"     XAI methods for the sail-enc eval (KDD_rise_enceval.sh uses rise)
#      ONLY=sail-res           run only the SAIL fusion-resolution ablation (see multiseed_sail_resolution.sh), in every
#                              stage: UF + OCTDL + CellData training, their XAI eval, UF -> public transfer, OCTDL lesion
#                              layer maps. Never part of ONLY=all. Seed 42 (split mode) is allowed here and means the
#                              original run (SEED unset in the jobs; wandb is not read for it, SLURM alone decides).
#      RES_VARIANTS="..."      ablation variants, "<tag>:<enc_idx>:<dec_idx>:<size_match>" (default: the four below)
#      RES_XAI="..."           XAI methods of the sail-res eval and transfer, one Slurm job per method and checkpoint
#                              (default "gradcamv2 hirescam gradcam++"; add rise to run it too. gradcamv2 is the Grad-CAM that runs on SMP
#                              models: --xai gradcam (baselines/GradCAM.py) has no SMP target layer)
#      RES_OCTDL_STUDIES / RES_CELLDATA_STUDIES   public studies of the ablation (default as KDD_rise_eval_<PUB>.sh:
#                              "DME_all AMD_all ERM_all" / "DME_all")
# Resume: rerunning the same command submits only what is missing. wandb (multiseed_wandb_status.py) is read first,
# because that is what aggregate_multiseed.py aggregates, and it also recognizes runs submitted before the ms-... job
# names existed (the run names are deterministic; eval runs are matched by checkpoint + XAI method + data_path, so the
# UF test-split eval and the public transfer evals of one checkpoint are told apart):
#   - every wandb run of the job FINISHED with test_* metrics  -> skipped
#   - a wandb run is still RUNNING (any of the job's runs)      -> skipped, with a "[skip] already running" note
#   - a wandb run exists but did not finish (crashed/failed/killed, or only some XAI methods) -> rerun, whatever
#     SLURM says, with a "[resume] <job>: wandb run(s) not finished (...)" note
#   - no wandb run (not run yet), or wandb not readable (then a note says so) -> the SLURM rules below decide
#     (never submitted -> submitted; a job queued in squeue is skipped)
# (a run whose job died is shown as running until wandb notices the lost heartbeat and marks it crashed: rerun later)
# SLURM: every job is named ms-<mode>-<seed>-<kind>-...:
#   - already in squeue (queued/running)            -> skipped
#   - COMPLETED in sacct (last SACCT_DAYS days)     -> skipped, but an eval job must also have logged every XAI
#     evaluation (the eval drivers run their methods inline, so a method killed for memory does not fail the job);
#     otherwise it is rerun and the note says "only n/m XAI evaluations finished" (the rerun reuses the cached heatmaps)
#   - last attempt CANCELLED/FAILED/OUT_OF_MEMORY/TIMEOUT/... -> rerun, with a "[resume] <job>: last attempt <STATE>" note
#   - never submitted                               -> submitted
# Training cannot continue mid-run (only checkpoint-best is saved), so a cancelled training restarts from epoch 0.
# eval waits for the training: it is only submitted once the training job COMPLETED (or, for a run made before these job
# names existed, once log.txt reached the last epoch). checkpoint-best.pth alone is not enough: it exists after epoch 1,
# also for a training that was cancelled half way.
# The baselines are submitted one job per model (not through baseline_multirun_XAI_model_train.sh, which always submits
# all four and spawns its jobs later), so each model is resumed and counted on its own.
# transfer, like eval, waits for the UF trainings. Each transfer job is one finetune_retfound_<OCTDL|Celldata>_eval.sh
# (3 XAI methods inline, run with --no_save_heatmaps like KDD_UF_transfer_public_baselines.sh: an eval run name holds
# only <study>-<data> of its data, not where the checkpoint was trained, so in SEED_MODE=train a transfer run has the
# name of an in-domain OCTDL eval of the same training seed, and a heatmap cache could be read across models).
# lesion waits for the OCTDL trainings (train stage). Its jobs log no test_* metrics (wandb project RETFound_MAE_XAI_Case_Study),
# so only SLURM decides whether one is done; the --task label carries the seed (OCTDL_DME-seed<k>), which keeps each
# seed's heatmaps and <task>_results.csv apart under the script's output dir. lesion-xf works the same way, but waits for
# the UF trainings (as transfer) and uses --task OCTDL_<study>-xfUF<UF seed suffix>.
# The original run (seed 42 in split mode) already exists, so train/eval refuse it instead of overwriting it; transfer,
# lesion, lesion-xf and ONLY=sail-res accept it (they read the original checkpoints; a training counts as finished from its log.txt).
SEED=$1
STAGE=${2:-train}
if [ -z "$SEED" ]; then
    echo "usage: bash multiseed_run_all.sh <SEED> [train|eval|transfer|lesion|lesion-xf]" >&2
    exit 1
fi
source ./multiseed_env.sh || exit 1
# JOB_SEED: the SEED the submitted jobs get (empty = the original run, which the public-data scripts need: they force
# SEED_MODE=train, where multiseed_env.sh refuses SEED=42)
JOB_SEED=$SEED
ORIGINAL=0
if [ -z "$RUN_SUFFIX" ] && [ "$SEED_MODE" = "split" ] \
        && { [ "${ONLY:-all}" = "sail-res" ] || [ "$STAGE" = "transfer" ] || [ "$STAGE" = "lesion" ] \
            || [ "$STAGE" = "lesion-xf" ]; }; then
    echo "[multiseed_run_all] SEED=$SEED: the original run (sail-res, transfer, lesion, lesion-xf only; wandb not read, SLURM alone decides)" >&2
    JOB_SEED=""
    ORIGINAL=1
    WANDB_CHECK=0
elif [ -z "$RUN_SUFFIX" ]; then
    echo "[multiseed_run_all] SEED=$SEED SEED_MODE=$SEED_MODE is the original run; pick another seed" >&2
    exit 1
fi

DRY_RUN=${DRY_RUN:-0}
CHECK_CKPT=${CHECK_CKPT:-1}
MAX_SLURM=${MAX_SLURM:-0}
RERUN_DONE=${RERUN_DONE:-0}
SACCT_DAYS=${SACCT_DAYS:-90}
WANDB_CHECK=${WANDB_CHECK:-1}
WANDB_STATUS_CMD=${WANDB_STATUS_CMD:-"python multiseed_wandb_status.py"}
WANDB_ENTITY=${WANDB_ENTITY:-}
DATASETS=${DATASETS:-"DME_binary_all_split AMD_all_split Glaucoma_binary_all_split ERM_all_split"}
if [ -n "${PUBLIC_DATASETS+x}" ]; then
    echo "PUBLIC_DATASETS is replaced by OCTDL_STUDIES / CELLDATA_STUDIES (train) and LESION_STUDIES (lesion, lesion-xf)" >&2
    exit 1
fi
OCTDL_STUDIES=${OCTDL_STUDIES:-"DME_all AMD_all ERM_all"}
CELLDATA_STUDIES=${CELLDATA_STUDIES:-"DME_all"}
LESION_STUDIES=${LESION_STUDIES:-"DME_all"}
ONLY=${ONLY:-all}
SAIL_ENC_XAI=${SAIL_ENC_XAI:-"rise"}
if [ "$ONLY" != "all" ] && [ "$ONLY" != "sail-enc" ] && [ "$ONLY" != "sail-res" ]; then
    echo "unknown ONLY='$ONLY' (all|sail-enc|sail-res)" >&2
    exit 1
fi
case "$MAX_SLURM" in
    ''|*[!0-9]*) echo "MAX_SLURM must be a non-negative integer (0 = no limit), got '$MAX_SLURM'" >&2; exit 1 ;;
esac
# wandb tags of the submitted runs (no script passes tags= to wandb.init, so the WANDB_TAGS env var of the job applies)
if [ -n "${MS_WANDB_TAGS+x}" ]; then
    JOB_TAGS=$MS_WANDB_TAGS
elif [ "$STAGE" = "eval" ] && [ "$ONLY" != "sail-res" ]; then
    JOB_TAGS="main,multiseed"
else
    JOB_TAGS=""
fi
data_type="IRB2024_v5_all"
MODEL_DIR=${MODEL_DIR:-"/orange/ruogu.fang/tienyuchang/RETfound_results"}
SEG_CKPT="/blue/ruogu.fang/tienyuchang/RETFound_MAE/Seg_checkpoints/best_model_multiclass_resnet50_new.pth"

# UF SMP configuration (the single-seed example in README_OCTXAI.md / the driver comments: edit to match yours)
SMP_MODE="fuse"; SMP_FUSE="weighted_sum"; SMP_ALPHA="0.5"; SMP_SIZE_MATCH="decoder_to_encoder"
SMP_FUSION_DIM="9"; SMP_ALIGN="pre"; SMP_ENC_IDX="-2"; SMP_DEC_IDX="-1"; SMP_CLASSIFIER="conv"
SMP_ALPHA_TYPE="scalar"; SMP_ADD1="--seg_mask"; SMP_ADD2="--smp_learnable_alpha"
SMP_TARGET="head"; SMP_SELECT="-1"; SMP_STEP_PIXELS="1024" # XAI eval only

# sail-res: SAIL fusion-resolution ablation = the SMP configuration above with only enc_idx / dec_idx / size_match changed.
# At 512 input (resnet50) SAIL fuses at 32x32 (enc -2 = layer3, 32x32; the seg mask avg-pooled to it).
#   r1-16 / r1-8: enc -2 / dec -1, both avg-pooled to 16x16 / 8x8 in the fusion head (pool<N>)
#   r2-16 / r2-8: enc -1 (layer4, 16x16) / dec -1: decoder_to_encoder fuses at 16x16; pool8 pools both to 8x8
RES_VARIANTS=${RES_VARIANTS:-"r1-16:-2:-1:pool16 r1-8:-2:-1:pool8 r2-16:-1:-1:decoder_to_encoder r2-8:-1:-1:pool8"}
RES_OCTDL_STUDIES=${RES_OCTDL_STUDIES:-"DME_all AMD_all ERM_all"}
RES_CELLDATA_STUDIES=${RES_CELLDATA_STUDIES:-"DME_all"}
RES_XAI=${RES_XAI:-"gradcamv2 hirescam gradcam++"}

# sail-enc: SMP in enc mode, as in KDD_rise_enceval.sh (its RESUME dir carries no extra train flags, and its eval passes none)
SAIL_ENC_MODE="enc"; SAIL_ENC_FUSE="weighted_sum"; SAIL_ENC_ALPHA="0.5"; SAIL_ENC_SIZE_MATCH="decoder_to_encoder"
SAIL_ENC_FUSION_DIM="0"; SAIL_ENC_ALIGN="pre"; SAIL_ENC_ENC_IDX="-1"; SAIL_ENC_DEC_IDX="-1"; SAIL_ENC_CLASSIFIER="conv"
SAIL_ENC_ALPHA_TYPE="scalar"; SAIL_ENC_ADD1=""; SAIL_ENC_ADD2=""
SAIL_ENC_TARGET="head"; SAIL_ENC_SELECT="-1"; SAIL_ENC_STEP_PIXELS="1024" # XAI eval only
THICKNESS_DIR="/orange/ruogu.fang/tienyuchang/IRB2024_OCT_thickness/Data/"

# epochs of the training scripts (Epochs= in finetune_..._full2.sh / ..._smp_full.sh): the last epoch marks a finished run in log.txt
BASELINE_EPOCHS=50
SMP_EPOCHS=100
# XAI methods looped by baseline_multirun_XAI_eval_full.sh / _smp.sh: a finished driver job has one wandb run (and one log line) per method
EVAL_FULL_XAI="hirescam gradcam++ gradcamv2"
EVAL_SMP_XAI="hirescam gradcamv2 gradcam++"
# ... and by finetune_retfound_OCTDL_eval.sh / finetune_retfound_Celldata_eval.sh (the transfer stage; they ignore their XAI argument)
EVAL_PUB_XAI="hirescam gradcamv2 gradcam++"

# --- public data -------------------------------------------------------------------------------------------------------
# OCTDL/CellData baseline trainings: epochs (log.txt) and output dir (see PUB_MODEL_DIR above)
if [ "$ORIGINAL" = "1" ]; then
    PUB_MODEL_DIR=${PUB_MODEL_DIR:-"$MODEL_DIR"} # the original OCTDL runs (run_xai_layermap_multirun_octdl_testset.sh)
else
    PUB_MODEL_DIR=${PUB_MODEL_DIR:-"$PWD/output_dir"}
fi
OCTDL_EPOCHS=50
# OCTDL SAIL (finetune_retfound_OCTDL_smp.sh, --output_dir $MODEL_DIR): the UF SMP configuration, at the OCTDL learning
# rate of the original run in run_xai_layermap_multirun_octdl_testset.sh (bs16ep50lr1e-4)
PUB_SMP_LR="1e-4"
PUB_SMP_EPOCHS=50
CELLDATA_SMP_EPOCHS=5 # finetune_retfound_Celldata_smp.sh (KDD_rise_eval_Celldata.sh: bs16ep5lr1e-4)
# UF -> public transfer targets (KDD_UF_transfer_public_*.sh): "<OCTDL|Celldata>:<study>" per UF dataset; none for Glaucoma
xfer_targets() {
    case "$1" in
        DME_binary_all_split) echo "OCTDL:DME_all Celldata:DME_all" ;;
        AMD_all_split) echo "OCTDL:AMD_all" ;;
        ERM_all_split) echo "OCTDL:ERM_all" ;;
    esac
}
# --data_path of each eval script (the wandb eval key): finetune_retfound_UFbenchmark_v5_eval_*.sh, finetune_retfound_<PUB>_eval.sh
uf_csv() { echo "/orange/ruogu.fang/tienyuchang/OCTRFF_Data/data/UF-cohort/$data_type/split/$SPLIT_DIR/$1.csv"; }
pub_csv() { # <OCTDL|Celldata> <study>
    case "$1" in
        OCTDL) echo "/orange/ruogu.fang/tienyuchang/OCTDL/$2.csv" ;;
        Celldata) echo "/orange/ruogu.fang/tienyuchang/CellData/OCT/$2.csv" ;;
    esac
}
pub_mask_dir() { # the eval scripts' thickness-dir argument (KDD_UF_transfer_public_*.sh)
    case "$1" in
        OCTDL) echo "/orange/ruogu.fang/tienyuchang/OCTDL_masks_multiclass_resnet50_new/" ;;
        Celldata) echo "/orange/ruogu.fang/tienyuchang/CellData_masks_multiclass_resnet50_new/" ;;
    esac
}

# the 4 baselines of baseline_multirun_XAI_model_train.sh: "MODEL FINETUNED_MODEL EVAL_INPUT_SIZE"
BASELINES=("RETFound_mae RETFound_mae_natureOCT 224" "resnet-50 microsoft/resnet-50 224"
           "vit-base-patch16-224 google/vit-base-patch16-224-in21k 224" "timm_efficientnet-b4 timm_efficientnet-b4 380")

# job names: ms-<mode>-<seed>-<kind>-<dataset>[-<model>]; the public-data jobs always vary the training seed only
TAG="$SEED_MODE-$SEED"
PUB_TAG="train-$SEED"
PUB_SUFFIX="-seed$SEED"
if [ "$ORIGINAL" = "1" ]; then
    TAG="orig"
    PUB_TAG="orig"
    PUB_SUFFIX=""
fi

# Run names = the training scripts' --task (the output dir name, and the wandb run name with a trailing "/"), without
# MODEL_DIR. The seed suffix is added by main_finetune*.py (util/multiseed.py), mirrored here by RUN_SUFFIX.
base_run() { echo "$1-$data_type-all-$2-OCT-bs32ep50lr5e-4optadamw-defaulteval-trsub0--${RUN_SUFFIX}"; } # <dataset> <finetuned model>
smp_run_v() { echo "$1-$data_type-all-$SEG_CKPT-OCT-bs16ep100lr5e-4optadamw-defaulteval-trsub0-$SMP_MODE-smp$SMP_FUSE-$SMP_ALIGN-$SMP_FUSION_DIM-fea$2$3-$SMP_ALPHA-$4-$SMP_CLASSIFIER-alpha$SMP_ALPHA_TYPE-$SMP_ADD1-$SMP_ADD2-"; } # <dataset> <enc_idx> <dec_idx> <size_match>, no seed suffix
smp_run() { smp_run_v "$1" "$SMP_ENC_IDX" "$SMP_DEC_IDX" "$SMP_SIZE_MATCH"; } # <dataset>, no seed suffix
enc_run() { echo "$1-$data_type-all-$SEG_CKPT-OCT-bs16ep100lr5e-4optadamw-defaulteval-trsub0-$SAIL_ENC_MODE-smp$SAIL_ENC_FUSE-$SAIL_ENC_ALIGN-$SAIL_ENC_FUSION_DIM-fea$SAIL_ENC_ENC_IDX$SAIL_ENC_DEC_IDX-$SAIL_ENC_ALPHA-$SAIL_ENC_SIZE_MATCH-$SAIL_ENC_CLASSIFIER-alpha$SAIL_ENC_ALPHA_TYPE-$SAIL_ENC_ADD1-$SAIL_ENC_ADD2-"; } # <dataset>, no seed suffix
if [ "$ORIGINAL" = "1" ]; then
    # The original (default-seed) UF runs carry older names (NCex_sbatch_common.sh ref_ckpt, KDD_UF_transfer_public_*.sh):
    # baselines bs16 (finetune_retfound_UFbenchmark_irb2024v5_full.sh, before full2's bs32), and SAIL / sail-enc without
    # the alpha<type> field (added to the SMP run names later). Only transfer / lesion-xf read these (train/eval refuse
    # seed 42); the sail-res variants were trained by this runner, so smp_run_v keeps the current names.
    base_run() { echo "$1-$data_type-all-$2-OCT-bs16ep50lr5e-4optadamw-defaulteval-trsub0--"; }
    smp_run() { echo "$1-$data_type-all-$SEG_CKPT-OCT-bs16ep100lr5e-4optadamw-defaulteval-trsub0-$SMP_MODE-smp$SMP_FUSE-$SMP_ALIGN-$SMP_FUSION_DIM-fea$SMP_ENC_IDX$SMP_DEC_IDX-$SMP_ALPHA-$SMP_SIZE_MATCH-$SMP_CLASSIFIER-$SMP_ADD1-$SMP_ADD2-"; }
    enc_run() { echo "$1-$data_type-all-$SEG_CKPT-OCT-bs16ep100lr5e-4optadamw-defaulteval-trsub0-$SAIL_ENC_MODE-smp$SAIL_ENC_FUSE-$SAIL_ENC_ALIGN-$SAIL_ENC_FUSION_DIM-fea$SAIL_ENC_ENC_IDX$SAIL_ENC_DEC_IDX-$SAIL_ENC_ALPHA-$SAIL_ENC_SIZE_MATCH-$SAIL_ENC_CLASSIFIER-$SAIL_ENC_ADD1-$SAIL_ENC_ADD2-"; }
fi
pub_run() { # <OCTDL|Celldata> <dataset> <finetuned model>
    case "$1" in
        OCTDL) echo "$2-OCTDL-all-$3-OCT-bs16ep50lr5e-4optadamw-defaulteval--$PUB_SUFFIX" ;;
        Celldata) echo "$2-CellData-all-$3-OCT-bs16ep3lr5e-4optadamw-defaulteval--$PUB_SUFFIX" ;;
    esac
}
pub_studies() { case "$1" in OCTDL) echo "$OCTDL_STUDIES" ;; Celldata) echo "$CELLDATA_STUDIES" ;; esac; } # train stage
pub_smp_epochs() { case "$1" in OCTDL) echo $PUB_SMP_EPOCHS ;; Celldata) echo $CELLDATA_SMP_EPOCHS ;; esac; }
pub_smp_run_v() { # <OCTDL|Celldata> <study> <enc_idx> <dec_idx> <size_match>: finetune_retfound_<PUB>_smp.sh run name, with the seed suffix
    local data=OCTDL
    [ "$1" = "Celldata" ] && data=CellData
    echo "$2-$data-all-$SEG_CKPT-OCT-bs16ep$(pub_smp_epochs $1)lr${PUB_SMP_LR}optadamw-defaulteval-trsub0-$SMP_MODE-smp$SMP_FUSE-$SMP_ALIGN-$SMP_FUSION_DIM-fea$3$4-$SMP_ALPHA-$5-$SMP_CLASSIFIER-$SMP_ADD1-$SMP_ADD2-$PUB_SUFFIX"
}
pub_smp_run() { pub_smp_run_v OCTDL "$1" "$SMP_ENC_IDX" "$SMP_DEC_IDX" "$SMP_SIZE_MATCH"; } # <OCTDL study>
# wandb keys of an eval job: one "<checkpoint>|<xai method>|<data_path>" per method (config.resume / .xai / .data_path of its runs)
eval_keys() { local x; for x in $2; do printf '%s|%s|%s\n' "$1" "$x" "$3"; done; } # <checkpoint> <xai methods> <data_path>
count_words() { echo $#; }

SUBMITTED=0
SKIPPED=0
SKIP_DONE=0
SKIP_QUEUED=0
RESUMED=0
LEFT=0
LIMIT_HIT=0
SBATCH_FAILED=0
SLURM_USER=${USER:-$(whoami)}
HAVE_SLURM=0
if command -v squeue >/dev/null 2>&1 && command -v sacct >/dev/null 2>&1; then
    HAVE_SLURM=1
else
    echo "[multiseed_run_all] squeue/sacct not found: resume and MAX_SLURM are not checked" >&2
fi

in_list() { printf '%s\n' "$1" | grep -Fxq -- "$2"; }
queued_now() { if [ "$HAVE_SLURM" = "1" ]; then squeue -u "$SLURM_USER" -h -o %j 2>/dev/null; fi; return 0; }
# every attempt of our jobs, as name|state|jobid|workdir (sacct keeps cancelled/failed/timed-out ones too)
SACCT_ROWS=""
if [ "$HAVE_SLURM" = "1" ]; then
    SACCT_ROWS=$(sacct -u "$SLURM_USER" -X -n -P -S "now-${SACCT_DAYS}days" --format=JobName,State,JobID,WorkDir 2>/dev/null | grep '^ms-')
fi
# "completed" if any attempt of this job name COMPLETED, else the state of its newest attempt
# (CANCELLED, FAILED, OUT_OF_MEMORY, TIMEOUT, NODE_FAIL, ...), else "none"
job_state() {
    printf '%s\n' "$SACCT_ROWS" | awk -F'|' -v n="$1" '
        $1 == n { split($2, s, " "); if (s[1] == "COMPLETED") done = 1; if ($3 + 0 >= last) { last = $3 + 0; st = s[1] } }
        END { if (done) print "completed"; else if (st != "") print st; else print "none" }'
}
# A COMPLETED eval job is not necessarily a finished one: the eval drivers run their XAI methods inline, so a method
# that dies (e.g. killed for memory) does not fail the job when a later one succeeds. Each finished XAI evaluation prints
# "XAI Evaluation time" into the job log (<workdir>/<job-name>.<jobid>.out), so count those.
LAST_EVAL_NOTE=""
evals_finished() { # <job-name> <expected number of XAI evaluations>
    local rows id wd out n seen=0
    LAST_EVAL_NOTE=""
    rows=$(printf '%s\n' "$SACCT_ROWS" | awk -F'|' -v n="$1" '$1 == n && $2 ~ /^COMPLETED/' | sort -t'|' -k3,3nr)
    while IFS='|' read -r _ _ id wd; do
        out="$wd/$1.$id.out"
        [ -n "$id" ] && [ -f "$out" ] || continue
        seen=1
        n=$(grep -c 'XAI Evaluation time' "$out")
        if [ "$n" -ge "$2" ]; then
            return 0
        fi
        LAST_EVAL_NOTE="only $n/$2 XAI evaluations finished in $out"
    done <<< "$rows"
    if [ "$seen" = "1" ]; then
        return 1
    fi
    LAST_EVAL_NOTE="unverified: no job log found"
    return 0
}

# --- wandb: the record aggregate_multiseed.py reads (only runs that FINISHED with test_* metrics count there) -----------
# It also covers runs submitted before the ms-... job names existed, since the wandb run names are deterministic.
# When wandb cannot be read (not installed in this python, no login, no network) the SLURM state alone decides.
WB_P_TRAIN="RETFound_MAE"; WB_P_SMP="RETFound_MAE_XAI"; WB_P_EVAL="RETFound_MAE_XAI_Evaluation"
WB_REGEX="-s${SEED}/?\$|-seed${SEED}" # run names carry -s<seed> (split mode) or -seed<seed> (train mode)
# wb_load <project>: fetch the project's run table once (into $WBT_<project>) in THIS shell; fails when wandb is unavailable
wb_load() {
    local project=$1 var="WBT_$1" failed="WBF_$1" kind=train out err rc
    if [ "$WANDB_CHECK" != "1" ] || [ -n "${!failed}" ]; then
        return 1
    fi
    if [ -z "${!var+x}" ]; then
        if [ "$project" = "$WB_P_EVAL" ]; then
            kind=eval
        fi
        err=$(mktemp)
        out=$($WANDB_STATUS_CMD --project "$project" --kind "$kind" --regex="$WB_REGEX" ${WANDB_ENTITY:+--entity "$WANDB_ENTITY"} 2>"$err")
        rc=$?
        if [ "$rc" -ne 0 ]; then
            echo "[multiseed_run_all] wandb status of $project unavailable ($(head -n 1 "$err")): using SLURM state only" >&2
            printf -v "$failed" '%s' 1
            rm -f "$err"
            return 1
        fi
        rm -f "$err"
        printf -v "$var" '%s' "$out"
    fi
}
# wb_verdict <project> <newline-separated keys>: WB_VERDICT = done (every key finished) | running (not done, and some key is
# still running: the job is in flight) | partial (some run exists, none running, but not every key finished: crashed/failed/
# killed/...) | none (no run at all) | off (wandb unavailable); WB_NOTE says which key is in which state
WB_VERDICT=off
WB_NOTE=""
wb_verdict() {
    local project=$1 var="WBT_$1" key st label total=0 finished=0 existing=0 running=0
    WB_VERDICT=off
    WB_NOTE=""
    wb_load "$project" || return 0
    while IFS= read -r key; do
        [ -n "$key" ] || continue
        total=$((total + 1))
        st=$(printf '%s\n' "${!var}" | awk -F'\t' -v k="$key" '$1 == k { print $2; exit }')
        if [ "$st" = "finished" ]; then
            finished=$((finished + 1))
            continue
        fi
        label=""
        case "$key" in *'|'*) label="${key#*|}"; label="${label%%|*}=" ;; esac # eval key: the xai method
        WB_NOTE="${WB_NOTE:+$WB_NOTE, }$label${st:-no run}"
        if [ -n "$st" ]; then
            existing=$((existing + 1))
        fi
        if [ "$st" = "running" ]; then
            running=$((running + 1))
        fi
    done <<< "$2"
    if [ "$total" -gt 0 ] && [ "$finished" -eq "$total" ]; then
        WB_VERDICT=done
    elif [ "$running" -gt 0 ]; then
        WB_VERDICT=running
        WB_NOTE="run(s) still running ($WB_NOTE)"
    elif [ "$finished" -eq 0 ] && [ "$existing" -eq 0 ]; then
        WB_VERDICT=none
    else
        WB_VERDICT=partial
        WB_NOTE="run(s) not finished ($WB_NOTE)"
    fi
}

# submit <job-name> <script> [args...]: skips what is queued/finished and stops at MAX_SLURM.
# Optional env for one call: WB_PROJECT + WB_KEYS (wandb runs of this job), EXPECT_EVALS (XAI evaluations in its log),
# SUBMIT_MODE (the job's SEED_MODE instead of $SEED_MODE), XAI_ONLY (passed to the job: finetune_retfound_<PUB>_eval.sh
# then runs only that XAI method).
submit() {
    local name=$1
    shift
    if [ "$LIMIT_HIT" = "1" ]; then
        LEFT=$((LEFT + 1))
        return
    fi
    local queued
    queued=$(queued_now)
    if in_list "$queued" "$name"; then
        echo "[skip] already queued/running: $name" >&2
        SKIP_QUEUED=$((SKIP_QUEUED + 1))
        return
    fi
    local state resume_msg="" no_wandb=""
    state=$(job_state "$name")
    LAST_EVAL_NOTE=""
    WB_VERDICT=off
    if [ -n "${WB_PROJECT:-}" ]; then
        wb_verdict "$WB_PROJECT" "$WB_KEYS"
    fi
    if [ "$WB_VERDICT" = "done" ] && [ "$RERUN_DONE" != "1" ]; then
        echo "[skip] already done (wandb: finished): $name" >&2
        SKIP_DONE=$((SKIP_DONE + 1))
        return
    fi
    if [ "$WB_VERDICT" = "running" ]; then
        echo "[skip] already running (wandb: $WB_NOTE): $name" >&2
        SKIP_QUEUED=$((SKIP_QUEUED + 1))
        return
    fi
    if [ "$WB_VERDICT" = "partial" ]; then
        # wandb is what gets aggregated: a run that crashed/failed there must be redone whatever SLURM says
        resume_msg="[resume] $name: wandb $WB_NOTE"
        if [ "$state" != "none" ]; then
            resume_msg="$resume_msg, SLURM job $state"
        fi
        resume_msg="$resume_msg -> resubmitting"
    else
        if [ "$WB_VERDICT" = "none" ]; then
            no_wandb=" [warning: no wandb run found, so aggregate_multiseed.py will not see it]"
        fi
        if [ "$state" = "completed" ] && [ "$RERUN_DONE" != "1" ]; then
            if [ "${EXPECT_EVALS:-0}" -eq 0 ] || evals_finished "$name" "$EXPECT_EVALS"; then
                echo "[skip] already done${LAST_EVAL_NOTE:+ ($LAST_EVAL_NOTE)}${no_wandb}: $name" >&2
                SKIP_DONE=$((SKIP_DONE + 1))
                return
            fi
            resume_msg="[resume] $name: job COMPLETED but $LAST_EVAL_NOTE -> resubmitting"
        elif [ "$state" != "none" ] && [ "$state" != "completed" ]; then
            resume_msg="[resume] $name: last attempt $state -> resubmitting"
        fi
    fi
    if [ "$MAX_SLURM" -gt 0 ]; then
        local count
        count=$(printf '%s\n' "$queued" | grep -c .)
        if [ "$DRY_RUN" = "1" ]; then
            # nothing was really submitted: count what this dry run would have added (MS_DRY_BASE: what earlier calls of
            # the same dry run added, e.g. the earlier seeds of multiseed_sail_resolution.sh)
            count=$((count + SUBMITTED + ${MS_DRY_BASE:-0}))
        fi
        if [ "$count" -ge "$MAX_SLURM" ]; then
            echo "[limit] $count jobs in the queue >= MAX_SLURM=$MAX_SLURM: stopping here (rerun later; finished jobs are skipped)" >&2
            LIMIT_HIT=1
            LEFT=$((LEFT + 1))
            return
        fi
    fi
    if [ -n "$resume_msg" ]; then
        echo "$resume_msg" >&2
    fi
    local job_mode=${SUBMIT_MODE:-$SEED_MODE} xai_only=${XAI_ONLY:-}
    echo "SEED=$JOB_SEED SEED_MODE=$job_mode ${xai_only:+XAI_ONLY=$xai_only }${JOB_TAGS:+WANDB_TAGS=$JOB_TAGS }sbatch --job-name=$name $*"
    if [ "$DRY_RUN" != "1" ]; then
        # a refused job (e.g. the QOS per-user submit limit) must not be counted as submitted: stop, so a rerun picks it up
        if ! (
            export SEED="$JOB_SEED" SEED_MODE="$job_mode" XAI_ONLY="$xai_only"
            if [ -n "$JOB_TAGS" ]; then export WANDB_TAGS="$JOB_TAGS"; fi
            sbatch --job-name="$name" "$@"
        ); then
            echo "[error] sbatch refused $name (submit limit?): stopping here, nothing after it was submitted (rerun later)" >&2
            LIMIT_HIT=1
            SBATCH_FAILED=1
            LEFT=$((LEFT + 1))
            return
        fi
    fi
    if [ -n "$resume_msg" ]; then
        RESUMED=$((RESUMED + 1))
    fi
    SUBMITTED=$((SUBMITTED + 1))
}
want() { [ "$ONLY" = "all" ] || [ "$ONLY" = "$1" ]; }
have_ckpt() {
    if [ "$CHECK_CKPT" = "0" ] || [ -f "$1" ]; then
        return 0
    fi
    echo "[skip] no checkpoint yet: $1" >&2
    SKIPPED=$((SKIPPED + 1))
    return 1
}
# Succeeds only when the training behind a checkpoint has really finished. checkpoint-best.pth exists after the first
# improving epoch, so it also exists for a training that was cancelled or failed half way: never evaluate that one.
#   queued/running            -> wait
#   a COMPLETED job record    -> finished
#   only failed/cancelled/... -> not finished (rerun the train stage; training restarts from epoch 0, it only keeps checkpoint-best)
#   no job record at all      -> a run made before these job names existed: finished if log.txt reached the last epoch
train_finished() { # <train job name> <run dir> <epochs> <wandb project> <wandb run name>
    local state last
    if [ "$CHECK_CKPT" = "0" ]; then
        return 0
    fi
    if in_list "$(queued_now)" "$1"; then
        echo "[skip] training still queued/running: $1" >&2
        SKIPPED=$((SKIPPED + 1))
        return 1
    fi
    wb_verdict "$4" "$5"
    case "$WB_VERDICT" in
        done) return 0 ;;
        running)
            echo "[skip] training still running: wandb $WB_NOTE for $1" >&2
            SKIPPED=$((SKIPPED + 1))
            return 1
            ;;
        partial)
            echo "[skip] training not finished: wandb $WB_NOTE for $1 (rerun the train stage)" >&2
            SKIPPED=$((SKIPPED + 1))
            return 1
            ;;
    esac
    state=$(job_state "$1")
    case "$state" in
        completed) return 0 ;;
        none)
            last=$(tail -n 1 "$2/log.txt" 2>/dev/null | sed -n 's/.*"epoch": \([0-9][0-9]*\).*/\1/p')
            if [ "$last" = "$(($3 - 1))" ]; then
                return 0
            fi
            if [ -n "$last" ]; then
                echo "[skip] training not finished: no job record for $1 and log.txt stops at epoch $last of $3" >&2
            else
                echo "[skip] training not finished: no job record for $1 and no log.txt in $2" >&2
            fi
            ;;
        *) echo "[skip] training not finished: last attempt of $1 was $state (rerun the train stage)" >&2 ;;
    esac
    SKIPPED=$((SKIPPED + 1))
    return 1
}

train_stage() {
    local B MODEL FT SIZE
    for D in $DATASETS; do
        if want all; then
            for B in "${BASELINES[@]}"; do
                read -r MODEL FT SIZE <<< "$B"
                WB_PROJECT=$WB_P_TRAIN WB_KEYS="$(base_run $D $FT)/" \
                    submit "ms-$TAG-tr-base-$D-$MODEL" finetune_retfound_UFbenchmark_irb2024v5_full2.sh $D $MODEL $FT \
                    5e-4 2 0.05 default OCT 0
            done
            WB_PROJECT=$WB_P_SMP WB_KEYS="$(smp_run $D)${RUN_SUFFIX}/" \
                submit "ms-$TAG-tr-sail-$D" finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh $D SMP $SEG_CKPT 5e-4 2 1e-4 default OCT 0 \
                $SMP_MODE $SMP_FUSE $SMP_ALPHA $SMP_SIZE_MATCH $SMP_FUSION_DIM $SMP_ALIGN $SMP_ENC_IDX $SMP_DEC_IDX \
                $SMP_CLASSIFIER $SMP_ALPHA_TYPE $SMP_ADD1 $SMP_ADD2
        fi
        if want sail-enc; then
            WB_PROJECT=$WB_P_SMP WB_KEYS="$(enc_run $D)${RUN_SUFFIX}/" \
                submit "ms-$TAG-tr-enc-$D" finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh $D SMP $SEG_CKPT 5e-4 2 1e-4 default OCT 0 \
                $SAIL_ENC_MODE $SAIL_ENC_FUSE $SAIL_ENC_ALPHA $SAIL_ENC_SIZE_MATCH $SAIL_ENC_FUSION_DIM $SAIL_ENC_ALIGN \
                $SAIL_ENC_ENC_IDX $SAIL_ENC_DEC_IDX $SAIL_ENC_CLASSIFIER $SAIL_ENC_ALPHA_TYPE $SAIL_ENC_ADD1 $SAIL_ENC_ADD2
        fi
    done
    want all || return 0
    # public data (OCTDL_STUDIES / CELLDATA_STUDIES): the 4 baselines per study; wandb (finished run of the same name) skips
    # what is already trained, also runs made by hand before these job names existed
    for PUB in OCTDL Celldata; do
        for D in $(pub_studies $PUB); do
            for B in "${BASELINES[@]}"; do
                read -r MODEL FT SIZE <<< "$B"
                WB_PROJECT=$WB_P_TRAIN WB_KEYS="$(pub_run $PUB $D $FT)/" \
                    submit "ms-$PUB_TAG-tr-$PUB-$D-$MODEL" finetune_retfound_$PUB.sh $D $MODEL $FT 5e-4 2 0.05 default OCT 0
            done
        done
    done
    for D in $OCTDL_STUDIES; do
        # OCTDL SAIL (fuse), also for the lesion stage: the SMP row of run_xai_layermap_multirun_octdl_testset.sh
        WB_PROJECT=$WB_P_SMP WB_KEYS="$(pub_smp_run $D)/" \
            submit "ms-$PUB_TAG-tr-OCTDL-$D-sail" finetune_retfound_OCTDL_smp.sh $D SMP $SEG_CKPT $PUB_SMP_LR 2 1e-4 default OCT 0 \
            $SMP_MODE $SMP_FUSE $SMP_ALPHA $SMP_SIZE_MATCH $SMP_FUSION_DIM $SMP_ALIGN $SMP_ENC_IDX $SMP_DEC_IDX \
            $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2
    done
}

eval_stage() {
    local B MODEL FT SIZE RESUME_PATH
    for D in $DATASETS; do
        if want all; then
            for B in "${BASELINES[@]}"; do
                read -r MODEL FT SIZE <<< "$B"
                BASE_DIR="$MODEL_DIR/$(base_run $D $FT)"
                train_finished "ms-$TAG-tr-base-$D-$MODEL" "$BASE_DIR" $BASELINE_EPOCHS $WB_P_TRAIN "$(base_run $D $FT)/" || continue
                have_ckpt "$BASE_DIR/checkpoint-best.pth" || continue
                WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$BASE_DIR/checkpoint-best.pth" "$EVAL_FULL_XAI" "$(uf_csv $D)")" EXPECT_EVALS=$(count_words $EVAL_FULL_XAI) \
                    submit "ms-$TAG-ev-base-$D-$MODEL" baseline_multirun_XAI_eval_full.sh finetune_retfound_UFbenchmark_v5_eval_full2.sh $D 2 $MODEL $FT $SIZE
            done
            # original-run SMP dir: the eval driver appends the seed suffix to RESUME itself
            SMP_DIR="$MODEL_DIR/$(smp_run $D)"
            if train_finished "ms-$TAG-tr-sail-$D" "${SMP_DIR}${RUN_SUFFIX}" $SMP_EPOCHS $WB_P_SMP "$(smp_run $D)${RUN_SUFFIX}/" \
                    && have_ckpt "${SMP_DIR}${RUN_SUFFIX}/checkpoint-best.pth"; then
                WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "${SMP_DIR}${RUN_SUFFIX}/checkpoint-best.pth" "$EVAL_SMP_XAI" "$(uf_csv $D)")" EXPECT_EVALS=$(count_words $EVAL_SMP_XAI) \
                    submit "ms-$TAG-ev-sail-$D" baseline_multirun_XAI_eval_smp.sh finetune_retfound_UFbenchmark_v5_eval_smp_full.sh $D 2 SMP $SEG_CKPT \
                    "$SMP_DIR/checkpoint-best.pth" 512 $SMP_MODE $SMP_FUSE $SMP_ALPHA $SMP_SIZE_MATCH $SMP_FUSION_DIM $SMP_ALIGN \
                    $SMP_ENC_IDX $SMP_DEC_IDX $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2
            fi
        fi
        want sail-enc || continue
        # like KDD_rise_enceval.sh: the eval script is submitted directly (one job per XAI method), so RESUME carries the seed suffix here
        ENC_DIR="$MODEL_DIR/$(enc_run $D)"
        RESUME_PATH="${ENC_DIR}${RUN_SUFFIX}/checkpoint-best.pth"
        train_finished "ms-$TAG-tr-enc-$D" "${ENC_DIR}${RUN_SUFFIX}" $SMP_EPOCHS $WB_P_SMP "$(enc_run $D)${RUN_SUFFIX}/" || continue
        have_ckpt "$RESUME_PATH" || continue
        for X in $SAIL_ENC_XAI; do
            WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$RESUME_PATH" "$X" "$(uf_csv $D)")" EXPECT_EVALS=1 \
                submit "ms-$TAG-ev-enc-$D-$X" finetune_retfound_UFbenchmark_v5_eval_smp_full.sh $D SMP $SEG_CKPT \
                "$RESUME_PATH" 2 512 $X $SAIL_ENC_STEP_PIXELS $THICKNESS_DIR \
                $SAIL_ENC_MODE $SAIL_ENC_FUSE $SAIL_ENC_ALPHA $SAIL_ENC_SIZE_MATCH $SAIL_ENC_FUSION_DIM $SAIL_ENC_ALIGN \
                $SAIL_ENC_ENC_IDX $SAIL_ENC_DEC_IDX $SAIL_ENC_TARGET $SAIL_ENC_SELECT $SAIL_ENC_CLASSIFIER $SAIL_ENC_ADD1 $SAIL_ENC_ADD2
        done
    done
}

# UF -> public transfer (KDD_UF_transfer_public_baselines.sh / _smp.sh): the UF checkpoints of this seed, XAI-evaluated
# on each same-disease public split. One job per (checkpoint, target); the eval script runs EVAL_PUB_XAI inline.
transfer_stage() {
    local B MODEL FT SIZE T PUB STUDY TARGETS CKPT
    for D in $DATASETS; do
        TARGETS=$(xfer_targets $D)
        if [ -z "$TARGETS" ]; then
            echo "[transfer] $D: no public dataset of the same disease, nothing to transfer to" >&2
            continue
        fi
        if want all; then
            for B in "${BASELINES[@]}"; do
                read -r MODEL FT SIZE <<< "$B"
                BASE_DIR="$MODEL_DIR/$(base_run $D $FT)"
                CKPT="$BASE_DIR/checkpoint-best.pth"
                train_finished "ms-$TAG-tr-base-$D-$MODEL" "$BASE_DIR" $BASELINE_EPOCHS $WB_P_TRAIN "$(base_run $D $FT)/" || continue
                have_ckpt "$CKPT" || continue
                for T in $TARGETS; do
                    PUB=${T%%:*}
                    STUDY=${T#*:}
                    WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$CKPT" "$EVAL_PUB_XAI" "$(pub_csv $PUB $STUDY)")" EXPECT_EVALS=$(count_words $EVAL_PUB_XAI) \
                        submit "ms-$TAG-xf-base-$D-$PUB-$MODEL" finetune_retfound_${PUB}_eval.sh $STUDY $MODEL $FT "$CKPT" 2 $SIZE \
                        hirescam $SIZE "$(pub_mask_dir $PUB)" enc weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 encoder -1 conv \
                        --no_save_heatmaps
                done
            done
            SMP_DIR="$MODEL_DIR/$(smp_run $D)${RUN_SUFFIX}"
            CKPT="$SMP_DIR/checkpoint-best.pth"
            if train_finished "ms-$TAG-tr-sail-$D" "$SMP_DIR" $SMP_EPOCHS $WB_P_SMP "$(smp_run $D)${RUN_SUFFIX}/" \
                    && have_ckpt "$CKPT"; then
                for T in $TARGETS; do
                    PUB=${T%%:*}
                    STUDY=${T#*:}
                    WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$CKPT" "$EVAL_PUB_XAI" "$(pub_csv $PUB $STUDY)")" EXPECT_EVALS=$(count_words $EVAL_PUB_XAI) \
                        submit "ms-$TAG-xf-sail-$D-$PUB" finetune_retfound_${PUB}_eval.sh $STUDY SMP $SEG_CKPT "$CKPT" 2 512 \
                        hirescam $SMP_STEP_PIXELS "$(pub_mask_dir $PUB)" $SMP_MODE $SMP_FUSE $SMP_ALPHA $SMP_SIZE_MATCH \
                        $SMP_FUSION_DIM $SMP_ALIGN $SMP_ENC_IDX $SMP_DEC_IDX $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER \
                        $SMP_ADD1 $SMP_ADD2 "--smp_alpha_type $SMP_ALPHA_TYPE --no_save_heatmaps"
                done
            fi
        fi
        want sail-enc || continue
        ENC_DIR="$MODEL_DIR/$(enc_run $D)${RUN_SUFFIX}"
        CKPT="$ENC_DIR/checkpoint-best.pth"
        train_finished "ms-$TAG-tr-enc-$D" "$ENC_DIR" $SMP_EPOCHS $WB_P_SMP "$(enc_run $D)${RUN_SUFFIX}/" || continue
        have_ckpt "$CKPT" || continue
        for T in $TARGETS; do
            PUB=${T%%:*}
            STUDY=${T#*:}
            WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$CKPT" "$EVAL_PUB_XAI" "$(pub_csv $PUB $STUDY)")" EXPECT_EVALS=$(count_words $EVAL_PUB_XAI) \
                submit "ms-$TAG-xf-enc-$D-$PUB" finetune_retfound_${PUB}_eval.sh $STUDY SMP $SEG_CKPT "$CKPT" 2 512 \
                hirescam $SAIL_ENC_STEP_PIXELS "$(pub_mask_dir $PUB)" $SAIL_ENC_MODE $SAIL_ENC_FUSE $SAIL_ENC_ALPHA \
                $SAIL_ENC_SIZE_MATCH $SAIL_ENC_FUSION_DIM $SAIL_ENC_ALIGN $SAIL_ENC_ENC_IDX $SAIL_ENC_DEC_IDX $SAIL_ENC_TARGET \
                $SAIL_ENC_SELECT $SAIL_ENC_CLASSIFIER $SAIL_ENC_ADD1 $SAIL_ENC_ADD2 --no_save_heatmaps
        done
    done
}

# lesion alignment (run_xai_layermap_multirun_octdl_testset.sh): layer maps of the OCTDL-trained models of this seed
# (4 baselines + SAIL fuse) on the full OCTDL test split, one job per model
lesion_stage() {
    local B MODEL FT SIZE RUN DIR LABEL
    want all || return 0
    for D in $LESION_STUDIES; do
        LABEL="OCTDL_${D%_all}$PUB_SUFFIX" # OCTDL_DME-seed<k>: --task, so the heatmaps and <task>_results.csv of each seed stay apart
        for B in "${BASELINES[@]}"; do
            read -r MODEL FT SIZE <<< "$B"
            RUN=$(pub_run OCTDL $D $FT)
            DIR="$PUB_MODEL_DIR/$RUN"
            train_finished "ms-$PUB_TAG-tr-OCTDL-$D-$MODEL" "$DIR" $OCTDL_EPOCHS $WB_P_TRAIN "$RUN/" || continue
            have_ckpt "$DIR/checkpoint-best.pth" || continue
            submit "ms-$PUB_TAG-la-OCTDL-$D-$MODEL" run_xai_layermap_bs_octdl_testset.sh "$LABEL" $D $MODEL $FT \
                "$DIR/checkpoint-best.pth" $SIZE dec weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 encoder -1 conv
        done
        RUN=$(pub_smp_run $D)
        DIR="$MODEL_DIR/$RUN"
        train_finished "ms-$PUB_TAG-tr-OCTDL-$D-sail" "$DIR" $PUB_SMP_EPOCHS $WB_P_SMP "$RUN/" || continue
        have_ckpt "$DIR/checkpoint-best.pth" || continue
        submit "ms-$PUB_TAG-la-OCTDL-$D-sail" run_xai_layermap_bs_octdl_testset.sh "$LABEL" $D SMP $SEG_CKPT \
            "$DIR/checkpoint-best.pth" 512 $SMP_MODE $SMP_FUSE $SMP_ALPHA $SMP_SIZE_MATCH $SMP_FUSION_DIM $SMP_ALIGN \
            $SMP_ENC_IDX $SMP_DEC_IDX $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2
    done
}

# transfer lesion alignment: the lesion stage's layer maps, but of the UF models of this seed (4 baselines + SAIL fuse,
# as the transfer stage) applied to the full OCTDL test split of their same-disease study (xfer_targets), for the OCTDL
# studies in LESION_STUDIES. --task OCTDL_<study>-xfUF<UF seed suffix>, so the maps never mix with the lesion stage's
# OCTDL-trained ones (OCTDL_<study>[-seed<k>]) in the shared output dir.
lesion_xf_stage() {
    local B MODEL FT SIZE T STUDY LABEL CKPT
    want all || return 0
    for D in $DATASETS; do
        for T in $(xfer_targets $D); do
            [ "${T%%:*}" = "OCTDL" ] || continue
            STUDY=${T#*:}
            case " $LESION_STUDIES " in *" $STUDY "*) ;; *) continue ;; esac
            LABEL="OCTDL_${STUDY%_all}-xfUF${RUN_SUFFIX}"
            for B in "${BASELINES[@]}"; do
                read -r MODEL FT SIZE <<< "$B"
                BASE_DIR="$MODEL_DIR/$(base_run $D $FT)"
                CKPT="$BASE_DIR/checkpoint-best.pth"
                train_finished "ms-$TAG-tr-base-$D-$MODEL" "$BASE_DIR" $BASELINE_EPOCHS $WB_P_TRAIN "$(base_run $D $FT)/" || continue
                have_ckpt "$CKPT" || continue
                submit "ms-$TAG-lx-base-$D-OCTDL-$MODEL" run_xai_layermap_bs_octdl_testset.sh "$LABEL" $STUDY $MODEL $FT \
                    "$CKPT" $SIZE dec weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 encoder -1 conv
            done
            SMP_DIR="$MODEL_DIR/$(smp_run $D)${RUN_SUFFIX}"
            CKPT="$SMP_DIR/checkpoint-best.pth"
            train_finished "ms-$TAG-tr-sail-$D" "$SMP_DIR" $SMP_EPOCHS $WB_P_SMP "$(smp_run $D)${RUN_SUFFIX}/" || continue
            have_ckpt "$CKPT" || continue
            submit "ms-$TAG-lx-sail-$D-OCTDL" run_xai_layermap_bs_octdl_testset.sh "$LABEL" $STUDY SMP $SEG_CKPT \
                "$CKPT" 512 $SMP_MODE $SMP_FUSE $SMP_ALPHA $SMP_SIZE_MATCH $SMP_FUSION_DIM $SMP_ALIGN \
                $SMP_ENC_IDX $SMP_DEC_IDX $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2
        done
    done
}

# --- sail-res: SAIL fusion-resolution ablation (ONLY=sail-res) -------------------------------------------------------
# The SAIL jobs above with enc_idx / dec_idx / size_match of each RES_VARIANTS entry; job names carry -res-<tag>-.
res_pub_studies() { case "$1" in OCTDL) echo "$RES_OCTDL_STUDIES" ;; Celldata) echo "$RES_CELLDATA_STUDIES" ;; esac; }

res_train_stage() {
    local D V VTAG VENC VDEC VSIZE PUB STUDY
    for D in $DATASETS; do
        for V in $RES_VARIANTS; do
            IFS=: read -r VTAG VENC VDEC VSIZE <<< "$V"
            WB_PROJECT=$WB_P_SMP WB_KEYS="$(smp_run_v $D $VENC $VDEC $VSIZE)${RUN_SUFFIX}/" \
                submit "ms-$TAG-tr-res-$VTAG-$D" finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh $D SMP $SEG_CKPT 5e-4 2 1e-4 default OCT 0 \
                $SMP_MODE $SMP_FUSE $SMP_ALPHA $VSIZE $SMP_FUSION_DIM $SMP_ALIGN $VENC $VDEC \
                $SMP_CLASSIFIER $SMP_ALPHA_TYPE $SMP_ADD1 $SMP_ADD2
        done
    done
    for PUB in OCTDL Celldata; do # the public SMP scripts vary only the training seed (SEED_MODE=train inside)
        for STUDY in $(res_pub_studies $PUB); do
            for V in $RES_VARIANTS; do
                IFS=: read -r VTAG VENC VDEC VSIZE <<< "$V"
                WB_PROJECT=$WB_P_SMP WB_KEYS="$(pub_smp_run_v $PUB $STUDY $VENC $VDEC $VSIZE)/" \
                    submit "ms-$PUB_TAG-tr-res-$VTAG-$PUB-$STUDY" finetune_retfound_${PUB}_smp.sh $STUDY SMP $SEG_CKPT $PUB_SMP_LR 2 1e-4 default OCT 0 \
                    $SMP_MODE $SMP_FUSE $SMP_ALPHA $VSIZE $SMP_FUSION_DIM $SMP_ALIGN $VENC $VDEC \
                    $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2
            done
        done
    done
}

res_eval_stage() {
    local D V VTAG VENC VDEC VSIZE PUB STUDY RUN CKPT X
    for D in $DATASETS; do
        for V in $RES_VARIANTS; do
            IFS=: read -r VTAG VENC VDEC VSIZE <<< "$V"
            RUN=$(smp_run_v $D $VENC $VDEC $VSIZE)${RUN_SUFFIX}
            CKPT="$MODEL_DIR/$RUN/checkpoint-best.pth"
            train_finished "ms-$TAG-tr-res-$VTAG-$D" "$MODEL_DIR/$RUN" $SMP_EPOCHS $WB_P_SMP "$RUN/" || continue
            have_ckpt "$CKPT" || continue
            # one Slurm job per XAI method (rise takes much longer): the eval script directly, as the sail-enc eval
            for X in $RES_XAI; do
                WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$CKPT" "$X" "$(uf_csv $D)")" EXPECT_EVALS=1 \
                    submit "ms-$TAG-ev-res-$VTAG-$D-$X" finetune_retfound_UFbenchmark_v5_eval_smp_full.sh $D SMP $SEG_CKPT \
                    "$CKPT" 2 512 $X $SMP_STEP_PIXELS $THICKNESS_DIR $SMP_MODE $SMP_FUSE $SMP_ALPHA $VSIZE $SMP_FUSION_DIM $SMP_ALIGN \
                    $VENC $VDEC $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2
            done
        done
    done
    # in-domain public eval, one job per XAI method (XAI_ONLY); the job varies the training seed as its training did
    # (SEED_MODE=train), so main_XAI_evaluation.py names it after that seed
    for PUB in OCTDL Celldata; do
        for STUDY in $(res_pub_studies $PUB); do
            for V in $RES_VARIANTS; do
                IFS=: read -r VTAG VENC VDEC VSIZE <<< "$V"
                RUN=$(pub_smp_run_v $PUB $STUDY $VENC $VDEC $VSIZE)
                CKPT="$MODEL_DIR/$RUN/checkpoint-best.pth"
                train_finished "ms-$PUB_TAG-tr-res-$VTAG-$PUB-$STUDY" "$MODEL_DIR/$RUN" $(pub_smp_epochs $PUB) $WB_P_SMP "$RUN/" || continue
                have_ckpt "$CKPT" || continue
                for X in $RES_XAI; do
                    XAI_ONLY=$X SUBMIT_MODE=train WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$CKPT" "$X" "$(pub_csv $PUB $STUDY)")" EXPECT_EVALS=1 \
                        submit "ms-$PUB_TAG-ev-res-$VTAG-$PUB-$STUDY-$X" finetune_retfound_${PUB}_eval.sh $STUDY SMP $SEG_CKPT "$CKPT" 2 512 \
                        $X $SMP_STEP_PIXELS "$(pub_mask_dir $PUB)" $SMP_MODE $SMP_FUSE $SMP_ALPHA $VSIZE $SMP_FUSION_DIM $SMP_ALIGN \
                        $VENC $VDEC $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2 "--smp_alpha_type $SMP_ALPHA_TYPE"
                done
            done
        done
    done
}

res_transfer_stage() { # as the SAIL transfer: --no_save_heatmaps, so it never shares a heatmap cache with an in-domain eval
    local D V VTAG VENC VDEC VSIZE T PUB STUDY TARGETS RUN CKPT X
    for D in $DATASETS; do
        TARGETS=$(xfer_targets $D)
        if [ -z "$TARGETS" ]; then
            echo "[transfer] $D: no public dataset of the same disease, nothing to transfer to" >&2
            continue
        fi
        for V in $RES_VARIANTS; do
            IFS=: read -r VTAG VENC VDEC VSIZE <<< "$V"
            RUN=$(smp_run_v $D $VENC $VDEC $VSIZE)${RUN_SUFFIX}
            CKPT="$MODEL_DIR/$RUN/checkpoint-best.pth"
            train_finished "ms-$TAG-tr-res-$VTAG-$D" "$MODEL_DIR/$RUN" $SMP_EPOCHS $WB_P_SMP "$RUN/" || continue
            have_ckpt "$CKPT" || continue
            for T in $TARGETS; do
                PUB=${T%%:*}
                STUDY=${T#*:}
                for X in $RES_XAI; do # one Slurm job per XAI method (XAI_ONLY)
                    XAI_ONLY=$X WB_PROJECT=$WB_P_EVAL WB_KEYS="$(eval_keys "$CKPT" "$X" "$(pub_csv $PUB $STUDY)")" EXPECT_EVALS=1 \
                        submit "ms-$TAG-xf-res-$VTAG-$D-$PUB-$X" finetune_retfound_${PUB}_eval.sh $STUDY SMP $SEG_CKPT "$CKPT" 2 512 \
                        $X $SMP_STEP_PIXELS "$(pub_mask_dir $PUB)" $SMP_MODE $SMP_FUSE $SMP_ALPHA $VSIZE \
                        $SMP_FUSION_DIM $SMP_ALIGN $VENC $VDEC $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER \
                        $SMP_ADD1 $SMP_ADD2 "--smp_alpha_type $SMP_ALPHA_TYPE --no_save_heatmaps"
                done
            done
        done
    done
}

res_lesion_stage() { # layer maps of the OCTDL-trained variants on the full OCTDL test split, as the SAIL lesion stage
    local D V VTAG VENC VDEC VSIZE RUN CKPT LABEL
    for D in $LESION_STUDIES; do
        for V in $RES_VARIANTS; do
            IFS=: read -r VTAG VENC VDEC VSIZE <<< "$V"
            LABEL="OCTDL_${D%_all}-res-$VTAG$PUB_SUFFIX" # --task: one output dir / results csv per variant and seed
            RUN=$(pub_smp_run_v OCTDL $D $VENC $VDEC $VSIZE)
            CKPT="$MODEL_DIR/$RUN/checkpoint-best.pth"
            train_finished "ms-$PUB_TAG-tr-res-$VTAG-OCTDL-$D" "$MODEL_DIR/$RUN" $PUB_SMP_EPOCHS $WB_P_SMP "$RUN/" || continue
            have_ckpt "$CKPT" || continue
            submit "ms-$PUB_TAG-la-res-$VTAG-OCTDL-$D" run_xai_layermap_bs_octdl_testset.sh "$LABEL" $D SMP $SEG_CKPT \
                "$CKPT" 512 $SMP_MODE $SMP_FUSE $SMP_ALPHA $VSIZE $SMP_FUSION_DIM $SMP_ALIGN \
                $VENC $VDEC $SMP_TARGET $SMP_SELECT $SMP_CLASSIFIER $SMP_ADD1 $SMP_ADD2
        done
    done
}

if [ "$ONLY" = "sail-res" ]; then
    case "$STAGE" in
        train|eval|transfer|lesion) res_${STAGE}_stage ;;
        *) echo "unknown stage '$STAGE' (train|eval|transfer|lesion)" >&2; exit 1 ;;
    esac
else
case "$STAGE" in
    train) train_stage ;;
    eval) eval_stage ;;
    transfer) transfer_stage ;;
    lesion) lesion_stage ;;
    lesion-xf) lesion_xf_stage ;;
    *) echo "unknown stage '$STAGE' (train|eval|transfer|lesion|lesion-xf)" >&2; exit 1 ;;
esac
fi
SUMMARY="$SUBMITTED submitted$([ "$DRY_RUN" = "1" ] && echo ' (dry run)') ($RESUMED of them rerun after a failed/cancelled/incomplete attempt), $SKIP_DONE already done, $SKIP_QUEUED already queued/running, $SKIPPED not ready"
if [ "$SBATCH_FAILED" = "1" ]; then
    SUMMARY="$SUMMARY, $LEFT left: sbatch refused a job, rerun to continue"
elif [ "$LIMIT_HIT" = "1" ]; then
    SUMMARY="$SUMMARY, $LEFT left: MAX_SLURM=$MAX_SLURM reached, rerun to continue"
fi
echo "[multiseed_run_all] SEED=$SEED stage=$STAGE: $SUMMARY"
# MS_TALLY=<file>: append this call's counts for a caller looping over seeds (multiseed_sail_resolution.sh)
if [ -n "${MS_TALLY:-}" ]; then
    echo "$SEED $SUBMITTED $RESUMED $SKIP_DONE $SKIP_QUEUED $SKIPPED $LEFT $LIMIT_HIT" >> "$MS_TALLY"
fi
