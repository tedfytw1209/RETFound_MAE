#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# NC_submit_all.sh: submit the NCex revision experiments (E4 sanity, E5 planted cheat, E6 anatomy retention) from the
# login node, chained with afterok. Not a job (no #SBATCH header): run it with bash.
#
#   bash NC_submit_all.sh [check|default|seeds]          (default: default)
#   check    no submission: data CSVs, Stage I, and the reference checkpoints of every model for the original seed and
#            every seed in $SEEDS (plan section 0, A10) -> OK/MISSING lines, exit code = number missing (max 255)
#            (E4's own pre-flight: bash NCex_E4_sanity.sh check)
#   default  original seed:
#              E4  RUN_ID=$E4_RUN_ID bash NCex_E4_sanity.sh            (skipped if sanity.csv exists or an NCex_E4_* job
#                                                                      is queued)
#              E5  per "$E5_RUN_IDS" (id:region): make_data -> train x5 -> eval x5 -> merge
#              E6  train: SAIL frozen + SAIL segloss<λ> for λ in $LAMBDAS + <baseline> frozen x4
#                  metrics on val AND test: stage1, every model's full, every trained variant
#                  xai (test): every trained variant x $XAI_METHODS
#                  merge (afterok all metrics) -> select (λ* -> selected_lambda.txt)
#   seeds    E6 only (EXPS is ignored), per SEED in $SEEDS (SEED_MODE as multiseed_env.sh, default split):
#              train SAIL frozen + SAIL segloss<λ*> + <baseline> frozen x4; metrics (test) incl. stage1 and full; xai
#            then merge -> aggregate (anatomy_multiseed.csv). λ* = $E6_LAMBDA, else <E6 dir>/selected_lambda.txt
#
# env: EXPS="E4 E5 E6"  E4_RUN_ID=E4_v1  E5_RUN_IDS="E5_v3:retina E5_v3_bg:background"  E6_RUN_ID=E6_v1
#      DATASET=DME_binary_all_split  LAMBDAS="0.1 0.3 1 3 10"  SEEDS="1952 5235 8234 8386"  SEED_MODE=split
#      XAI_METHODS="hirescam" (empty: no xai jobs)  E6_LAMBDA=<λ> (seeds; overrides selected_lambda.txt)
#      DRY_RUN=1 (print the sbatch lines, submit nothing)  RERUN_DONE=1 (resubmit finished jobs)
#      MAX_SLURM=N (0 = no limit, the default; as multiseed_run_all.sh): never let your queue (squeue, pending +
#                  running, every job of yours) go above N. At the limit nothing more is submitted and the rest is
#                  counted as left; rerun the same command later to go on (finished and queued jobs are skipped, queued
#                  ids still feed the dependencies). Dependent jobs wait in the queue (pending) and count too. The E4
#                  launcher goes as one block (when the queue is below N) and may pass N by its own jobs.
#      SACCT_DAYS=30   how far back sacct is read for the [resume] notes (a job resubmitted after a FAILED / TIMEOUT /
#                      CANCELLED / OUT_OF_MEMORY attempt, or COMPLETED without its output)
#      RESULTS_ROOT_OVERRIDE, SAIL_EPOCHS, BASE_EPOCHS (NCex_sbatch_common.sh; exported, so the jobs see them too)
# Every argument (ids, dataset, λ, seeds, XAI methods, SEED_MODE) is checked here, before anything is submitted.
#
# Jobs and skipping (nc_submit in NCex_sbatch_common.sh):
#   job names  NCex_E6_<stage>_<model>_<variant>[_<split>|_<xai>]_<tag>_<E6_RUN_ID> with <tag> = RUN_SUFFIX without
#              its '-' (s1952 | seed1952) or orig (SEED unset, or SEED=42 in split mode); NCex_E6_merge_<E6_RUN_ID> ->
#              NCex_E6_select_<E6_RUN_ID> (default), NCex_E6_merge_seeds_<E6_RUN_ID> -> NCex_E6_aggregate_<E6_RUN_ID>
#              (seeds; it also waits for a queued default merge / select, so the two merges never write anatomy.csv
#              at once); NCex_E5_<stage>[_<model>]_<E5 id>. A job queued under its name is not submitted again; its
#              queued id still feeds the dependencies downstream.
#   dead jobs  a job of that name PENDING with reason DependencyNeverSatisfied (an upstream job failed) can never run:
#              it is scancel'ed (DRY_RUN: [dry] scancel <ids>) and submitted again.
#   stale jobs a PENDING job of that name whose upstream job was (re)submitted by this call still waits on the old
#              upstream copy: it is scancel'ed the same way and submitted again. Nothing else (no running job) is cancelled.
#   done-tests train: train_done <ckpt dir><RUN_SUFFIX> <epochs>; metrics: the part CSV exists; merge: the merged CSV
#              is newer than every part; select / aggregate: their output is newer than anatomy.csv; xai: the marker
#              <E6 dir>/xai/done/<model>_<variant>_<dataset><RUN_SUFFIX>_<xai> that NCex_E6_eval.sh touches when the
#              XAI eval exits 0 (the results go to wandb). A job whose upstream job is submitted or queued always
#              runs (its old output would be stale).
#   seed jobs  sbatch --export=ALL,SEED=<k>,SEED_MODE=$SEED_MODE; RUN_SUFFIX for the done-tests comes from a fresh
#              SEED=<k> source ./multiseed_env.sh per seed. Original-seed jobs run with SEED unset.
#   wall time  xai --time=72:00:00; merge / select / aggregate --time=02:00:00 (CLI options override #SBATCH)
#   Metrics / xai of a trained variant depend on its train job; metrics of full / stage1 have no dependency.
#
# Results (RESULTS_ROOT from NCex_sbatch_common.sh):
#   E4  ${RESULTS_ROOT}/NCex/E4/<E4_RUN_ID>/sanity.csv, sanity_summary.csv
#   E5  ${RESULTS_ROOT}/NCex/E5/<E5 id>/shortcut.csv, shortcut_summary.csv, SAIL_vs_baselines.csv
#   E6  ${RESULTS_ROOT}/NCex/E6/<E6_RUN_ID>/anatomy.csv, lambda_grid.csv, selected_lambda.txt (default),
#       anatomy_multiseed.csv (seeds), parts/, checkpoints/, xai/
# ─────────────────────────────────────────────────────────────────────────────
source ./NCex_sbatch_common.sh || exit 1
export DRY_RUN RERUN_DONE RESULTS_ROOT_OVERRIDE SAIL_EPOCHS BASE_EPOCHS
unset SEED RUN_SUFFIX SEED_ARGS   # original-seed jobs must not inherit a SEED from the login shell

MODE=${1:-default}
EXPS=${EXPS:-E4 E5 E6}
E4_RUN_ID=${E4_RUN_ID:-E4_v1}
E5_RUN_IDS=${E5_RUN_IDS:-E5_v3:retina E5_v3_bg:background}
E6_RUN_ID=${E6_RUN_ID:-E6_v1}
DATASET=${DATASET:-DME_binary_all_split}
LAMBDAS=${LAMBDAS:-0.1 0.3 1 3 10}
SEEDS=${SEEDS:-1952 5235 8234 8386}
SEED_MODE=${SEED_MODE:-split}
XAI_METHODS=${XAI_METHODS-hirescam}
MAX_SLURM=${MAX_SLURM:-0}
SACCT_DAYS=${SACCT_DAYS:-30}
E6_DIR=${RESULTS_ROOT}/NCex/E6/${E6_RUN_ID}

usage() { sed -n '6,20p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 1; }
die() { echo "[error] $*" >&2; exit 1; }

# seed_env <seed|''>: RUN_SUFFIX and SPLIT_DIR of that seed from a fresh multiseed_env.sh (a subshell, so nothing
# carries over between seeds); fails on a bad SEED / SEED_MODE
seed_env() {
    local out
    out=$(SEED=$1; source ./multiseed_env.sh >/dev/null && echo "${RUN_SUFFIX}|${SPLIT_DIR}") || return 1
    RUN_SUFFIX=${out%%|*}; SPLIT_DIR=${out#*|}
}

# ── validation (login node, before any submission) ──
[ $# -le 1 ] || usage
case "${MODE}" in check|default|seeds) ;; *) usage ;; esac
for X in ${EXPS}; do nc_in_list "$X" E4 E5 E6 || die "Unknown experiment '$X' in EXPS (E4 E5 E6)"; done
nc_name_ok E4_RUN_ID "${E4_RUN_ID}" && nc_name_ok E6_RUN_ID "${E6_RUN_ID}" && nc_name_ok DATASET "${DATASET}" || exit 1
[[ "${DATASET}" == *binary* ]] || die "DATASET ${DATASET} is not binary (--nb_classes 2 is hardcoded)"
for P in ${E5_RUN_IDS}; do
    nc_name_ok "E5 id" "${P%%:*}" || exit 1
    [[ "$P" == *:* ]] && nc_in_list "${P#*:}" retina background || die "Bad E5_RUN_IDS entry '$P' (<id>:retina|background)"
done
[[ "${MAX_SLURM}" =~ ^[0-9]+$ ]] || die "MAX_SLURM must be a non-negative integer (0 = no limit), got '${MAX_SLURM}'"
[[ "${SACCT_DAYS}" =~ ^[0-9]+$ ]] || die "SACCT_DAYS must be a non-negative integer, got '${SACCT_DAYS}'"
NC_LIMIT=${MAX_SLURM}   # read by nc_submit; a plain shell variable, so E4's launcher (its own bash) is not capped
[ -n "${LAMBDAS// /}" ] || die "LAMBDAS is empty"
for L in ${LAMBDAS}; do
    lambda_ok "$L" || die "Bad λ '$L' in LAMBDAS (> 0, written canonically: 0.3 1 2.5, not .3 0.30 1.0)"
done
[ -z "${E6_LAMBDA}" ] || lambda_ok "${E6_LAMBDA}" || die "Bad E6_LAMBDA '${E6_LAMBDA}' (one λ > 0, written canonically)"
for X in ${XAI_METHODS}; do
    nc_in_list "$X" "${NCEX_XAI_METHODS[@]}" || die "Unknown XAI method '$X' (${NCEX_XAI_METHODS[*]})"
done
for K in ${SEEDS}; do
    [[ "$K" =~ ^[0-9]+$ ]] || die "Bad seed '$K' in SEEDS (digits only)"
    seed_env "$K" || die "SEED=$K SEED_MODE=${SEED_MODE} rejected by multiseed_env.sh"
done
seed_env "" || exit 1   # back to the original seed

# ── submission helpers ──
# every attempt of our NCex jobs, as name|state|jobid (sacct keeps cancelled / failed / timed-out ones too)
SACCT_ROWS=""
if [ "${MODE}" != "check" ] && command -v sacct >/dev/null 2>&1; then
    SACCT_ROWS=$(sacct -u "${USER:-$(whoami)}" -X -n -P -S "now-${SACCT_DAYS}days" --format=JobName,State,JobID 2>/dev/null |
        grep '^NCex_')
elif [ "${MODE}" != "check" ]; then
    echo "[NC_submit_all] sacct not found: the [resume] notes are off" >&2
fi
# job_state <name>: "completed" if any attempt COMPLETED, else the state of its newest attempt (CANCELLED, FAILED,
# OUT_OF_MEMORY, TIMEOUT, NODE_FAIL, ...), else "none" (as multiseed_run_all.sh)
job_state() {
    printf '%s
' "${SACCT_ROWS}" | awk -F'|' -v n="$1" '
        $1 == n { split($2, s, " "); if (s[1] == "COMPLETED") done = 1; if ($3 + 0 >= last) { last = $3 + 0; st = s[1] } }
        END { if (done) print "completed"; else if (st != "") print st; else print "none" }'
}
TALLY=$(mktemp) || exit 1
FRESH=$(mktemp) || exit 1   # ids submitted by this call (submit runs in a subshell, so a file)
trap 'rm -f "${TALLY}" "${FRESH}"' EXIT
# submit <job-name> <done-test> <upstream ids> <sbatch args...>: nc_submit with --dependency=afterok on the non-empty
# upstream ids (dep_flag); with any upstream id the done-test is dropped. Prints the job id: the new one, the queued
# one(s) when a job of that name is already queued, nothing when done. Fails when sbatch fails.
submit() {
    local name=$1 done_test=$2 ups=$3 dep jid log rc cancel="" ids u state
    if grep -qx limit "${TALLY}"; then echo left >> "${TALLY}"; return 0; fi   # MAX_SLURM reached: left for a rerun
    dep=$(dep_flag ${ups})
    shift 3
    [ -n "${dep}" ] && done_test=""
    if command -v squeue >/dev/null 2>&1; then
        # a pending job of this name whose dependency can never be satisfied (an upstream job failed) never runs
        ids=$(squeue -u "${USER:-$(whoami)}" -h -n "${name}" -t PD -o '%i %r' 2>/dev/null |
            awk '$2=="DependencyNeverSatisfied"{print $1}' | tr '\n' ' ')
        ids=${ids% }
        [ -n "${ids}" ] && { cancel="${ids}"; echo "[cancel] ${name}: ${ids} (DependencyNeverSatisfied)" >&2; }
        # a pending job of this name still waits on the old copy of an upstream job resubmitted in this call (e.g. one
        # just cancelled above, whose dependants show reason Dependency for a while): it would never see the new one
        for u in ${ups}; do
            if grep -Fxq -- "$u" "${FRESH}"; then
                ids=$(squeue -u "${USER:-$(whoami)}" -h -n "${name}" -t PD -o %i 2>/dev/null |
                    grep -Fxv -f <(printf '%s\n' ${cancel} '') | tr '\n' ' ')   # not the dead ones again
                ids=${ids% }
                [ -n "${ids}" ] && { cancel="${cancel} ${ids}"; echo "[cancel] ${name}: ${ids} (upstream resubmitted)" >&2; }
                break
            fi
        done
        cancel=$(printf '%s\n' ${cancel} | sort -u | tr '\n' ' '); cancel=${cancel% }
        if [ -n "${cancel}" ]; then
            if [ "${DRY_RUN:-0}" = "1" ]; then
                echo "[dry] scancel ${cancel}" >&2
            else
                scancel ${cancel} || { echo "[error] scancel failed: ${name} (${cancel})" >&2; return 1; }
            fi
        fi
    fi
    log=$(mktemp) || return 1
    local NC_DRY_SUBMITTED
    NC_DRY_SUBMITTED=$(grep -c '^submitted$' "${TALLY}")   # nc_submit's MAX_SLURM count in a dry run
    # DRY_RUN cancels nothing, so nc_submit (in this subshell) must not count the cancelled jobs as queued
    jid=$([ -n "${cancel}" ] && [ "${DRY_RUN:-0}" = "1" ] && squeue() { :; }
          nc_submit "${name}" "${done_test}" ${dep} "$@" 2>"${log}"); rc=$?
    cat "${log}" >&2
    if [ ${rc} -eq 3 ]; then printf 'limit
left
' >> "${TALLY}"; rm -f "${log}"; return 0; fi   # MAX_SLURM reached
    if [ ${rc} -ne 0 ]; then rm -f "${log}"; return 1; fi
    if [ -n "${jid}" ]; then
        echo submitted >> "${TALLY}"
        echo "${jid}" >> "${FRESH}"
        state=$(job_state "${name}")
        if [ "${state}" = "completed" ] && [ -z "${dep}" ] && [ "${RERUN_DONE:-0}" != "1" ]; then
            echo "[resume] ${name}: an earlier job COMPLETED but its output is missing -> resubmitted" >&2; echo resumed >> "${TALLY}"
        elif [ "${state}" != "completed" ] && [ "${state}" != "none" ]; then
            echo "[resume] ${name}: last attempt ${state} -> resubmitted" >&2; echo resumed >> "${TALLY}"
        fi
    elif grep -q '^\[skip\] queued' "${log}"; then
        echo queued >> "${TALLY}"
        jid=$(squeue -u "${USER:-$(whoami)}" -h -n "${name}" -o %i 2>/dev/null | tr '\n' ' ')
    else
        echo done >> "${TALLY}"
    fi
    rm -f "${log}"
    echo "${jid}"
}
q() { printf %q "$1"; }
epochs() { if [ "$1" = "SAIL" ]; then echo "${SAIL_EPOCHS}"; else echo "${BASE_EPOCHS}"; fi; }

# ── E4 ──
submit_e4() {
    local dir=${RESULTS_ROOT}/NCex/E4/${E4_RUN_ID}
    if [ "${RERUN_DONE:-0}" != "1" ] && [ -f "${dir}/sanity.csv" ]; then
        echo "[skip] done: E4 ${E4_RUN_ID}" >&2; echo done >> "${TALLY}"; return 0
    fi
    if command -v squeue >/dev/null 2>&1 && squeue -u "${USER:-$(whoami)}" -h -o %j | grep -q '^NCex_E4_'; then
        echo "[skip] queued: E4 (NCex_E4_* jobs in the queue)" >&2; echo queued >> "${TALLY}"; return 0
    fi
    if grep -qx limit "${TALLY}"; then echo left >> "${TALLY}"; return 0; fi
    if [ "${MAX_SLURM}" -gt 0 ] && [ "$(nc_queue_count)" -ge "${MAX_SLURM}" ]; then
        echo "[limit] E4 ${E4_RUN_ID}: $(nc_queue_count) jobs in the queue >= MAX_SLURM=${MAX_SLURM}" >&2
        printf 'limit
left
' >> "${TALLY}"; return 0
    fi
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[dry] RUN_ID=${E4_RUN_ID} bash NCex_E4_sanity.sh" >&2
    else
        RUN_ID=${E4_RUN_ID} bash NCex_E4_sanity.sh || die "E4 launcher failed"
    fi
    echo submitted >> "${TALLY}"
}

# ── E5: make_data -> train x5 -> eval x5 -> merge, per id:region ──
submit_e5() {
    local pair id region dir data_jid train_jid jid evals m
    for pair in ${E5_RUN_IDS}; do
        id=${pair%%:*}; region=${pair#*:}; dir=${RESULTS_ROOT}/NCex/E5/${id}
        data_jid=$(submit "NCex_E5_make_data_${id}" "[ -f $(q "${dir}/e5_data.csv") ] && [ -f $(q "${dir}/markers.csv") ]" "" \
            NCex_E5_make_data.sh "${id}" "${region}") || exit 1
        evals=""
        for m in "${NCEX_MODELS[@]}"; do
            train_jid=$(submit "NCex_E5_train_${m}_${id}" "train_done $(q "${dir}/checkpoints/NCex_E5-${m}") $(epochs "$m")" \
                "${data_jid}" NCex_E5_train.sh "${id}" "$m") || exit 1
            jid=$(submit "NCex_E5_eval_${m}_${id}" "[ -f $(q "${dir}/parts/NCex_E5-eval-${m}.csv") ]" "${train_jid}" \
                NCex_E5_eval.sh "${id}" "$m") || exit 1
            evals="${evals} ${jid}"
        done
        jid=$(submit "NCex_E5_merge_${id}" \
            "[ -f $(q "${dir}/shortcut.csv") ] && [ -z \"\$(find $(q "${dir}/parts") -name '*.csv' -newer $(q "${dir}/shortcut.csv"))\" ]" \
            "${evals}" NCex_E5_eval.sh "${id}" merge) || exit 1
    done
}

# ── E6 ──
METRIC_JIDS=""
# e6_seed_jobs <segloss variants...>: train / metrics / xai of the current seed (SEED, RUN_SUFFIX set by the caller)
e6_seed_jobs() {
    local tag=${RUN_SUFFIX#-} export_args=() splits=(val test) spec m v split jid train_jid x
    tag=${tag:-orig}   # s1952 | seed1952 | orig (RUN_SUFFIX of this seed, set by the caller's seed_env)
    if [ -n "${SEED}" ]; then export_args=(--export=ALL,SEED=${SEED},SEED_MODE=${SEED_MODE}); splits=(test); fi
    # reference / Stage-I metrics: no dependency
    for spec in SAIL:stage1 $(printf '%s:full ' "${NCEX_MODELS[@]}"); do
        m=${spec%%:*}; v=${spec#*:}
        for split in "${splits[@]}"; do
            jid=$(submit "NCex_E6_metrics_${m}_${v}_${split}_${tag}_${E6_RUN_ID}" \
                "[ -f $(q "${E6_DIR}/parts/$(e6_task "$m" "$v" "${DATASET}")${RUN_SUFFIX}-${split}.csv") ]" "" \
                "${export_args[@]}" NCex_E6_eval.sh "${E6_RUN_ID}" metrics "$m" "$v" "${split}" "${DATASET}") || exit 1
            METRIC_JIDS="${METRIC_JIDS} ${jid}"
        done
    done
    # trained variants: train -> metrics, xai
    for spec in SAIL:frozen $(printf 'SAIL:%s ' "$@") $(printf '%s:frozen ' "${NCEX_BASELINES[@]}"); do
        m=${spec%%:*}; v=${spec#*:}
        train_jid=$(submit "NCex_E6_train_${m}_${v}_${tag}_${E6_RUN_ID}" \
            "train_done $(q "$(e6_ckpt_dir "${E6_RUN_ID}" "$m" "$v" "${DATASET}")") $(epochs "$m")" "" \
            "${export_args[@]}" NCex_E6_train.sh "${E6_RUN_ID}" "$m" "$v" "${DATASET}") || exit 1
        for split in "${splits[@]}"; do
            jid=$(submit "NCex_E6_metrics_${m}_${v}_${split}_${tag}_${E6_RUN_ID}" \
                "[ -f $(q "${E6_DIR}/parts/$(e6_task "$m" "$v" "${DATASET}")${RUN_SUFFIX}-${split}.csv") ]" "${train_jid}" \
                "${export_args[@]}" NCex_E6_eval.sh "${E6_RUN_ID}" metrics "$m" "$v" "${split}" "${DATASET}") || exit 1
            METRIC_JIDS="${METRIC_JIDS} ${jid}"
        done
        for x in ${XAI_METHODS}; do
            submit "NCex_E6_xai_${m}_${v}_${x}_${tag}_${E6_RUN_ID}" \
                "[ -f $(q "${E6_DIR}/xai/done/${m}_${v}_${DATASET}${RUN_SUFFIX}_${x}") ]" "${train_jid}" --time=72:00:00 \
                "${export_args[@]}" NCex_E6_eval.sh "${E6_RUN_ID}" xai "$m" "$v" "$x" "${DATASET}" >/dev/null || exit 1
        done
    done
}
# e6_merge <job-name> [extra upstream ids]: merge (afterok every metrics job) -> prints the merge id
e6_merge() {
    submit "$1" \
        "[ -f $(q "${E6_DIR}/anatomy.csv") ] && [ -z \"\$(find $(q "${E6_DIR}/parts") -name '*.csv' -newer $(q "${E6_DIR}/anatomy.csv"))\" ]" \
        "${METRIC_JIDS} $2" --time=02:00:00 NCex_E6_eval.sh "${E6_RUN_ID}" merge
}
# queued_ids <job-names...>: ids of this user's queued jobs with those names (not the dead DependencyNeverSatisfied ones)
queued_ids() {
    local n
    command -v squeue >/dev/null 2>&1 || return 0
    for n in "$@"; do squeue -u "${USER:-$(whoami)}" -h -n "$n" -o '%i %r' 2>/dev/null; done |
        awk '$2!="DependencyNeverSatisfied"{print $1}' | tr '\n' ' '
}

submit_e6_default() {
    local segloss=() l merge_jid
    for l in ${LAMBDAS}; do segloss+=("segloss$l"); done
    SEED=""; seed_env "" || exit 1
    e6_seed_jobs "${segloss[@]}"
    merge_jid=$(e6_merge "NCex_E6_merge_${E6_RUN_ID}") || exit 1
    submit "NCex_E6_select_${E6_RUN_ID}" "[ $(q "${E6_DIR}/selected_lambda.txt") -nt $(q "${E6_DIR}/anatomy.csv") ]" \
        "${merge_jid}" --time=02:00:00 NCex_E6_eval.sh "${E6_RUN_ID}" select "${DATASET}" >/dev/null || exit 1
}

submit_e6_seeds() {
    local lam=${E6_LAMBDA} k merge_jid
    if [ -z "${lam}" ] && [ -f "${E6_DIR}/selected_lambda.txt" ]; then
        lam=$(tr -d '[:space:]' < "${E6_DIR}/selected_lambda.txt")
        lambda_ok "${lam}" || die "Bad λ* '${lam}' in ${E6_DIR}/selected_lambda.txt"
    fi
    [ -n "${lam}" ] || die "no λ* (${E6_DIR}/selected_lambda.txt missing): run \`default\` first and wait for select, or set E6_LAMBDA"
    echo "E6 seeds: λ* = ${lam}, SEEDS = ${SEEDS}, SEED_MODE = ${SEED_MODE}"
    for k in ${SEEDS}; do
        SEED=$k; seed_env "$k" || exit 1
        e6_seed_jobs "segloss${lam}"
    done
    SEED=""; seed_env "" || exit 1
    # its own job name (a queued default merge must not stand in for it), after any queued default merge / select
    merge_jid=$(e6_merge "NCex_E6_merge_seeds_${E6_RUN_ID}" \
        "$(queued_ids "NCex_E6_merge_${E6_RUN_ID}" "NCex_E6_select_${E6_RUN_ID}")") || exit 1
    submit "NCex_E6_aggregate_${E6_RUN_ID}" "[ $(q "${E6_DIR}/anatomy_multiseed.csv") -nt $(q "${E6_DIR}/anatomy.csv") ]" \
        "${merge_jid}" --time=02:00:00 NCex_E6_eval.sh "${E6_RUN_ID}" aggregate >/dev/null || exit 1
}

# ── check ──
check_paths() {
    local missing=0 k p label m
    check_one() { # <label> <path>
        if [ -e "$2" ]; then echo "OK      $1 $2"; else echo "MISSING $1 $2"; missing=$((missing + 1)); fi
    }
    check_one Stage-I "${SEG_CKPT}"
    for k in "" ${SEEDS}; do
        seed_env "$k" || exit 1
        label=s${k:-orig}
        check_one "${label} data" "$(uf_csv "${DATASET}")"
        for m in "${NCEX_MODELS[@]}"; do
            check_one "${label} ${m} full" "$(ref_ckpt "$m" "${DATASET}")"
        done
    done
    seed_env "" || exit 1
    echo "${missing} missing"
    [ ${missing} -gt 255 ] && missing=255
    exit ${missing}
}

summary() {
    local s d qd r l
    s=$(grep -c '^submitted$' "${TALLY}"); d=$(grep -c '^done$' "${TALLY}"); qd=$(grep -c '^queued$' "${TALLY}")
    r=$(grep -c '^resumed$' "${TALLY}"); l=$(grep -c '^left$' "${TALLY}")
    echo "NC_submit_all ${MODE}${DRY_RUN:+ (DRY_RUN=${DRY_RUN})}: ${s} submitted (${r} of them rerun after a failed /"         "cancelled / incomplete attempt), ${d} skipped (done), ${qd} skipped (queued)"
    if grep -qx limit "${TALLY}"; then
        echo "  ${l} left: MAX_SLURM=${MAX_SLURM} reached, rerun the same command later to continue"
    fi
    if [ "${MODE}" = "default" ]; then
        nc_in_list E4 ${EXPS} && echo "  E4  ${RESULTS_ROOT}/NCex/E4/${E4_RUN_ID}/sanity.csv"
        if nc_in_list E5 ${EXPS}; then
            for P in ${E5_RUN_IDS}; do echo "  E5  ${RESULTS_ROOT}/NCex/E5/${P%%:*}/shortcut.csv"; done
        fi
        nc_in_list E6 ${EXPS} && echo "  E6  ${E6_DIR}/{anatomy.csv,lambda_grid.csv,selected_lambda.txt}"
    else
        echo "  E6  ${E6_DIR}/{anatomy.csv,anatomy_multiseed.csv}"
    fi
    return 0
}

case "${MODE}" in
    check) check_paths ;;
    default)
        nc_in_list E4 ${EXPS} && submit_e4
        nc_in_list E5 ${EXPS} && submit_e5
        nc_in_list E6 ${EXPS} && submit_e6_default
        summary ;;
    seeds)
        submit_e6_seeds
        summary ;;
esac
