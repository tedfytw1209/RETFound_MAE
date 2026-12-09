# tests/test_ncex_scripts.py
"""Dry-run the NCex sbatch scripts (stubs from test_multiseed_scripts)."""
import os
import re
import shlex
import shutil
import subprocess

import pytest

# tests/ has no __init__.py: pytest (rootdir-less, prepend mode) puts tests/ on sys.path, and a site-packages
# `tests` package can shadow a namespace `tests.` import, so import the sibling module directly.
from test_multiseed_scripts import REPO, STUBS, _env, dry_run

pytestmark = pytest.mark.skipif(os.name == 'nt' or shutil.which('bash') is None,
                                reason='CRLF checkout on Windows; run on the cluster')


def parse_xai_argv(cmd):
    """A captured 'python main_XAI_evaluation.py ...' line, parsed by the real parser (fails on stray tokens)."""
    from main_XAI_evaluation import get_args_parser
    argv = shlex.split(cmd)
    return get_args_parser().parse_args(argv[argv.index('main_XAI_evaluation.py') + 1:])


def test_A8_eval_full2_task_override_via_add_words2():
    cmds = dry_run('finetune_retfound_UFbenchmark_v5_eval_full2.sh', 'DME_binary_all_split', 'resnet-50',
                   'microsoft/resnet-50', '/x/checkpoint-best.pth', '2', '224', 'hirescam', '224', '',
                   '--task NCex_E6-ResNet-50-frozen-DME_binary_all_split-XAIhirescam-EVAL/ --no_save_heatmaps')
    args = parse_xai_argv(cmds[-1])
    assert args.task == 'NCex_E6-ResNet-50-frozen-DME_binary_all_split-XAIhirescam-EVAL/' and not args.save_heatmaps


def test_A9_eval_smp_full_task_override_via_addcmd():
    cmds = dry_run('finetune_retfound_UFbenchmark_v5_eval_smp_full.sh', 'DME_binary_all_split', 'SMP', '/seg.pth',
                   '/x/checkpoint-best.pth', '2', '512', 'hirescam', '1024', '/th/', 'fuse', 'weighted_sum', '0.5',
                   'decoder_to_encoder', '9', 'pre', '-2', '-1', 'head', '-1', 'conv', '--seg_mask',
                   '--smp_learnable_alpha', '--task NCex_E6-SAIL-frozen-DME_binary_all_split-XAIhirescam-EVAL/',
                   '--no_save_heatmaps')
    args = parse_xai_argv(cmds[-1])
    assert args.task == 'NCex_E6-SAIL-frozen-DME_binary_all_split-XAIhirescam-EVAL/'
    assert args.seg_mask and not args.save_heatmaps


# --- golden dry-run commands of the NCex E4/E5 scripts (recorded before NCex_sbatch_common.sh existed) ----------------
# The golden files pin what the E4/E5 scripts submit and run; a refactor must leave them unchanged (fix the script,
# not the golden file). Re-record only for an intended command change, or when canon() itself changes (then record
# with the new canon() on the old scripts too and show both agree):
#   UPDATE_GOLDEN=1 pytest tests/test_ncex_scripts.py -k unchanged   (the run skips; review git diff tests/golden)
GOLDEN = os.path.join(REPO, 'tests', 'golden')
NCEX_MODELS = ('SAIL', 'ResNet-50', 'RETFound', 'EffNet-B4', 'ViT-B16')
# Stubs (CMD lines on fd 3, so a command inside $(...) is still recorded): module/conda echo too (the conda env is part
# of the job), python shows a TIMM_FUSED_ATTN prefix, sbatch prints job ids job1, job2, ... (the --dependency lists).
NCEX_STUBS = ("exec 3>&1; export NCEX_JOBS=$(mktemp); trap 'rm -f \"$NCEX_JOBS\"' EXIT; "
              'torchrun(){ echo "CMD torchrun $*" >&3; }; '
              'python(){ echo "CMD python${TIMM_FUSED_ATTN:+ [TIMM_FUSED_ATTN=$TIMM_FUSED_ATTN]} $*" >&3; }; '
              'sbatch(){ echo "CMD sbatch $*" >&3; echo >> "$NCEX_JOBS"; echo "job$(( $(wc -l < "$NCEX_JOBS") ))"; }; '
              'module(){ echo "CMD module $*" >&3; }; conda(){ echo "CMD conda $*" >&3; }; '
              'squeue(){ :; }; '  # an empty queue: never the user's real one
              # the E6 xai done marker: recorded, never written to the real results root
              'mkdir(){ echo "CMD mkdir $*" >&3; }; touch(){ echo "CMD touch $*" >&3; }; '
              'export -f torchrun python sbatch module conda squeue mkdir touch; ')
# environment knobs that would change the commands: the golden runs never inherit them
NCEX_CLEAR_ENV = ('RESULTS_ROOT_OVERRIDE', 'SAIL_EPOCHS', 'BASE_EPOCHS', 'RUN_SUFFIX', 'SPLIT_DIR', 'N_PER_CLASS',
                  'TIMM_FUSED_ATTN', 'RERUN_DONE', 'DRY_RUN', 'BASE_SPLIT')


def _slug(tag):
    return tag.lower().replace('-', '')


CASES = {
    'e4_launch': ('NCex_E4_sanity.sh', ()),
    'e4_samples_uf_dme': ('NCex_E4_sanity.sh', ('samples', 'UF_DME', 'R')),
    'e4_samples_octdl_erm': ('NCex_E4_sanity.sh', ('samples', 'OCTDL_ERM', 'R')),
    **{f'e4_run_{_slug(m)}_{d.lower()}': ('NCex_E4_sanity.sh', ('run', m, d, 'R'))
       for m in NCEX_MODELS for d in ('UF_DME', 'OCTDL_ERM')},
    'e4_merge': ('NCex_E4_sanity.sh', ('merge', 'R')),
    'e5_data_retina': ('NCex_E5_make_data.sh', ('R',)),
    'e5_data_background': ('NCex_E5_make_data.sh', ('R', 'background')),
    'e5_train_launch': ('NCex_E5_train.sh', ('R',)),
    **{f'e5_train_{_slug(m)}': ('NCex_E5_train.sh', ('R', m)) for m in NCEX_MODELS},
    'e5_eval_launch': ('NCex_E5_eval.sh', ('R',)),
    **{f'e5_eval_{_slug(m)}': ('NCex_E5_eval.sh', ('R', m)) for m in NCEX_MODELS},
    'e5_eval_merge': ('NCex_E5_eval.sh', ('R', 'merge')),
    # E6 (recorded when NCex_E6_train.sh was written); an optional third element is extra environment
    'e6_train_sail_frozen': ('NCex_E6_train.sh', ('R', 'SAIL', 'frozen')),
    'e6_train_sail_segloss0.3': ('NCex_E6_train.sh', ('R', 'SAIL', 'segloss0.3')),
    'e6_train_effnetb4_frozen': ('NCex_E6_train.sh', ('R', 'EffNet-B4', 'frozen')),
    'e6_train_sail_frozen_s1952': ('NCex_E6_train.sh', ('R', 'SAIL', 'frozen'), {'SEED': '1952'}),
    # E6 eval (recorded when NCex_E6_eval.sh was written)
    'e6_eval_metrics_sail_full_test': ('NCex_E6_eval.sh', ('R', 'metrics', 'SAIL', 'full', 'test')),
    'e6_eval_metrics_sail_stage1_test': ('NCex_E6_eval.sh', ('R', 'metrics', 'SAIL', 'stage1', 'test')),
    'e6_eval_metrics_resnet50_frozen_val': ('NCex_E6_eval.sh', ('R', 'metrics', 'ResNet-50', 'frozen', 'val')),
    'e6_eval_metrics_sail_segloss1_val_s1952': ('NCex_E6_eval.sh', ('R', 'metrics', 'SAIL', 'segloss1', 'val'),
                                                {'SEED': '1952'}),
    'e6_eval_xai_sail_segloss1_hirescam': ('NCex_E6_eval.sh', ('R', 'xai', 'SAIL', 'segloss1', 'hirescam')),
    'e6_eval_xai_effnetb4_frozen_hirescam_s1952': ('NCex_E6_eval.sh', ('R', 'xai', 'EffNet-B4', 'frozen', 'hirescam'),
                                                   {'SEED': '1952'}),
    'e6_eval_select': ('NCex_E6_eval.sh', ('R', 'select')),
}


def _ncex_env(**extra):
    env = _env(RUN_ID='R')  # SEED / SEED_MODE never inherited
    for k in NCEX_CLEAR_ENV:
        env.pop(k, None)
    env.update(extra)
    return env


def ncex_run(script, *args, **extra):
    return subprocess.run(['bash', '-c', NCEX_STUBS + 'bash "$@"', 'ncex_run', script, *args],
                          cwd=REPO, env=_ncex_env(**extra), capture_output=True, text=True)


def ncex_dry_run(script, *args, **extra):
    out = ncex_run(script, *args, **extra)
    assert out.returncode == 0, out.stderr
    return [line[4:] for line in out.stdout.splitlines() if line.startswith('CMD ')]


def _canon_side(tokens):
    """Positional tokens (before the first flag, or after a '--flag=value') in order, then the '--flag values...'
    groups, stably sorted by flag name: a repeated flag keeps its relative order (argparse: the last one wins)."""
    pos, groups = [], []
    for tok in tokens:
        if tok.startswith('--'):
            groups.append([tok])
        elif groups and '=' not in groups[-1][0]:
            groups[-1].append(tok)
        else:
            pos.append(tok)
    groups.sort(key=lambda g: g[0].split('=', 1)[0])
    return pos + [' '.join(g) for g in groups]


def canon(cmds):
    """Flag order may change, flags may not. The command is split at its first *.py / *.sh token into the launcher
    side (torchrun / sbatch / python and their flags) and the script side; each side is canonicalised on its own:
    every '--flag values...' group stays whole (a swap like --enc_idx -1 --dec_idx -2 is caught), the groups are
    sorted, and the positional arguments right after the script name stay with the script."""
    out = []
    for c in cmds:
        toks = c.split()
        i = next((k for k, t in enumerate(toks) if t.endswith(('.py', '.sh'))), None)
        if i is None:
            out.append(' '.join(_canon_side(toks)))
        else:
            out.append(' '.join(_canon_side(toks[:i]) + [toks[i]] + _canon_side(toks[i + 1:])))
    return out


def test_canon():
    assert canon(['python x.py --task a --b 1 --task b']) == ['python x.py --b 1 --task a --task b']
    assert canon(['python x.py --task b --task a']) == ['python x.py --task b --task a']  # last --task wins
    assert canon(['python x.py --enc_idx -2 --dec_idx -1']) != canon(['python x.py --enc_idx -1 --dec_idx -2'])
    assert canon(['python x.py --b 1 --a 2']) == canon(['python x.py --a 2 --b 1'])
    assert canon(['sbatch --parsable --job-name=J --dependency=afterok:job1 s.sh run SAIL R']) == \
        ['sbatch --dependency=afterok:job1 --job-name=J --parsable s.sh run SAIL R']
    assert canon(['torchrun --nproc_per_node=1 --master_port=1 m.py --lr 1']) == \
        ['torchrun --master_port=1 --nproc_per_node=1 m.py --lr 1']
    assert canon(['conda activate env']) == ['conda activate env']


def _golden(name, got):
    path = os.path.join(GOLDEN, f'ncex_{name}.txt')
    if os.environ.get('UPDATE_GOLDEN') == '1':
        os.makedirs(GOLDEN, exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write('\n'.join(got) + '\n')
        pytest.skip('golden re-recorded; review git diff tests/golden')
    with open(path, encoding='utf-8') as f:  # universal newlines: a CRLF checkout compares equal
        assert got == f.read().splitlines()


@pytest.mark.parametrize('name', sorted(CASES))
def test_ncex_commands_unchanged(name):
    script, args, *env = CASES[name]
    got = canon(ncex_dry_run(script, *args, **(env[0] if env else {})))
    assert any(not c.startswith(('module ', 'conda ')) for c in got), f'{name}: no job command'
    assert not any(REPO in c or REPO.replace(os.sep, '/') in c for c in got)  # machine-independent
    _golden(name, got)


def test_ncex_e4_check_output_unchanged():
    """`bash NCex_E4_sanity.sh check` lists the same paths (OK/MISSING and the count depend on the machine)."""
    out = ncex_run('NCex_E4_sanity.sh', 'check')
    lines = out.stdout.splitlines()
    assert lines and re.fullmatch(r'\d+ missing', lines[-1]) and out.returncode == int(lines[-1].split()[0])
    assert all(l.startswith(('OK      ', 'MISSING ')) for l in lines[:-1])
    _golden('e4_check', [l[8:] for l in lines[:-1]])


# --- NCex_sbatch_common.sh helpers ------------------------------------------------------------------------------------
CKPT_DIR = '/orange/ruogu.fang/tienyuchang/RETfound_results'
SEG = '/blue/ruogu.fang/tienyuchang/RETFound_MAE/Seg_checkpoints/best_model_multiclass_resnet50_new.pth'
# the paper SAIL UF DME checkpoint NCex_E4_sanity.sh read before the refactor
E4_SAIL_UF_DME = (f'{CKPT_DIR}/DME_binary_all_split-IRB2024_v5_all-all-{SEG}-OCT-bs16ep100lr5e-4optadamw-defaulteval-'
                  'trsub0-fuse-smpweighted_sum-pre-9-fea-2-1-0.5-decoder_to_encoder-conv---seg_mask---smp_learnable_alpha-'
                  '/checkpoint-best.pth')
SPECS = {'ResNet-50': 'resnet-50 microsoft/resnet-50 224', 'RETFound': 'RETFound_mae RETFound_mae_natureOCT 224',
         'EffNet-B4': 'timm_efficientnet-b4 timm_efficientnet-b4 380',
         'ViT-B16': 'vit-base-patch16-224 google/vit-base-patch16-224-in21k 224'}


def common(snippet, **extra):
    """Run `snippet` in bash after sourcing NCex_sbatch_common.sh (sbatch/squeue/module/conda stubbed)."""
    env = _ncex_env()
    env.update(extra)
    stubs = ('sbatch(){ echo "SBATCH $*"; }; squeue(){ :; }; module(){ echo "MODULE $*"; }; conda(){ echo "CONDA $*"; }; '
             'date(){ :; }; hostname(){ :; }; pwd(){ :; }; ')
    return subprocess.run(['bash', '-c', stubs + 'source ./NCex_sbatch_common.sh && ' + snippet],
                          cwd=REPO, env=env, capture_output=True, text=True)


def common_out(snippet, **extra):
    out = common(snippet, **extra)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_common_is_silent_and_defines_the_models():
    assert common_out('echo "${NCEX_MODELS[*]}|${NCEX_BASELINES[*]}"') == \
        'SAIL ResNet-50 RETFound EffNet-B4 ViT-B16|ResNet-50 RETFound EffNet-B4 ViT-B16'
    assert common_out('echo "$RESULTS_ROOT"') == '/orange/ruogu.fang/tienyuchang/RETfound_XAI_results'
    assert common_out('echo "$RESULTS_ROOT"', RESULTS_ROOT_OVERRIDE='/tmp/r') == '/tmp/r'


def test_uf_csv_split_dir():
    base = '/orange/ruogu.fang/tienyuchang/OCTRFF_Data/data/UF-cohort/IRB2024_v5_all/split'
    assert common_out('uf_csv DME_binary_all_split') == f'{base}/tune8-eval2/DME_binary_all_split.csv'
    assert common_out('SPLIT_DIR=tune8-eval2-s7 uf_csv AMD_all_split') == f'{base}/tune8-eval2-s7/AMD_all_split.csv'
    assert common_out('SPLIT_DIR= uf_csv X', SPLIT_DIR='tune8-eval2-s7') == f'{base}/tune8-eval2/X.csv'


@pytest.mark.parametrize('tag', sorted(SPECS))
def test_baseline_spec(tag):
    assert common_out(f'baseline_spec {tag}') == SPECS[tag]


def test_baseline_spec_and_ref_ckpt_reject_unknown_models():
    for fn in ('baseline_spec', 'ref_ckpt'):
        out = common(f'{fn} VGG DME_binary_all_split')
        assert out.returncode != 0 and 'Unknown baseline VGG' in out.stderr and out.stdout == ''


def test_ref_ckpt_original_run_is_the_E4_paper_checkpoint():
    assert common_out('ref_ckpt SAIL DME_binary_all_split') == E4_SAIL_UF_DME
    assert common_out('echo "$SAIL_PAPER_CKPT_UF_DME"') == E4_SAIL_UF_DME
    assert common_out('RUN_SUFFIX= ref_ckpt SAIL DME_binary_all_split', RUN_SUFFIX='-s7') == E4_SAIL_UF_DME
    assert common_out('ref_ckpt ViT-B16 DME_binary_all_split') == (
        f'{CKPT_DIR}/DME_binary_all_split-IRB2024_v5_all-all-google/vit-base-patch16-224-in21k-OCT-'
        'bs16ep50lr5e-4optadamw-defaulteval-trsub0--/checkpoint-best.pth')


def _multiseed_run_all_names():
    """smp_run (+ smp_run_v) / base_run / their settings / BASELINES, cut out of multiseed_run_all.sh (not run: it submits jobs)."""
    with open(os.path.join(REPO, 'multiseed_run_all.sh'), encoding='utf-8') as f:
        text = f.read()
    keep = [l for l in text.splitlines()
            if re.match(r'(data_type|MODEL_DIR|SEG_CKPT|SMP_[A-Z_]+)=|(base_run|smp_run|smp_run_v)\(\)', l)]
    baselines = re.search(r'^BASELINES=\((.*?)\)$', text, re.S | re.M).group(1)
    return '\n'.join(keep), re.findall(r'"([^"]+)"', baselines)


@pytest.mark.parametrize('suffix', ['-s1952', '-seed1952'])
def test_ref_ckpt_multiseed_run_matches_multiseed_run_all(suffix):
    defs, baselines = _multiseed_run_all_names()
    assert sorted(baselines) == sorted(SPECS.values())  # same models, FINETUNED names and eval input sizes
    want = common_out(defs + '\nRUN_SUFFIX=' + suffix + '\necho "$MODEL_DIR/$(smp_run DME_binary_all_split)${RUN_SUFFIX}"'
                      + ''.join(f'; echo "$MODEL_DIR/$(base_run DME_binary_all_split {s.split()[1]})"'
                                for s in SPECS.values()))
    got = common_out('for t in SAIL ' + ' '.join(SPECS) + '; do ref_ckpt $t DME_binary_all_split; done',
                     RUN_SUFFIX=suffix)
    assert got.splitlines() == [w + '/checkpoint-best.pth' for w in want.splitlines()]
    assert all(suffix + '/checkpoint-best.pth' in l for l in got.splitlines())


def test_dep_flag():
    assert common_out("dep_flag a '' b") == '--dependency=afterok:a:b'
    assert common_out("dep_flag '' a") == '--dependency=afterok:a'
    out = common("dep_flag; dep_flag '' ''")
    assert out.returncode == 0 and out.stdout == ''


def test_nc_submit():
    # dry run: no sbatch, prints dry_<name>
    out = common("nc_submit job_a false --time=1:00:00 NCex_E6_train.sh R SAIL", DRY_RUN='1')
    assert out.stdout.strip() == 'dry_job_a' and '[dry] sbatch --job-name=job_a --time=1:00:00' in out.stderr
    # done-test true: skipped (nothing printed), unless RERUN_DONE=1
    out = common("nc_submit job_a true x.sh", DRY_RUN='1')
    assert out.returncode == 0 and out.stdout == '' and '[skip] done: job_a' in out.stderr
    assert common_out("nc_submit job_a true x.sh", DRY_RUN='1', RERUN_DONE='1') == 'dry_job_a'
    # the done test is eval'ed (a shell expression)
    assert common_out("nc_submit job_a '[ -n \"$NOPE\" ]' x.sh", DRY_RUN='1') == 'dry_job_a'
    # already queued under that name: skipped
    out = common('squeue(){ echo other; echo job_a; }; nc_submit job_a false x.sh', DRY_RUN='1')
    assert out.stdout == '' and '[skip] queued: job_a' in out.stderr
    # an empty done-test means never done
    assert common_out("nc_submit job_a '' x.sh", DRY_RUN='1') == 'dry_job_a'
    assert common_out("nc_submit job_a '' x.sh") == 'SBATCH --parsable --job-name=job_a x.sh'
    # real submit: sbatch --parsable --job-name=<name> <args>
    assert common_out('nc_submit job_a false --dependency=afterok:1 x.sh R') == \
        'SBATCH --parsable --job-name=job_a --dependency=afterok:1 x.sh R'
    assert common_out('sbatch(){ echo "4321;hpg"; }; nc_submit job_a false x.sh') == '4321'


@pytest.mark.parametrize('stub, msg', [
    ('sbatch(){ echo "sbatch: error: bad" >&2; return 1; }', 'sbatch failed'),
    ('sbatch(){ :; }', 'sbatch printed no job id'),
])
def test_nc_submit_fails_loudly_when_sbatch_fails(stub, msg):
    out = common(stub + '; nc_submit job_a false x.sh')
    assert out.returncode != 0 and out.stdout == '' and f'[error] {msg}: job_a' in out.stderr
    # the documented caller pattern stops instead of chaining downstream jobs without the dependency
    out = common(stub + '; JID=$(nc_submit job_a false x.sh) || exit 7; echo "next $(dep_flag $JID)"')
    assert out.returncode == 7 and 'next' not in out.stdout


def test_train_done(tmp_path):
    d = tmp_path.as_posix()
    assert common(f'train_done {d} 50').returncode != 0  # nothing there
    (tmp_path / 'log.txt').write_text('{"train_lr": 0.1, "epoch": 48, "n_parameters": 1}\n'
                                      '{"train_lr": 0.1, "epoch": 49, "n_parameters": 1}\n')
    assert common(f'train_done {d} 50').returncode != 0  # no checkpoint-best.pth
    (tmp_path / 'checkpoint-best.pth').write_text('')
    assert common(f'train_done {d} 50').returncode == 0
    assert common(f'train_done {d} 100').returncode != 0  # still training
    assert common(f'train_done {d} 5').returncode != 0    # "epoch": 4 is not "epoch": 49
    (tmp_path / 'log.txt').write_text('{"epoch": 4}\n')
    assert common(f'train_done {d} 5').returncode == 0


def test_nc_setup_job():
    assert common_out('nc_setup_job octxai; echo "port=$MASTER_PORT"', SLURM_JOBID='98761234').splitlines() == \
        ['MODULE load conda', 'CONDA activate octxai', 'port=11234']


# --- NCex_E6_train.sh -------------------------------------------------------------------------------------------------
E6_CKPT_OUT = '/orange/ruogu.fang/tienyuchang/RETfound_XAI_results/NCex/E6/R/checkpoints'
UF_SPLIT = '/orange/ruogu.fang/tienyuchang/OCTRFF_Data/data/UF-cohort/IRB2024_v5_all/split'


def e6_train(model, variant, **env):
    """The torchrun line of `sbatch NCex_E6_train.sh R <model> <variant>` (module/conda lines dropped)."""
    cmds = ncex_dry_run('NCex_E6_train.sh', 'R', model, variant, **env)
    assert [c.split()[0] for c in cmds] == ['module', 'conda', 'torchrun'], cmds
    assert cmds[1] == 'conda activate retfound_new'
    return cmds[-1]


def parse_train_argv(cmd):
    """A captured 'torchrun ... main_finetune[_smp].py ...' line, parsed by that main's real parser (fails on stray
    tokens / unknown flags)."""
    argv = shlex.split(cmd)
    main = next(t for t in argv if t.endswith('.py'))
    if main == 'main_finetune_smp.py':
        from main_finetune_smp import get_args_parser
    else:
        assert main == 'main_finetune.py'
        from main_finetune import get_args_parser
    parser = get_args_parser()
    return parser, parser.parse_args(argv[argv.index(main) + 1:])


def e6_ckpt_path(cmd):
    """Where the main writes checkpoint-best.pth: os.path.join(output_dir, task, model_add_dir, 'checkpoint-best.pth')
    with the seed suffix inserted before the task's trailing '/' (util.multiseed.apply_seed_suffix, called in both
    mains' __main__); model_add_dir is '' without --bootstrap_runs / --CV.
    Mirrors: main_finetune.py `args.task = apply_seed_suffix(...)` in __main__, model_add_dir in main() and
    misc.save_model / the checkpoint-best.pth reload `os.path.join(args.output_dir, args.task, model_add_dir, ...)`;
    main_finetune_smp.py the same apply_seed_suffix line and `os.path.join(args.output_dir, args.task,
    'checkpoint-best.pth')`; util/misc.py save_model `os.path.join(args.output_dir, args.task, add_dir, ...)`."""
    from util.multiseed import apply_seed_suffix
    parser, args = parse_train_argv(cmd)
    assert not args.bootstrap_runs and not getattr(args, 'CV', False)  # main_finetune_smp.py has no --CV
    task = apply_seed_suffix(args.task, args.split_seed, args.seed, parser.get_default('seed'))
    return os.path.join(args.output_dir, task, '', 'checkpoint-best.pth').replace(os.sep, '/')


def test_e6_train_sail_variants():
    frozen = e6_train('SAIL', 'frozen')
    seg = e6_train('SAIL', 'segloss0.3')
    for c in (frozen, seg):
        assert c.startswith('torchrun') and 'main_finetune_smp.py' in c and '--seg_mask' in c and '--testval' not in c
        assert f'--data_path {UF_SPLIT}/tune8-eval2/DME_binary_all_split.csv ' in c
        assert '--split_seed' not in c and ' --seed ' not in c
    assert '--fix_extractor' in frozen and '--frozen_eval' in frozen and '--seg_distill_weight' not in frozen
    assert '--seg_distill_weight 0.3' in seg and '--fix_extractor' not in seg and '--frozen_eval' not in seg
    assert '--seg_teacher_ckpt' not in seg  # teacher = --finetune = the Stage-I seg checkpoint
    assert '--task NCex_E6-SAIL-segloss0.3-DME_binary_all_split/' in seg
    _, args = parse_train_argv(seg)
    assert args.seg_distill_weight == 0.3 and args.finetune == SEG and args.model == 'SMP' and args.SMPMode == 'fuse'


# EffNet-B4 at 224 in E6: its reference (`full`) checkpoints were trained at 224 (e6_train_size)
@pytest.mark.parametrize('model,size', [('ResNet-50', 224), ('EffNet-B4', 224), ('RETFound', 224), ('ViT-B16', 224)])
def test_e6_train_baseline_frozen(model, size):
    c = e6_train(model, 'frozen')
    assert 'main_finetune.py' in c and '--fix_extractor' in c and '--frozen_eval' in c and f'--input_size {size}' in c
    assert '--testval' not in c and '--seg_' not in c
    _, args = parse_train_argv(c)
    m, ft, _ = SPECS[model].split()
    assert (args.model, args.finetune, args.input_size) == (m, ft, size)
    assert args.data_path == f'{UF_SPLIT}/tune8-eval2/DME_binary_all_split.csv' and args.nb_classes == 2


def test_e6_train_full_is_the_paper_recipe():
    for model in NCEX_MODELS:
        c = e6_train(model, 'full')
        assert not any(f in c for f in ('--fix_extractor', '--frozen_eval', '--seg_distill_weight', '--testval'))
        assert f'--task NCex_E6-{model}-full-DME_binary_all_split/' in c


def test_e6_train_data_and_out_flags_match_e5():
    """Same UF data flags as E5 (only data_path / img_dir differ: E6 reads the real UF DME split) and the same model
    flags as the E5 run of that model (only the variant flags are added)."""
    def flags(c):
        return set(canon([c])[0].split(' --')[1:])
    for model in NCEX_MODELS:
        e5 = ncex_dry_run('NCex_E5_train.sh', 'R', model)[-1]
        e6 = e6_train(model, 'frozen')
        drop = ('data_path ', 'img_dir ', 'task ', 'output_dir ', 'log_dir ', 'master_port')
        e5f = {f for f in flags(e5) if not f.startswith(drop)}
        e6f = {f for f in flags(e6) if not f.startswith(drop)}
        size = {'EffNet-B4': ({'input_size 224'}, {'input_size 380'})}.get(model, (set(), set()))  # e6_train_size
        wb = {'wandb_project NCex_SAIL_revision', 'wandb_group E6-R'}   # e6_wandb_flags
        assert e6f - e5f == {'fix_extractor', 'frozen_eval'} | wb | size[0] and e5f - e6f == size[1]
        assert '--img_dir /orange/ruogu.fang/tienyuchang/IRB2024_imgs_paired/ ' in e6


def test_e6_train_seed_split():
    c = e6_train('SAIL', 'frozen', SEED='1952')
    assert f'--data_path {UF_SPLIT}/tune8-eval2-s1952/DME_binary_all_split.csv ' in c and '--split_seed 1952' in c
    assert '--task NCex_E6-SAIL-frozen-DME_binary_all_split/' in c  # the main appends -s1952
    c = e6_train('ResNet-50', 'frozen', SEED='1952', SEED_MODE='split')
    assert '/split/tune8-eval2-s1952/' in c and '--split_seed 1952' in c and ' --seed ' not in c


def test_e6_train_seed_train_mode():
    for model in ('SAIL', 'ViT-B16'):
        c = e6_train(model, 'frozen', SEED='1952', SEED_MODE='train')
        assert f'--data_path {UF_SPLIT}/tune8-eval2/DME_binary_all_split.csv ' in c
        assert '--seed 1952' in c and '--split_seed' not in c


def test_e6_train_seed_42_is_the_original_run():
    assert e6_train('SAIL', 'frozen', SEED='42') == e6_train('SAIL', 'frozen')


LAYOUT_CASES = [
    ('SAIL', 'frozen', 'DME_binary_all_split', {}, 'NCex_E6-SAIL-frozen-DME_binary_all_split'),
    ('SAIL', 'segloss0.3', 'DME_binary_all_split', {'SEED': '1952'},
     'NCex_E6-SAIL-segloss0.3-DME_binary_all_split-s1952'),
    ('EffNet-B4', 'frozen', 'DME_binary_all_split', {'SEED': '1952'}, 'NCex_E6-EffNet-B4-frozen-DME_binary_all_split-s1952'),
    ('ViT-B16', 'frozen', 'DME_binary_all_split', {'SEED': '7', 'SEED_MODE': 'train'},
     'NCex_E6-ViT-B16-frozen-DME_binary_all_split-seed7'),
    ('SAIL', 'frozen', 'DME_binary_all_split', {'SEED': '7', 'SEED_MODE': 'train'},
     'NCex_E6-SAIL-frozen-DME_binary_all_split-seed7'),
    ('RETFound', 'full', 'AMD_binary_all_split', {'SEED': '42'}, 'NCex_E6-RETFound-full-AMD_binary_all_split'),
]


@pytest.mark.parametrize('model,variant,dataset,env,want', LAYOUT_CASES)
def test_e6_train_checkpoint_layout(model, variant, dataset, env, want):
    """Pins the layout documented in the script header (the E6 eval rebuilds it with e6_ckpt_dir):
    ${RESULTS_ROOT}/NCex/E6/<RUN_ID>/checkpoints/NCex_E6-<MODEL>-<VARIANT>-<DATASET><RUN_SUFFIX>/checkpoint-best.pth"""
    cmds = ncex_dry_run('NCex_E6_train.sh', 'R', model, variant, dataset, **env)
    got = e6_ckpt_path(cmds[-1])  # where the main writes, from the parsed argv + apply_seed_suffix
    assert got == f'{E6_CKPT_OUT}/{want}/checkpoint-best.pth'
    helper = common_out(f'source ./multiseed_env.sh >/dev/null && e6_ckpt_dir R {model} {variant} {dataset}', **env)
    assert helper + '/checkpoint-best.pth' == got


def test_e6_path_helpers():
    assert common_out('e6_ckpt_root R') == E6_CKPT_OUT
    assert common_out('e6_ckpt_root R', RESULTS_ROOT_OVERRIDE='/tmp/r') == '/tmp/r/NCex/E6/R/checkpoints'
    assert common_out('e6_task SAIL segloss0.3 DME_binary_all_split') == 'NCex_E6-SAIL-segloss0.3-DME_binary_all_split'
    assert common_out('e6_ckpt_dir R SAIL frozen D') == f'{E6_CKPT_OUT}/NCex_E6-SAIL-frozen-D'
    assert common_out('e6_ckpt_dir R SAIL frozen D', RUN_SUFFIX='-s7') == f'{E6_CKPT_OUT}/NCex_E6-SAIL-frozen-D-s7'


@pytest.mark.parametrize('lam,ok', [(l, True) for l in ('0.1', '0.3', '1', '3', '10', '2.5', '0.05', '100')] +
                         [(l, False) for l in ('.3', '0.30', '1.0', '01', '1e-1', '0', '0.0', '00', '-1', '', 'X',
                                               '1.', '0.3 ', '+1')])
def test_lambda_ok(lam, ok):
    assert (common(f'lambda_ok {shlex.quote(lam)}').returncode == 0) == ok


@pytest.mark.parametrize('model,variant,msg', [
    ('SAIL', 'frozen', None), ('SAIL', 'full', None), ('SAIL', 'segloss0.3', None), ('SAIL', 'segloss2.5', None),
    *[(m, v, None) for m in SPECS for v in ('frozen', 'full')],
    ('ResNet-50', 'segloss1', 'SAIL only'), ('ViT-B16', 'segloss.3', 'SAIL only'),
    ('SAIL', 'segloss.3', 'Bad seg-loss weight'), ('SAIL', 'segloss', 'Bad seg-loss weight'),
    ('SAIL', 'nonsense', 'Unknown variant'), ('SAIL', 'Frozen', 'Unknown variant'),
    ('VGG', 'frozen', 'Unknown model'), ('sail', 'frozen', 'Unknown model'), ('', 'frozen', 'Unknown model'),
    # exact element match, not a substring of the space-joined list
    ('SAIL ResNet-50', 'frozen', 'Unknown model'), ('ResNet', 'frozen', 'Unknown model'),
    ('50', 'frozen', 'Unknown model'), ('SAIL*', 'frozen', 'Unknown model'),
])
def test_e6_variant_ok(model, variant, msg):
    out = common(f'e6_variant_ok {shlex.quote(model)} {shlex.quote(variant)}')
    assert out.stdout == ''
    if msg is None:
        assert out.returncode == 0 and out.stderr == ''
    else:
        assert out.returncode != 0 and msg in out.stderr


def test_nc_name_ok():
    for name in ('R', 'E6_v1', 'run-2.b', 'DME_binary_all_split'):
        assert common(f'nc_name_ok RUN_ID {name}').returncode == 0
    for name in ('', 'a b', 'a/b', '../x', 'x;y', '$x', '.', '..', '-x', '.x', '-', '_'):
        out = common(f'nc_name_ok RUN_ID {shlex.quote(name)}')
        assert out.returncode != 0 and 'Bad RUN_ID' in out.stderr
    for name in ('9', 'x.', 'a_', 'R-'):  # only the first character is restricted further
        assert common(f'nc_name_ok RUN_ID {name}').returncode == 0


def test_nc_in_list():
    assert common('nc_in_list ResNet-50 "${NCEX_MODELS[@]}"').returncode == 0
    for value in ('SAIL ResNet-50', 'ResNet', '', 'S*', 'sail'):
        assert common(f'nc_in_list {shlex.quote(value)} "${{NCEX_MODELS[@]}}"').returncode != 0
    assert common('nc_in_list x').returncode != 0  # empty list


@pytest.mark.parametrize('argv,msg', [
    (('R', 'ResNet-50', 'segloss1'), 'SAIL only'),
    (('R', 'SAIL', 'seglossX'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'segloss'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'segloss0'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'segloss0.0'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'segloss-1'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'segloss.3'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'segloss0.30'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'segloss1.0'), 'Bad seg-loss weight'),
    (('R', 'SAIL', 'nonsense'), 'Unknown variant'),
    (('R', 'VGG', 'frozen'), 'Unknown model'),
    (('R', 'SAIL'), 'usage'),
    (('a b', 'SAIL', 'frozen'), 'Bad RUN_ID'),
    (('../R', 'SAIL', 'frozen'), 'Bad RUN_ID'),
    (('R', 'SAIL', 'frozen', 'DME binary'), 'Bad DATASET'),
    (('R', 'SAIL', 'frozen', '../DME_binary_all_split'), 'Bad DATASET'),
    (('R', 'SAIL', 'frozen', 'AMD_all_split'), 'is not binary'),
])
def test_e6_train_rejects_bad_arguments(argv, msg):
    out = ncex_run('NCex_E6_train.sh', *argv)
    assert out.returncode != 0 and msg in out.stderr
    assert not any(l.startswith(('CMD torchrun', 'CMD conda', 'CMD module')) for l in out.stdout.splitlines())


def test_e6_train_rejects_a_bad_seed_mode():
    out = ncex_run('NCex_E6_train.sh', 'R', 'SAIL', 'frozen', SEED='1952', SEED_MODE='bogus')
    assert out.returncode != 0 and 'CMD torchrun' not in out.stdout



# --- NCex_E6_eval.sh --------------------------------------------------------------------------------------------------
E6_DIR = '/orange/ruogu.fang/tienyuchang/RETfound_XAI_results/NCex/E6/R'


def e6_eval(*args, **env):
    return dry_run('NCex_E6_eval.sh', 'R', *args, **env)


def parse_e6_argv(cmd):
    """A captured 'python NCex_E6_eval.py ...' line, parsed by NCex_E6_eval's real parser (fails on stray tokens)."""
    from NCex_E6_eval import get_args_parser
    argv = shlex.split(cmd)
    return get_args_parser().parse_args(argv[argv.index('NCex_E6_eval.py') + 1:])


def xai_effective_task(args):
    """args.task as main_XAI_evaluation.py's __main__ rebuilds it before main(): only the first two '-' fields of --task
    survive. The block is exec'd from the source (from `study_name = ...` to `main(args, criterion)`), so it cannot drift."""
    import copy
    import textwrap
    from util.multiseed import seed_suffix
    with open(os.path.join(REPO, 'main_XAI_evaluation.py'), encoding='utf-8') as f:
        src = f.read()
    start = src.index("    study_name = args.task.split('-')[0]")
    end = src.index('    main(args, criterion)', start)
    ns = {'args': copy.copy(args), 'seed_suffix': seed_suffix}
    exec(textwrap.dedent(src[start:end]), ns)
    return ns['args'].task


def test_e6_eval_metrics_resume_paths():
    full = e6_eval('metrics', 'SAIL', 'full', 'test')[0]
    assert '--resume ' + '/orange/ruogu.fang/tienyuchang/RETfound_results/DME_binary_all_split-IRB2024_v5_all-all-' in full
    assert 'smp_learnable_alpha-/checkpoint-best.pth' in full and '--split test' in full
    assert f'--resume {E4_SAIL_UF_DME} ' in full + ' '  # the paper checkpoint (ref_ckpt, original run)
    seed = e6_eval('metrics', 'SAIL', 'full', 'test', seed=1952)[0]
    assert 'alphascalar---seg_mask---smp_learnable_alpha--s1952/checkpoint-best.pth' in seed
    frozen = e6_eval('metrics', 'ResNet-50', 'frozen', 'val')[0]
    assert '/NCex/E6/R/checkpoints/NCex_E6-ResNet-50-frozen-DME_binary_all_split/checkpoint-best.pth' in frozen
    assert '--model resnet-50' in frozen
    assert '--resume' not in e6_eval('metrics', 'SAIL', 'stage1', 'test')[0]


def test_e6_eval_metrics_full_baseline_layouts():
    """full = ref_ckpt: the paper run (bs16) at the default seed, the multi-seed run (bs32 + RUN_SUFFIX) with SEED."""
    orig = parse_e6_argv(e6_eval('metrics', 'ViT-B16', 'full', 'test')[0])
    assert orig.resume == (f'{CKPT_DIR}/DME_binary_all_split-IRB2024_v5_all-all-google/vit-base-patch16-224-in21k-OCT-'
                           'bs16ep50lr5e-4optadamw-defaulteval-trsub0--/checkpoint-best.pth')
    seed = parse_e6_argv(e6_eval('metrics', 'ViT-B16', 'full', 'test', seed=1952)[0])
    assert seed.resume == (f'{CKPT_DIR}/DME_binary_all_split-IRB2024_v5_all-all-google/vit-base-patch16-224-in21k-OCT-'
                           'bs32ep50lr5e-4optadamw-defaulteval-trsub0---s1952/checkpoint-best.pth')
    assert seed.split_seed == 1952 and seed.data_path == f'{UF_SPLIT}/tune8-eval2-s1952/DME_binary_all_split.csv'


def test_e6_eval_metrics_parses():
    import NCex_E6_eval as e6
    sail = parse_e6_argv(e6_eval('metrics', 'SAIL', 'segloss1', 'val', seed=1952)[0])
    assert (sail.mode, sail.model_tag, sail.variant_tag, sail.dataset_tag, sail.split) == \
        ('run', 'SAIL', 'segloss1', 'DME_binary_all_split', 'val')
    assert sail.model == 'SMP' and sail.SMPMode == 'fuse' and sail.seg_mask and sail.input_size == 512
    assert sail.seg_ckpt_path == SEG and sail.finetune == SEG and sail.split_seed == 1952
    assert sail.data_path == f'{UF_SPLIT}/tune8-eval2-s1952/DME_binary_all_split.csv'
    assert sail.results_root == '/orange/ruogu.fang/tienyuchang/RETfound_XAI_results' and sail.run_id == 'R'
    assert sail.nb_classes == 2 and sail.disease_class == 1 and sail.modality == 'OCT'
    assert sail.img_dir == '/orange/ruogu.fang/tienyuchang/IRB2024_imgs_paired/'
    assert sail.thickness_dir == '/orange/ruogu.fang/tienyuchang/IRB2024_OCT_thickness/Data/'
    assert sail.thickness_csv == '/orange/ruogu.fang/tienyuchang/IRB2024_OCT_thickness/thickness_map.csv'
    # the part / run name of the metrics row is the directory name of the checkpoint the train job wrote
    assert sail.resume == f'{E6_CKPT_OUT}/{e6.run_name(sail)}/checkpoint-best.pth'
    assert e6.run_name(sail) == 'NCex_E6-SAIL-segloss1-DME_binary_all_split-s1952'
    base = parse_e6_argv(e6_eval('metrics', 'EffNet-B4', 'frozen', 'test', seed=7, mode='train')[0])
    assert (base.model, base.finetune, base.input_size, base.seed) == ('timm_efficientnet-b4', 'timm_efficientnet-b4',
                                                                      224, 7)
    assert base.resume == f'{E6_CKPT_OUT}/{e6.run_name(base)}/checkpoint-best.pth'
    assert e6.run_name(base).endswith('-seed7') and e6.model_kind(base) == 'baseline'
    stage1 = parse_e6_argv(e6_eval('metrics', 'SAIL', 'stage1', 'test')[0])
    assert e6.model_kind(stage1) == 'stage1' and stage1.seg_ckpt_path == SEG
    assert stage1.resume == e6.get_args_parser().get_default('resume')  # no --resume: the Stage-I net is loaded


def test_e6_eval_metrics_commands():
    cmds = ncex_dry_run('NCex_E6_eval.sh', 'R', 'metrics', 'SAIL', 'frozen', 'test')
    assert cmds[:2] == ['module load conda', 'conda activate octxai'] and len(cmds) == 3
    assert cmds[2].startswith('python [TIMM_FUSED_ATTN=0] NCex_E6_eval.py --mode run ')


def test_e6_eval_xai_parses():
    sail = parse_xai_argv(e6_eval('xai', 'SAIL', 'segloss1', 'hirescam')[-1])
    assert sail.task.startswith('NCex_E6_SAIL_segloss1_DME_binary_all_split-R-XAIhirescam-EVAL') and not sail.save_heatmaps
    base = parse_xai_argv(e6_eval('xai', 'EffNet-B4', 'frozen', 'hirescam', seed=1952)[-1])
    assert base.input_size == 380 and base.split_seed == 1952 and base.resume.endswith('-s1952/checkpoint-best.pth')


def test_e6_eval_xai_sail_flags():
    cmd = e6_eval('xai', 'SAIL', 'frozen', 'gradcam++', seed=1952)[-1]
    a = parse_xai_argv(cmd)
    assert a.resume == f'{E6_CKPT_OUT}/NCex_E6-SAIL-frozen-DME_binary_all_split-s1952/checkpoint-best.pth'
    assert (a.model, a.finetune, a.input_size, a.xai, a.step_pixels) == ('SMP', SEG, 512, 'gradcam++', 1024)
    assert (a.SMPMode, a.smp_fuse_mode, a.smp_alpha, a.smp_size_match, a.fusion_dim, a.align) == \
        ('fuse', 'weighted_sum', 0.5, 'decoder_to_encoder', 9, 'pre')
    assert (a.enc_idx, a.dec_idx, a.target_module, a.select_index, a.smp_classifier) == (-2, -1, 'head', -1, 'conv')
    assert a.seg_mask and a.smp_learnable_alpha and a.output_mask and a.split_seed == 1952
    assert a.data_path.endswith('/split/tune8-eval2-s1952/DME_binary_all_split.csv')
    assert a.output_dir == f'{E6_DIR}/xai/output_dir' and a.log_dir == f'{E6_DIR}/xai/output_logs'
    # the override ends the line, so it wins over the eval script's own --task / --output_dir / --log_dir
    assert cmd.split()[-11:] == xai_override('SAIL', 'frozen', 'gradcam++')
    assert cmd.split().count('--task') == 2


def xai_override(model, variant, xai):
    return ['--task', f'NCex_E6_{model.replace("-", "_")}_{variant}_DME_binary_all_split-R-XAI{xai}-EVAL/',
            '--output_dir', f'{E6_DIR}/xai/output_dir', '--log_dir', f'{E6_DIR}/xai/output_logs', '--no_save_heatmaps',
            '--wandb_project', 'NCex_SAIL_revision', '--wandb_group', 'E6-R']


@pytest.mark.parametrize('model,size', [('ResNet-50', 224), ('RETFound', 224), ('EffNet-B4', 380), ('ViT-B16', 224)])
def test_e6_eval_xai_baseline_step_pixels(model, size):
    """STEP_PIXELS = the eval input size, as baseline_multirun_XAI_eval_full.sh passes it ($INPUT_SIZE twice)."""
    cmd = e6_eval('xai', model, 'frozen', 'hirescam', seed=1952)[-1]
    assert cmd.split()[-11:] == xai_override(model, 'frozen', 'hirescam') and '--split_seed 1952' in cmd
    a = parse_xai_argv(e6_eval('xai', model, 'frozen', 'hirescam')[-1])
    m, ft, _ = SPECS[model].split()
    assert (a.model, a.finetune, a.input_size, a.step_pixels) == (m, ft, size, size)
    assert a.resume == f'{E6_CKPT_OUT}/NCex_E6-{model}-frozen-DME_binary_all_split/checkpoint-best.pth'
    seed = parse_xai_argv(e6_eval('xai', model, 'frozen', 'hirescam', seed=1952)[-1])
    assert seed.resume == f'{E6_CKPT_OUT}/NCex_E6-{model}-frozen-DME_binary_all_split-s1952/checkpoint-best.pth'


def test_e6_eval_xai_effective_task_is_unique():
    """main_XAI_evaluation.py keeps only the first two '-' fields of --task: the effective run / output name must still
    separate model, variant, dataset, RUN_ID and seed (the draft's 'NCex_E6-<MODEL>-<VARIANT>-...' kept 'NCex_E6-SAIL'
    only, so every SAIL variant shared one wandb name and output dir)."""
    runs = [('SAIL', v, {}) for v in ('frozen', 'segloss1', 'segloss0.3')]
    runs += [('SAIL', 'frozen', {'seed': 1952}), ('SAIL', 'frozen', {'seed': 7, 'mode': 'train'})]
    runs += [(m, 'frozen', {}) for m in SPECS] + [('ResNet-50', 'frozen', {'seed': 1952})]
    tasks = {}
    for model, variant, env in runs:
        task = xai_effective_task(parse_xai_argv(e6_eval('xai', model, variant, 'hirescam', **env)[-1]))
        assert task.startswith(f'NCex_E6_{model.replace("-", "_")}_{variant}_DME_binary_all_split-R-')
        tasks[(model, variant, tuple(env.items()))] = task
    assert len(set(tasks.values())) == len(tasks), tasks
    assert tasks[('SAIL', 'frozen', (('seed', 1952),))].endswith('-s1952')
    other = xai_effective_task(parse_xai_argv(
        dry_run('NCex_E6_eval.sh', 'R2', 'xai', 'SAIL', 'frozen', 'hirescam')[-1]))
    assert other != tasks[('SAIL', 'frozen', ())] and '-R2-' in other


def test_e6_xai_task():
    assert common_out('e6_xai_task R SAIL segloss0.3 DME_binary_all_split hirescam') == \
        'NCex_E6_SAIL_segloss0.3_DME_binary_all_split-R-XAIhirescam-EVAL/'
    assert common_out('e6_xai_task E6-v1 ResNet-50 frozen D gradcam++') == 'NCex_E6_ResNet_50_frozen_D-E6_v1-XAIgradcam++-EVAL/'


def test_ncex_xai_methods_match_main_xai_evaluation():
    with open(os.path.join(REPO, 'main_XAI_evaluation.py'), encoding='utf-8') as f:
        methods = re.findall(r"^\s*(?:el)?if args\.xai == '([^']+)':", f.read(), re.M)
    assert len(methods) >= 5
    assert common_out('echo "${NCEX_XAI_METHODS[*]}"').split() == methods


def test_e6_eval_merge_select_aggregate():
    import NCex_E6_eval as e6
    for stage in ('merge', 'select', 'aggregate'):
        for env in ({}, {'seed': 1952}):  # not seed-specific: merge spans every seed, so no seed flags even with SEED
            cmds = e6_eval(stage, **env)
            assert len(cmds) == 1, cmds
            a = parse_e6_argv(cmds[0])
            assert a.mode == stage and a.run_id == 'R'
            assert a.results_root == '/orange/ruogu.fang/tienyuchang/RETfound_XAI_results'
            assert '--split_seed' not in cmds[0] and ' --seed ' not in cmds[0]
            assert a.dataset_tag == ('DME_binary_all_split' if stage == 'select' else '')
    assert parse_e6_argv(e6_eval('select', 'AMD_binary_all_split')[0]).dataset_tag == 'AMD_binary_all_split'
    assert e6.get_args_parser().get_default('select_model') == 'SAIL'


@pytest.mark.parametrize('argv,msg', [
    ((), 'usage'),
    (('R',), 'usage'),
    (('R', 'bogus'), 'Unknown stage'),
    (('a b', 'merge'), 'Bad RUN_ID'),
    (('..', 'merge'), 'Bad RUN_ID'),
    (('-R', 'merge'), 'Bad RUN_ID'),
    (('R', 'merge', 'x'), 'usage'),
    (('R', 'aggregate', 'x'), 'usage'),
    (('R', 'select', '../D_binary'), 'Bad DATASET'),
    (('R', 'select', 'AMD_all_split'), 'is not binary'),
    (('R', 'metrics'), 'usage'),
    (('R', 'metrics', 'SAIL', 'full'), 'usage'),
    (('R', 'xai', 'SAIL', 'full'), 'usage'),
    (('R', 'metrics', 'VGG', 'full', 'test'), 'Unknown model'),
    (('R', 'metrics', 'SAIL ResNet-50', 'full', 'test'), 'Unknown model'),
    (('R', 'metrics', 'SAIL', 'nonsense', 'test'), 'Unknown variant'),
    (('R', 'metrics', 'ResNet-50', 'segloss1', 'test'), 'SAIL only'),
    (('R', 'metrics', 'SAIL', 'segloss1.0', 'test'), 'Bad seg-loss weight'),
    (('R', 'metrics', 'ResNet-50', 'stage1', 'test'), 'stage1'),
    (('R', 'xai', 'SAIL', 'stage1', 'hirescam'), 'stage1'),
    (('R', 'metrics', 'SAIL', 'full', 'train'), 'Bad split'),
    (('R', 'metrics', 'SAIL', 'full', 'TEST'), 'Bad split'),
    (('R', 'metrics', 'SAIL', 'full', 'test', 'DME binary'), 'Bad DATASET'),
    (('R', 'metrics', 'SAIL', 'full', 'test', '.'), 'Bad DATASET'),
    (('R', 'metrics', 'SAIL', 'full', 'test', 'AMD_all_split'), 'is not binary'),
    (('R', 'xai', 'SAIL', 'frozen', 'gradcam+'), 'Unknown XAI'),
    (('R', 'xai', 'SAIL', 'frozen', 'HiResCAM'), 'Unknown XAI'),
    (('R', 'xai', 'SAIL', 'full', 'hirescam'), 'xai on full is not run by E6'),
    (('R', 'xai', 'ResNet-50', 'full', 'hirescam'), 'xai on full is not run by E6'),
    (('R', 'xai', 'ViT-B16', 'frozen', 'hirescam', 'AMD_all_split'), 'is not binary'),
])
def test_e6_eval_rejects_bad_arguments(argv, msg):
    out = ncex_run('NCex_E6_eval.sh', *argv)
    assert out.returncode != 0 and msg in out.stderr
    assert not any(l.startswith(('CMD python', 'CMD conda', 'CMD module')) for l in out.stdout.splitlines())


def test_e6_eval_rejects_a_bad_seed_mode():
    out = ncex_run('NCex_E6_eval.sh', 'R', 'metrics', 'SAIL', 'full', 'test', SEED='1952', SEED_MODE='bogus')
    assert out.returncode != 0 and 'CMD python' not in out.stdout


# --- NC_submit_all.sh (dry run: nc_submit prints "[dry] sbatch --job-name=<name> <args>" and the id dry_<name>) -------
def submit_all(*args, stubs='', **env):
    out = subprocess.run(['bash', '-c', NCEX_STUBS + stubs + 'bash NC_submit_all.sh "$@"', '_', *args], cwd=REPO,
                         text=True,
                         capture_output=True, check=True,
                         env=_ncex_env(DRY_RUN='1', RESULTS_ROOT_OVERRIDE='/nonexistent', E6_RUN_ID='R', **env))
    return [l[len('[dry] sbatch '):] for l in out.stderr.splitlines() if l.startswith('[dry] sbatch')]


def test_submit_all_default_e6_grid_and_dependencies():
    dry = submit_all('default', EXPS='E6', LAMBDAS='0.1 1')
    runs = [l for l in dry if ' NCex_E6_run.sh R ' in l]
    assert len(runs) == 1 + 5 + (1 + 2 + 4) and not any('--dependency' in l for l in runs)   # one job per variant
    assert any(l.startswith('--job-name=NCex_E6_run_SAIL_segloss1_orig_R ')
               and l.endswith('NCex_E6_run.sh R SAIL segloss1 DME_binary_all_split val,test hirescam') for l in runs)
    assert any('--time=02:00:00' in l and l.endswith('R SAIL full DME_binary_all_split val,test') for l in runs)
    assert not any('NCex_E6_train.sh' in l or ' metrics ' in l or ' xai ' in l for l in dry)
    merge = [l for l in dry if 'NCex_E6_eval.sh R merge' in l]
    assert len(merge) == 1 and merge[0].count('dry_NCex_E6_run_') == 1 + 5 + 7
    sel = [l for l in dry if 'NCex_E6_eval.sh R select' in l]
    assert sel and '--dependency=afterok:dry_NCex_E6_merge_R ' in sel[0] and '--time=02:00:00' in sel[0]


def test_submit_all_seeds_mode_uses_the_lambda_and_exports_the_seed():
    dry = submit_all('seeds', EXPS='E6', SEEDS='1952 5235', E6_LAMBDA='0.3')
    runs = [l for l in dry if ' NCex_E6_run.sh R ' in l]
    assert len(runs) == 2 * (1 + 5 + 1 + 1 + 4)
    assert all('--export=ALL,SEED=1952,SEED_MODE=split ' in l or '--export=ALL,SEED=5235,SEED_MODE=split ' in l
               for l in runs)
    assert all(' test' in l and 'val' not in l for l in runs)
    assert sum('segloss0.3' in l for l in runs) == 2 and not any('segloss1 ' in l for l in runs)
    assert any('NCex_E6_eval.sh R aggregate' in l and '--dependency=afterok:dry_NCex_E6_merge_seeds_R ' in l for l in dry)


def test_submit_all_seeds_mode_without_lambda_fails():
    with pytest.raises(subprocess.CalledProcessError):
        submit_all('seeds', EXPS='E6', SEEDS='1952')


def test_submit_all_e5_chain():
    dry = submit_all('default', EXPS='E5', E5_RUN_IDS='X:retina')
    assert 'NCex_E5_make_data.sh X retina' in dry[0]
    assert sum('NCex_E5_train.sh X ' in l for l in dry) == 5 and sum('NCex_E5_eval.sh X ' in l for l in dry) == 6


def test_submit_all_seeds_merge_is_its_own_job_after_a_queued_default_merge():
    # the default merge NCex_E6_merge_R is queued (id 777): the seeds merge must still be submitted under its own name,
    # after it, and aggregate must depend on the seeds merge
    queue = ('squeue(){ case "$*" in *%j*) echo NCex_E6_merge_R ;; *"-t PD"*) ;; '
             '*"-n NCex_E6_merge_R "*) echo "777 Resources" ;; esac; }; export -f squeue; ')
    dry = submit_all('seeds', SEEDS='1952', E6_LAMBDA='0.3', stubs=queue)
    merge = [l for l in dry if 'NCex_E6_eval.sh R merge' in l]
    assert len(merge) == 1 and merge[0].startswith('--job-name=NCex_E6_merge_seeds_R ')
    assert ':777 ' in merge[0] and 'dry_NCex_E6_run_SAIL_segloss0.3_s1952_R' in merge[0]
    agg = [l for l in dry if 'NCex_E6_eval.sh R aggregate' in l]
    assert len(agg) == 1 and '--dependency=afterok:dry_NCex_E6_merge_seeds_R ' in agg[0]


def test_submit_all_resubmits_a_dead_merge_and_the_select_queued_behind_it():
    # merge 777 is dead (an upstream metrics job failed); select 778 still waits on it with reason Dependency
    queue = ('squeue(){ case "$*" in '
             '*"-n NCex_E6_merge_R -t PD -o %i %r") echo "777 DependencyNeverSatisfied" ;; '
             '*"-n NCex_E6_merge_R -t PD -o %i") echo 777 ;; '
             '*"-n NCex_E6_select_R -t PD -o %i %r") echo "778 Dependency" ;; '
             '*"-n NCex_E6_select_R -t PD -o %i") echo 778 ;; '
             '*%j) echo NCex_E6_merge_R; echo NCex_E6_select_R ;; esac; }; export -f squeue; ')
    out = subprocess.run(['bash', '-c', NCEX_STUBS + queue + 'bash NC_submit_all.sh default'], cwd=REPO, text=True,
                         capture_output=True, check=True,
                         env=_ncex_env(DRY_RUN='1', RESULTS_ROOT_OVERRIDE='/nonexistent', E6_RUN_ID='R', EXPS='E6',
                                       LAMBDAS='1'))
    err = out.stderr.splitlines()
    assert '[dry] scancel 777' in err and '[dry] scancel 778' in err
    assert '[cancel] NCex_E6_select_R: 778 (upstream resubmitted)' in err
    sel = [l for l in err if l.startswith('[dry] sbatch --job-name=NCex_E6_select_R ')]
    assert len(sel) == 1 and '--dependency=afterok:dry_NCex_E6_merge_R ' in sel[0]
    assert any(l.startswith('[dry] sbatch --job-name=NCex_E6_merge_R ') for l in err)


def _submit_all_run(stubs='', **env):
    return subprocess.run(['bash', '-c', NCEX_STUBS + stubs + 'bash NC_submit_all.sh default'], cwd=REPO, text=True,
                          capture_output=True, check=True,
                          env=_ncex_env(DRY_RUN='1', RESULTS_ROOT_OVERRIDE='/nonexistent', E6_RUN_ID='R', EXPS='E6',
                                        LAMBDAS='1', **env))


def test_submit_all_max_slurm_stops_at_the_limit_and_counts_the_rest():
    # 3 jobs of ours already queued: 7 more fit under MAX_SLURM=10 (of 6 metrics-only + 3 trained variants + merge +
    # select), the rest is left for a rerun
    queue = 'squeue(){ case "$*" in *"-o %i") printf "1\n2\n3\n" ;; esac; }; export -f squeue; '
    out = _submit_all_run(queue, MAX_SLURM='10')
    sub = [l for l in out.stderr.splitlines() if l.startswith('[dry] sbatch')]
    assert len(sub) == 7 and '[limit] ' in out.stderr
    assert '7 submitted' in out.stdout and 'left: MAX_SLURM=10 reached' in out.stdout
    assert len(_submit_all_run(queue).stderr.split('[dry] sbatch')) - 1 > 7   # MAX_SLURM unset: no limit


def test_submit_all_notes_a_resubmission_after_a_failed_attempt():
    acct = ('sacct(){ echo "NCex_E6_run_SAIL_frozen_orig_R|FAILED|12|"; '
            'echo "NCex_E6_run_SAIL_full_orig_R|COMPLETED|13|"; }; export -f sacct; ')
    out = _submit_all_run(acct)
    assert '[resume] NCex_E6_run_SAIL_frozen_orig_R: last attempt FAILED -> resubmitted' in out.stderr
    assert '[resume] NCex_E6_run_SAIL_full_orig_R: an earlier job COMPLETED but its output is missing' in out.stderr
    assert '(2 of them rerun' in out.stdout


# --- NCex_E6_run.sh: one job per variant ----------------------------------------------------------------------------
def test_e6_run_trains_then_scores_then_xai_in_one_job():
    out = ncex_run('NCex_E6_run.sh', 'R', 'SAIL', 'segloss1', 'DME_binary_all_split', 'val,test', 'hirescam',
                   RESULTS_ROOT_OVERRIDE='/nonexistent')
    assert out.returncode == 0, out.stderr
    steps = [l for l in out.stdout.splitlines() if l.startswith('== ')]
    assert steps == ['== train SAIL segloss1', '== metrics SAIL segloss1 val', '== metrics SAIL segloss1 test',
                     '== xai SAIL segloss1 hirescam']
    cmds = [l for l in out.stdout.splitlines() if l.startswith('CMD ')]
    assert any('main_finetune_smp.py' in l and '--seg_distill_weight 1' in l for l in cmds)
    assert sum('NCex_E6_eval.py --mode run' in l for l in cmds) == 2
    assert any('main_XAI_evaluation.py' in l for l in cmds)


def test_e6_run_full_is_metrics_only_and_rejects_bad_calls():
    out = ncex_run('NCex_E6_run.sh', 'R', 'ResNet-50', 'full', 'DME_binary_all_split', 'test',
                   RESULTS_ROOT_OVERRIDE='/nonexistent')
    assert out.returncode == 0, out.stderr
    assert [l for l in out.stdout.splitlines() if l.startswith('== ')] == ['== metrics ResNet-50 full test']
    for argv, msg in [(('R', 'SAIL', 'full', 'DME_binary_all_split', 'test', 'hirescam'), 'no xai'),
                      (('R', 'SAIL', 'frozen', 'DME_binary_all_split', 'train'), 'Bad split'),
                      (('R', 'SAIL', 'frozen', 'DME_binary_all_split', 'test', 'HiResCAM'), 'Unknown XAI'),
                      (('R', 'SAIL', 'frozen', 'DME_binary_all_split'), 'usage')]:
        bad = ncex_run('NCex_E6_run.sh', *argv)
        assert bad.returncode != 0 and msg in bad.stderr and 'CMD ' not in bad.stdout
