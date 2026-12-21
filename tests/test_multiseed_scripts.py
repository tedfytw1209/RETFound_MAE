# tests/test_multiseed_scripts.py
"""Dry-run the sbatch scripts with torchrun/python/sbatch stubbed out and check the seed wiring."""
import functools
import os
import re
import shutil
import subprocess

import pytest

from util.multiseed import apply_seed_suffix, seed_suffix

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUBS = ('torchrun(){ echo "CMD torchrun $*"; }; python(){ echo "CMD python $*"; }; '
         'sbatch(){ echo "CMD sbatch $*"; }; module(){ :; }; conda(){ :; }; '
         'export -f torchrun python sbatch module conda; ')

pytestmark = pytest.mark.skipif(os.name == 'nt' or shutil.which('bash') is None,
                                reason='CRLF checkout on Windows; run on the cluster')


def _env(seed=None, mode=None, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ('SEED', 'SEED_MODE')}
    # the wandb lookup of multiseed_run_all.sh is off unless a test turns it on (WANDB_CHECK=1 + a fake WANDB_STATUS_CMD)
    env.update({'SLURM_JOBID': '1234', 'WANDB_CHECK': '0', **extra})
    if seed is not None:
        env['SEED'] = str(seed)
    if mode is not None:
        env['SEED_MODE'] = mode
    return env


def dry_run(script, *args, seed=None, mode=None, **extra):
    out = subprocess.run(['bash', '-c', STUBS + 'bash "$@"', 'dry_run', script, *args],
                         cwd=REPO, env=_env(seed, mode, **extra), capture_output=True, text=True, check=True).stdout
    return [line[4:] for line in out.splitlines() if line.startswith('CMD ')]


def env_vars(seed=None, mode=None):
    return subprocess.run(['bash', '-c', 'source ./multiseed_env.sh >/dev/null && echo "$SPLIT_DIR|$SEED_ARGS|$RUN_SUFFIX"'],
                          cwd=REPO, env=_env(seed, mode), capture_output=True, text=True)


def test_env_defaults_to_original_run():
    assert env_vars().stdout.strip() == 'tune8-eval2||'
    assert env_vars(42).stdout.strip() == 'tune8-eval2||'


def test_env_split_mode():
    assert env_vars(1952).stdout.strip() == 'tune8-eval2-s1952|--split_seed 1952|-s1952'
    assert env_vars(1952).stdout.strip().endswith(seed_suffix(1952, 0, 0))


def test_env_train_mode():
    assert env_vars(1952, 'train').stdout.strip() == 'tune8-eval2|--seed 1952|-seed1952'
    assert env_vars(1952, 'train').stdout.strip().endswith(seed_suffix(42, 1952, 0))


@pytest.mark.parametrize('seed', [0, 42])
def test_env_train_mode_rejects_script_default_seeds(seed):
    assert env_vars(seed, 'train').returncode != 0


def test_submit_runs_command_once_per_seed():
    out = subprocess.run(['bash', 'multiseed_submit.sh', '1952 5235', 'bash', '-c', 'echo "CMD $SEED"'],
                         cwd=REPO, env=_env(), capture_output=True, text=True, check=True).stdout
    assert [l[4:] for l in out.splitlines() if l.startswith('CMD ')] == ['1952', '5235']


UF_TRAIN = ('finetune_retfound_UFbenchmark_irb2024v5_full2.sh', 'DME_binary_all_split', 'RETFound_mae',
            'RETFound_mae_natureOCT', '5e-4', '2', '0.05', 'default', 'OCT', '0')
TASK = ('DME_binary_all_split-IRB2024_v5_all-all-RETFound_mae_natureOCT-OCT-'
        'bs32ep50lr5e-4optadamw-defaulteval-trsub0--')
SMP_TRAIN = ('finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh', 'DME_binary_all_split', 'SMP', '/blue/x/best.pth',
             '5e-4', '2', '1e-4', 'default', 'OCT', '0', 'enc', 'weighted_sum', '0.5', 'decoder_to_encoder',
             '0', 'pre', '-1', '-1', 'conv')


def test_uf_train_without_seed_is_unchanged():
    [cmd] = dry_run(*UF_TRAIN)
    assert 'split/tune8-eval2/DME_binary_all_split.csv' in cmd
    assert f'--task {TASK}/ ' in cmd  # the python side adds any seed suffix
    assert '--seed' not in cmd and '--split_seed' not in cmd


def test_uf_train_split_mode():
    [cmd] = dry_run(*UF_TRAIN, seed=1952)
    assert 'split/tune8-eval2-s1952/DME_binary_all_split.csv' in cmd
    assert '--split_seed 1952' in cmd and '--seed ' not in cmd


def test_uf_train_train_mode():
    [cmd] = dry_run(*UF_TRAIN, seed=1952, mode='train')
    assert 'split/tune8-eval2/DME_binary_all_split.csv' in cmd
    assert '--seed 1952' in cmd and '--split_seed' not in cmd


def test_smp_train_split_mode():
    [cmd] = dry_run(*SMP_TRAIN, seed=1952)
    assert 'split/tune8-eval2-s1952/' in cmd and '--split_seed 1952' in cmd


@pytest.mark.parametrize('script', ['finetune_retfound_OCTDL.sh', 'finetune_retfound_Celldata.sh',
                                    'finetune_retfound_OCTDL_smp.sh', 'finetune_retfound_Celldata_smp.sh'])
def test_public_train_always_varies_training_seed_only(script):
    [cmd] = dry_run(script, 'DME_all', seed=1952)  # SEED_MODE left at default: public scripts force train
    assert '--seed 1952' in cmd and '--split_seed' not in cmd
    [orig] = dry_run(script, 'DME_all')
    assert '--seed' not in orig


def test_train_driver_exports_seed_and_mode():
    cmds = dry_run('baseline_multirun_XAI_model_train.sh', 'finetune_retfound_UFbenchmark_irb2024v5_full2.sh',
                   'DME_binary_all_split', seed=1952, mode='train')
    assert len(cmds) == 4
    assert all(c.startswith('sbatch --export=ALL,SEED=1952,SEED_MODE=train finetune_retfound_UFbenchmark_irb2024v5_full2.sh')
               for c in cmds)


MODEL_DIR = '/orange/ruogu.fang/tienyuchang/RETfound_results'
EVAL_FULL = ('baseline_multirun_XAI_eval_full.sh', 'finetune_retfound_UFbenchmark_v5_eval_full2.sh',
             'DME_binary_all_split', '2', 'RETFound_mae', 'RETFound_mae_natureOCT', '224')
SMP_RESUME = '/orange/x/ERM_all_split-IRB2024_v5_all-all-/blue/y.pth-OCT-conv---/checkpoint-best.pth'
EVAL_SMP = ('baseline_multirun_XAI_eval_smp.sh', 'finetune_retfound_UFbenchmark_v5_eval_smp_full.sh',
            'ERM_all_split', '2', 'SMP', '/blue/y.pth', SMP_RESUME, '512', 'enc', 'weighted_sum', '0.5',
            'decoder_to_encoder', '0', 'pre', '-1', '-1', 'encoder', '-1', 'conv')


def test_eval_full_driver_original_uses_full2_checkpoint():
    cmds = dry_run(*EVAL_FULL)
    assert len(cmds) == 3  # hirescam, gradcam++, gradcamv2
    for cmd in cmds:
        assert f'--resume {MODEL_DIR}/{TASK}/checkpoint-best.pth' in cmd
        assert 'split/tune8-eval2/' in cmd and '--seed' not in cmd and '--split_seed' not in cmd


def test_eval_full_driver_split_mode():
    for cmd in dry_run(*EVAL_FULL, seed=1952):
        assert f'--resume {MODEL_DIR}/{TASK}-s1952/checkpoint-best.pth' in cmd
        assert 'split/tune8-eval2-s1952/' in cmd and '--split_seed 1952' in cmd


def test_eval_full_driver_train_mode():
    for cmd in dry_run(*EVAL_FULL, seed=1952, mode='train'):
        assert f'--resume {MODEL_DIR}/{TASK}-seed1952/checkpoint-best.pth' in cmd
        assert 'split/tune8-eval2/' in cmd and '--seed 1952' in cmd


@pytest.mark.parametrize('mode,suffix,split', [('split', '-s1952', 'tune8-eval2-s1952'),
                                               ('train', '-seed1952', 'tune8-eval2')])
def test_eval_smp_driver_rewrites_resume(mode, suffix, split):
    cmds = dry_run(*EVAL_SMP, seed=1952, mode=mode)
    assert len(cmds) == 3
    for cmd in cmds:
        assert f'--resume {SMP_RESUME[:-len("/checkpoint-best.pth")]}{suffix}/checkpoint-best.pth' in cmd
        assert f'split/{split}/' in cmd


SEG_CKPT = '/blue/ruogu.fang/tienyuchang/RETFound_MAE/Seg_checkpoints/best_model_multiclass_resnet50_new.pth'
SMP_ARGS = ('fuse', 'weighted_sum', '0.5', 'decoder_to_encoder', '9', 'pre', '-2', '-1', 'conv', 'scalar',
            '--seg_mask', '--smp_learnable_alpha')
ENV_STUBS = STUBS.replace('sbatch(){ echo "CMD sbatch $*"; }',
                          r'sbatch(){ echo "CMD sbatch [SEED=$SEED MODE=$SEED_MODE] $*"; '
                          r'for a in "$@"; do case "$a" in --job-name=*) [ -n "$FAKE_STATE" ] && echo "${a#--job-name=}" >> "$FAKE_STATE";; esac; done; }')
# fake multiseed_wandb_status.py (WANDB_STATUS_CMD=fake_wandb)
WANDB_STUBS = (r'fake_wandb(){ local p=""; [ -n "$FAKE_WANDB_ARGS" ] && printf "%s\n" "$@" >> "$FAKE_WANDB_ARGS"; '
               r'while [ $# -gt 0 ]; do [ "$1" = "--project" ] && p=$2; shift; done; '
               r'if [ -n "$FAKE_WANDB_FAIL" ]; then echo "wandb query failed: no login" >&2; return 2; fi; '
               r'local v="FAKE_WANDB_$p"; printf "%s\n" "${!v}"; }; export -f fake_wandb; ')
ENV_STUBS += WANDB_STUBS
# fake SLURM queue: squeue = $FAKE_SQUEUE + every job sbatch accepted (recorded in $FAKE_STATE); sacct = $FAKE_SACCT (COMPLETED)
SLURM_STUBS = (r'squeue(){ { printf "%s\n" "$FAKE_SQUEUE"; [ -f "$FAKE_STATE" ] && cat "$FAKE_STATE"; } | grep -v "^$"; return 0; }; '
               r'sacct(){ printf "%s\n" "$FAKE_SACCT" | grep -v "^$"; return 0; }; export -f squeue sacct; ')


def run_all(*args, slurm=False, **extra):
    return subprocess.run(['bash', '-c', ENV_STUBS + (SLURM_STUBS if slurm else '') + 'bash "$@"', 'run_all',
                           'multiseed_run_all.sh', *args],
                          cwd=REPO, env=_env(**extra), capture_output=True, text=True)


def _cmds(res):
    """sbatch calls the stub saw, without the --job-name option (see _names for that)"""
    return [re.sub(r' --job-name=\S+', '', l[4:]) for l in res.stdout.splitlines() if l.startswith('CMD ')]


def _names(res):
    return [m.group(1) for l in res.stdout.splitlines() if l.startswith('CMD ') for m in [re.search(r'--job-name=(\S+)', l)]]


def test_run_all_train_submits_every_job_with_the_seed():
    res = run_all('1952', 'train')
    cmds = _cmds(res)
    # 4 UF datasets x (4 baselines + SAIL + sail-enc) + OCTDL DME/AMD/ERM x (4 baselines + SAIL) + CellData DME x 4 baselines
    assert res.returncode == 0 and len(cmds) == 4 * 6 + 3 * 5 + 4
    assert all(c.startswith('sbatch [SEED=1952 MODE=split] ') for c in cmds)
    assert not any('baseline_multirun_XAI_model_train.sh' in c for c in cmds)  # one job per model, no driver
    assert sum('irb2024v5_full2.sh' in c for c in cmds) == 4 * 4
    assert sum('irb2024v5_smp_full.sh' in c for c in cmds) == 4 + 4  # SAIL + sail-enc per UF dataset
    assert sum('finetune_retfound_OCTDL.sh DME_all' in c for c in cmds) == 4
    assert sum('finetune_retfound_Celldata.sh DME_all' in c for c in cmds) == 4
    assert sum('finetune_retfound_OCTDL_smp.sh DME_all SMP ' in c for c in cmds) == 1
    for st in ('AMD_all', 'ERM_all'):
        assert sum(f'finetune_retfound_OCTDL.sh {st} ' in c for c in cmds) == 4
        assert sum(f'finetune_retfound_OCTDL_smp.sh {st} SMP ' in c for c in cmds) == 1
        assert not any(f'finetune_retfound_Celldata.sh {st} ' in c for c in cmds)
    for model in ('timm_efficientnet-b4', 'resnet-50', 'vit-base-patch16-224', 'RETFound_mae'):
        assert sum(f' DME_binary_all_split {model} ' in c for c in cmds) == 1  # the models the driver would have submitted
    assert any(c.endswith('DME_binary_all_split timm_efficientnet-b4 timm_efficientnet-b4 5e-4 2 0.05 default OCT 0') for c in cmds)


def test_run_all_passes_seed_mode_through():
    cmds = [l for l in run_all('1952', 'train', SEED_MODE='train').stdout.splitlines() if l.startswith('CMD ')]
    assert cmds and all('[SEED=1952 MODE=train]' in c for c in cmds)


def test_run_all_job_names_are_unique_and_encode_mode_seed_and_kind():
    names = _names(run_all('1952', 'train'))
    assert len(names) == len(set(names)) == 43
    # OCTDL: DME, AMD, ERM (4 baselines + SAIL each); CellData (OCT2017): DME only (4 baselines)
    for st in ('DME_all', 'AMD_all', 'ERM_all'):
        assert f'ms-train-1952-tr-OCTDL-{st}-resnet-50' in names and f'ms-train-1952-tr-OCTDL-{st}-sail' in names
    assert sorted(n for n in names if '-Celldata-' in n) == sorted(
        f'ms-train-1952-tr-Celldata-DME_all-{m}' for m in ('RETFound_mae', 'resnet-50', 'vit-base-patch16-224', 'timm_efficientnet-b4'))
    assert _names(run_all('1952', 'train', OCTDL_STUDIES='DME_all')) == [n for n in names if '-AMD_all-' not in n and '-ERM_all-' not in n]
    assert run_all('1952', 'train', PUBLIC_DATASETS='DME_all').returncode != 0  # replaced: never silently ignored
    assert 'ms-split-1952-tr-base-DME_binary_all_split-resnet-50' in names
    assert 'ms-split-1952-tr-sail-AMD_all_split' in names and 'ms-split-1952-tr-enc-ERM_all_split' in names
    assert 'ms-train-1952-tr-OCTDL-DME_all-vit-base-patch16-224' in names  # public data always varies the training seed
    assert 'ms-train-1952-tr-OCTDL-DME_all-sail' in names
    # a UF split-mode run and a UF train-mode run of the same seed must not be mistaken for each other
    def uf(ns):
        return {n for n in ns if '-OCTDL-' not in n and '-Celldata-' not in n}
    train_mode = _names(run_all('1952', 'train', SEED_MODE='train'))
    assert uf(train_mode) and not uf(names) & uf(train_mode)
    assert all(n.startswith('ms-train-1952-') for n in train_mode if '-OCTDL-' in n or '-Celldata-' in n)


@pytest.mark.parametrize('args,mode', [(('42', 'train'), 'split'), (('0', 'train'), 'train'), (('42', 'eval'), 'split'),
                                       ((), 'split'), (('1952', 'bogus'), 'split')])
def test_run_all_refuses_original_seed_and_bad_args(args, mode):
    res = run_all(*args, SEED_MODE=mode)
    assert res.returncode != 0 and 'CMD ' not in res.stdout


def test_run_all_eval_skips_runs_without_checkpoints():
    res = run_all('1952', 'eval', DATASETS='NOPE_all_split')
    assert res.returncode == 0 and 'CMD ' not in res.stdout
    assert res.stderr.count('[skip] training not finished') == 6  # 4 baselines + SAIL + sail-enc: no job record, no log.txt


def test_run_all_eval_submits_baselines_and_smp_resume_matches_training_run():
    cmds = _cmds(run_all('1952', 'eval', CHECK_CKPT='0', DATASETS='DME_binary_all_split'))
    assert len(cmds) == 6
    assert all(c.startswith('sbatch [SEED=1952 MODE=split] ') for c in cmds)
    assert sum('baseline_multirun_XAI_eval_full.sh' in c for c in cmds) == 4
    assert any(c.endswith('DME_binary_all_split 2 timm_efficientnet-b4 timm_efficientnet-b4 380') for c in cmds)
    [smp] = [c for c in cmds if 'baseline_multirun_XAI_eval_smp.sh' in c]
    # the training run (SEED unset) writes <output_dir>/<task>checkpoint-best.pth: that is what the eval driver must be given
    [train] = dry_run('finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh', 'DME_binary_all_split', 'SMP', SEG_CKPT,
                      '5e-4', '2', '1e-4', 'default', 'OCT', '0', *SMP_ARGS)
    tokens = train.split()
    resume = f'{tokens[tokens.index("--output_dir") + 1]}/{tokens[tokens.index("--task") + 1]}checkpoint-best.pth'
    assert f' {resume} 512 fuse weighted_sum 0.5 decoder_to_encoder 9 pre -2 -1 head -1 conv ' in smp


def test_run_all_dry_run_lists_every_job_and_submits_nothing():
    res = run_all('1952', 'train', DRY_RUN='1')
    jobs = [l for l in res.stdout.splitlines() if l.startswith('SEED=1952 SEED_MODE=split sbatch --job-name=ms-')]
    assert res.returncode == 0 and 'CMD ' not in res.stdout  # nothing was handed to sbatch
    assert len(jobs) == 43
    assert '43 submitted (dry run) (0 of them rerun' in res.stdout and '0 already done, 0 already queued/running, 0 not ready' in res.stdout


ENC_ARGS = ('enc', 'weighted_sum', '0.5', 'decoder_to_encoder', '0', 'pre', '-1', '-1', 'conv', 'scalar')


def run_tmp(*args, slurm=False, **extra):
    return subprocess.run(['bash', '-c', ENV_STUBS + (SLURM_STUBS if slurm else '') + 'bash "$@"', 'tmp',
                           'multiseed_sail_enc_tmp.sh', *args],
                          cwd=REPO, env=_env(**extra), capture_output=True, text=True)


def test_sail_enc_tmp_train_submits_only_sail_enc():
    res = run_tmp('1952', 'train')
    cmds = _cmds(res)
    assert res.returncode == 0 and len(cmds) == 4  # one training job per UF dataset, nothing else
    assert all(c.startswith('sbatch [SEED=1952 MODE=split] finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh ')
               and f' {SEG_CKPT} 5e-4 2 1e-4 default OCT 0 ' + ' '.join(ENC_ARGS) in c and 'baseline_multirun' not in c
               for c in cmds)
    assert [c.split()[4] for c in cmds] == ['DME_binary_all_split', 'AMD_all_split', 'Glaucoma_binary_all_split', 'ERM_all_split']


def test_run_all_only_sail_enc_matches_tmp_script():
    assert _cmds(run_all('1952', 'train', ONLY='sail-enc')) == _cmds(run_tmp('1952', 'train'))
    assert len(_cmds(run_all('1952', 'train'))) == 43  # default still runs everything


def test_sail_enc_eval_resumes_the_training_run_dir_and_uses_rise():
    cmds = _cmds(run_tmp('1952', 'eval', CHECK_CKPT='0', DATASETS='DME_binary_all_split'))
    [cmd] = cmds
    assert cmd.startswith('sbatch [SEED=1952 MODE=split] finetune_retfound_UFbenchmark_v5_eval_smp_full.sh DME_binary_all_split SMP ')
    [train] = dry_run('finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh', 'DME_binary_all_split', 'SMP', SEG_CKPT,
                      '5e-4', '2', '1e-4', 'default', 'OCT', '0', *ENC_ARGS, seed=1952)
    tokens = train.split()
    # main_finetune_smp.py appends the seed suffix to --task (util.multiseed), which names the output dir
    resume = f'{tokens[tokens.index("--output_dir") + 1]}/{tokens[tokens.index("--task") + 1].rstrip("/")}{seed_suffix(1952, 0, 0)}'
    # KDD_rise_enceval.sh argument order: RESUME 2 512 rise 1024 <thickness dir> enc ... head -1 conv
    assert f' {resume}/checkpoint-best.pth 2 512 rise 1024 /orange/ruogu.fang/tienyuchang/IRB2024_OCT_thickness/Data/ '            'enc weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 head -1 conv' in cmd
    assert cmd.endswith('head -1 conv')  # no extra flags: the training run carries none


def test_sail_enc_eval_one_job_per_xai_method_and_skips_missing_checkpoint():
    cmds = _cmds(run_tmp('1952', 'eval', CHECK_CKPT='0', DATASETS='DME_binary_all_split', SAIL_ENC_XAI='rise hirescam'))
    assert [c.split(' 2 512 ')[1].split()[0] for c in cmds] == ['rise', 'hirescam']
    res = run_tmp('1952', 'eval', DATASETS='NOPE_all_split')
    assert res.returncode == 0 and 'CMD ' not in res.stdout and res.stderr.count('[skip] training not finished') == 1


def test_run_all_rejects_unknown_only():
    res = run_all('1952', 'train', ONLY='bogus')
    assert res.returncode != 0 and 'CMD ' not in res.stdout


# sail-res: the SMP_ARGS configuration with enc_idx / dec_idx / size_match replaced per variant
RES = {'r1-16': ('-2', '-1', 'pool16'), 'r1-8': ('-2', '-1', 'pool8'),
       'r2-16': ('-1', '-1', 'decoder_to_encoder'), 'r2-8': ('-1', '-1', 'pool8')}


def res_args(tag, alpha_type=True):
    enc, dec, size = RES[tag]
    a = list(SMP_ARGS)
    a[3], a[6], a[7] = size, enc, dec
    return a if alpha_type else a[:9] + a[10:]  # the public SMP scripts take no alpha-type argument


def run_res(*args, slurm=False, **extra):
    return subprocess.run(['bash', '-c', ENV_STUBS + (SLURM_STUBS if slurm else '') + 'bash "$@"', 'res',
                           'multiseed_sail_resolution.sh', *args],
                          cwd=REPO, env=_env(**extra), capture_output=True, text=True)


def _out_dir(cmd):
    tokens = cmd.split()
    return f'{tokens[tokens.index("--output_dir") + 1]}/{tokens[tokens.index("--task") + 1].rstrip("/")}'


@pytest.mark.parametrize('seed,tag,pub_tag,job_seed', [('42', 'orig', 'orig', ''), ('1952', 'split-1952', 'train-1952', '1952')])
def test_sail_res_train_submits_every_variant_on_uf_octdl_and_celldata(seed, tag, pub_tag, job_seed):
    res = run_res('train', seed)
    cmds, names = _cmds(res), _names(res)
    # 4 variants x (4 UF + 3 OCTDL + 1 CellData studies)
    assert res.returncode == 0 and len(cmds) == len(set(names)) == 4 * 8
    assert all(c.startswith(f'sbatch [SEED={job_seed} MODE=split] ') for c in cmds)  # the original run: SEED unset
    for v in RES:
        uf = [c for c, n in zip(cmds, names) if n.startswith(f'ms-{tag}-tr-res-{v}-') and n.endswith('_split')]
        assert len(uf) == 4 and all(c.endswith(f' {SEG_CKPT} 5e-4 2 1e-4 default OCT 0 ' + ' '.join(res_args(v))) for c in uf)
        for pub, studies in (('OCTDL', ('DME_all', 'AMD_all', 'ERM_all')), ('Celldata', ('DME_all',))):
            for st in studies:
                [c] = [c for c, n in zip(cmds, names) if n == f'ms-{pub_tag}-tr-res-{v}-{pub}-{st}']
                assert f'finetune_retfound_{pub}_smp.sh {st} SMP {SEG_CKPT} 1e-4 2 1e-4 default OCT 0 ' in c
                assert c.endswith(' '.join(res_args(v, alpha_type=False)))
    assert len(_cmds(run_all('1952', 'train'))) == 43  # never part of ONLY=all


def test_sail_res_original_run_trains_without_seed_flags():
    [uf] = dry_run('finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh', 'DME_binary_all_split', 'SMP', SEG_CKPT,
                   '5e-4', '2', '1e-4', 'default', 'OCT', '0', *res_args('r1-8'))
    assert '/split/tune8-eval2/' in uf and '--split_seed' not in uf and '--smp_size_match pool8 ' in uf
    [pub] = dry_run('finetune_retfound_OCTDL_smp.sh', 'DME_all', 'SMP', SEG_CKPT, '1e-4', '2', '1e-4', 'default', 'OCT',
                    '0', *res_args('r2-8', alpha_type=False))
    assert '--seed' not in pub and '--enc_idx -1 --dec_idx -1' in pub


XAI3 = ['gradcamv2', 'hirescam', 'gradcam++']  # RES_XAI default (Grad-CAM, HiResCAM, Grad-CAM++)


def _dry_jobs(res):
    """DRY_RUN=1 job lines of submit(): '<env> sbatch --job-name=<name> <script> ...'"""
    return [l for l in res.stdout.splitlines() if ' sbatch --job-name=ms-' in l]


def test_sail_res_eval_is_one_slurm_job_per_xai_method_on_the_trained_checkpoints():
    res = run_res('eval', '1952', CHECK_CKPT='0', RES_VARIANTS='r2-8:-1:-1:pool8',
                  DATASETS='DME_binary_all_split', RES_OCTDL_STUDIES='DME_all', RES_CELLDATA_STUDIES=' ')
    cmds, names = _cmds(res), _names(res)
    assert names == [f'ms-split-1952-ev-res-r2-8-DME_binary_all_split-{x}' for x in XAI3] + \
        [f'ms-train-1952-ev-res-r2-8-OCTDL-DME_all-{x}' for x in XAI3]
    uf, octdl = cmds[:3], cmds[3:]
    [train] = dry_run('finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh', 'DME_binary_all_split', 'SMP', SEG_CKPT,
                      '5e-4', '2', '1e-4', 'default', 'OCT', '0', *res_args('r2-8'), seed=1952)
    ckpt = f'{_out_dir(train)}{seed_suffix(1952, 0, 0)}/checkpoint-best.pth'  # main_finetune_smp.py adds -s1952
    for c, x in zip(uf, XAI3):
        assert c.startswith('sbatch [SEED=1952 MODE=split] finetune_retfound_UFbenchmark_v5_eval_smp_full.sh DME_binary_all_split SMP ')
        assert c.endswith(f' {ckpt} 2 512 {x} 1024 /orange/ruogu.fang/tienyuchang/IRB2024_OCT_thickness/Data/ fuse weighted_sum '
                          '0.5 pool8 9 pre -1 -1 head -1 conv --seg_mask --smp_learnable_alpha')
    [ptrain] = dry_run('finetune_retfound_OCTDL_smp.sh', 'DME_all', 'SMP', SEG_CKPT, '1e-4', '2', '1e-4', 'default',
                       'OCT', '0', *res_args('r2-8', alpha_type=False), seed=1952)
    pckpt = f'{_out_dir(ptrain)}{seed_suffix(42, 1952, 0)}/checkpoint-best.pth'  # main_finetune_smp.py adds -seed1952
    for c, x in zip(octdl, XAI3):
        assert c.startswith('sbatch [SEED=1952 MODE=train] finetune_retfound_OCTDL_eval.sh DME_all SMP ')
        assert f' {pckpt} 2 512 {x} 1024 ' in c and c.endswith(' head -1 conv --seg_mask --smp_learnable_alpha --smp_alpha_type scalar')
    # the public eval jobs get XAI_ONLY=<method>, the UF ones run the method given as their argument
    jobs = _dry_jobs(run_res('eval', '1952', CHECK_CKPT='0', DRY_RUN='1', RES_VARIANTS='r2-8:-1:-1:pool8',
                             DATASETS='DME_binary_all_split', RES_OCTDL_STUDIES='DME_all', RES_CELLDATA_STUDIES=' '))
    assert ['XAI_ONLY=' in j for j in jobs] == [False] * 3 + [True] * 3
    assert all(f'XAI_ONLY={x} sbatch --job-name=ms-train-1952-ev-res-r2-8-OCTDL-DME_all-{x} ' in j for j, x in zip(jobs[3:], XAI3))


@pytest.mark.parametrize('script', ['finetune_retfound_OCTDL_eval.sh', 'finetune_retfound_Celldata_eval.sh'])
def test_public_eval_xai_only_runs_one_method(script):
    args = ('DME_all', 'SMP', SEG_CKPT, 'ckpt.pth', '2', '512', 'hirescam', '1024', 'masks/')
    xai = lambda cmds: [c.split('--xai ')[1].split()[0] for c in cmds]
    assert xai(dry_run(script, *args)) == ['hirescam', 'gradcamv2', 'gradcam++']  # unchanged without XAI_ONLY
    assert xai(dry_run(script, *args, XAI_ONLY='rise')) == ['rise']


def test_sail_res_rise_is_opt_in():
    names = _names(run_res('eval', '1952', CHECK_CKPT='0', RES_VARIANTS='r2-8:-1:-1:pool8', DATASETS='DME_binary_all_split',
                           RES_OCTDL_STUDIES=' ', RES_CELLDATA_STUDIES=' ', RES_XAI='gradcamv2 hirescam gradcam++ rise'))
    assert [n.rsplit('-', 1)[1] for n in names] == XAI3 + ['rise']


def test_sail_res_transfer_and_lesion():
    res = run_res('transfer', '1952', CHECK_CKPT='0')
    xf, names = _cmds(res), _names(res)
    # (DME -> OCTDL + CellData, AMD -> OCTDL, ERM -> OCTDL, Glaucoma -> none) x 4 variants x 3 XAI methods, one job each
    assert len(xf) == len(set(names)) == 4 * 4 * 3 and all(c.endswith('--smp_alpha_type scalar --no_save_heatmaps') for c in xf)
    assert sorted(n.rsplit('-', 1)[1] for n in names if '-r1-8-DME_binary_all_split-OCTDL-' in n) == sorted(XAI3)
    assert all(f'-s1952/checkpoint-best.pth 2 512 {n.rsplit("-", 1)[1]} ' in c for c, n in zip(xf, names))
    la = _cmds(run_res('lesion', '42', CHECK_CKPT='0'))
    assert [c.split()[4] for c in la] == [f'OCTDL_DME-res-{v}' for v in RES]  # one --task label per variant
    assert all('run_xai_layermap_bs_octdl_testset.sh' in c and '-seed' not in c for c in la)


def test_sail_res_defaults_to_the_original_run_then_other_seeds_in_order():
    assert _names(run_res('train', DATASETS='DME_binary_all_split', RES_OCTDL_STUDIES=' ', RES_CELLDATA_STUDIES=' ')) == \
        [f'ms-orig-tr-res-{v}-DME_binary_all_split' for v in RES]
    names = _names(run_res('train', '42 1952', DATASETS='DME_binary_all_split', RES_OCTDL_STUDIES=' ', RES_CELLDATA_STUDIES=' '))
    assert [n.split('-tr-')[0] for n in names] == ['ms-orig'] * 4 + ['ms-split-1952'] * 4
    assert run_res('bogus').returncode != 0


UF1 = dict(DATASETS='DME_binary_all_split', OCTDL_STUDIES=' ', CELLDATA_STUDIES=' ')  # one UF dataset, no public data: 6 train jobs
TR = [f'ms-split-1952-tr-base-DME_binary_all_split-{m}' for m in
      ('RETFound_mae', 'resnet-50', 'vit-base-patch16-224', 'timm_efficientnet-b4')]
TR += ['ms-split-1952-tr-sail-DME_binary_all_split', 'ms-split-1952-tr-enc-DME_binary_all_split']


def sacct_rows(items, workdir):
    """'name' -> a COMPLETED attempt, 'name:STATE' -> an attempt in that state; later items are newer (higher job id)"""
    rows = []
    for i, item in enumerate(items):
        name, _, state = item.partition(':')
        rows.append(f'{name}|{state or "COMPLETED"}|{1000 + i}|{workdir}')
    return rows


def slurm_env(tmp_path, squeue=(), sacct=(), workdir='/nonexistent'):
    return dict(FAKE_SQUEUE='\n'.join(squeue), FAKE_SACCT='\n'.join(sacct_rows(sacct, workdir)),
                FAKE_STATE=str(tmp_path / 'queue.txt'))


def test_sail_res_max_slurm_stops_the_seed_loop_then_a_rerun_finishes_without_duplicates(tmp_path):
    seeds = '42 1952 5235'
    first = run_res('train', seeds, slurm=True, MAX_SLURM='40', **slurm_env(tmp_path))
    names = _names(first)
    # seed 42: all 32 trainings (queue 32 < 40); seed 1952: 8 more, then the limit; seed 5235 is not started
    assert first.returncode == 0 and len(names) == 40 and len(set(names)) == 40
    assert sum(n.startswith('ms-orig-') for n in names) == 32 and not any('5235' in n for n in names)
    assert '=== sail-res train, seed 5235 ===' not in first.stdout
    assert '40 submitted' in first.stdout
    assert '24 left at seed 1952, seeds not started: 5235: MAX_SLURM=40 reached' in first.stdout
    # later: those 40 COMPLETED, the queue is empty -> the rerun submits only what is left, up to the limit again
    (tmp_path / 'second').mkdir()
    second = run_res('train', seeds, slurm=True, MAX_SLURM='40', **slurm_env(tmp_path / 'second', sacct=names))
    rest = _names(second)
    assert second.returncode == 0 and not set(rest) & set(names)
    assert len(rest) == 40 and '16 left at seed 5235' in second.stdout and '40 skipped (done)' in second.stdout
    (tmp_path / 'third').mkdir()
    third = run_res('train', seeds, slurm=True, MAX_SLURM='40', **slurm_env(tmp_path / 'third', sacct=names + rest))
    assert len(_names(third)) == 16 and 'left' not in third.stdout
    assert len(set(names + rest + _names(third))) == 3 * 32


def test_sail_res_max_slurm_dry_run_counts_across_seeds(tmp_path):
    res = run_res('train', '42 1952 5235', slurm=True, DRY_RUN='1', MAX_SLURM='40', **slurm_env(tmp_path))
    jobs = [l for l in res.stdout.splitlines() if ' sbatch --job-name=ms-' in l]
    assert res.returncode == 0 and len(jobs) == 40 and not (tmp_path / 'queue.txt').exists()
    assert '40 submitted' in res.stdout and '(DRY_RUN=1)' in res.stdout and 'seeds not started: 5235' in res.stdout


def test_sail_res_rejects_bad_max_slurm_seeds_and_stage():
    for args, extra in ((('train',), {'MAX_SLURM': 'many'}), (('train', '42 x'), {}), (('test',), {}),
                        (('train', ' '), {})):
        res = run_res(*args, **extra)
        assert res.returncode != 0 and 'CMD ' not in res.stdout and '===' not in res.stdout


def test_run_all_resume_skips_completed_and_queued_jobs(tmp_path):
    env = slurm_env(tmp_path, squeue=[TR[5]], sacct=[TR[1], TR[4]])
    res = run_all('1952', 'train', slurm=True, **env, **UF1)
    assert res.returncode == 0 and _names(res) == [TR[0], TR[2], TR[3]]
    assert res.stderr.count('[skip] already done') == 2 and res.stderr.count('[skip] already queued/running') == 1
    assert '3 submitted (0 of them rerun' in res.stdout and '2 already done, 1 already queued' in res.stdout
    # RERUN_DONE=1 resubmits the completed ones, but never what is still queued/running
    (tmp_path / 'again').mkdir()
    env = slurm_env(tmp_path / 'again', squeue=[TR[5]], sacct=[TR[1], TR[4]])
    res = run_all('1952', 'train', slurm=True, RERUN_DONE='1', **env, **UF1)
    assert _names(res) == TR[:5]


def test_run_all_resume_ignores_jobs_of_other_seeds_and_modes(tmp_path):
    other = [n.replace('1952', '5235') for n in TR] + [n.replace('split', 'train') for n in TR]
    res = run_all('1952', 'train', slurm=True, **slurm_env(tmp_path, squeue=other, sacct=other), **UF1)
    assert _names(res) == TR and 'already' not in res.stderr


def test_run_all_max_slurm_stops_then_a_rerun_finishes_without_duplicates(tmp_path):
    first = run_all('1952', 'train', slurm=True, MAX_SLURM='5', **slurm_env(tmp_path, squeue=['x1', 'x2', 'x3']), **UF1)
    assert _names(first) == TR[:2]  # 3 jobs already queued + 2 submitted = 5
    assert '[limit] 5 jobs in the queue >= MAX_SLURM=5' in first.stderr
    assert '2 submitted' in first.stdout and '4 left: MAX_SLURM=5 reached, rerun to continue' in first.stdout
    # later: the other jobs finished, the two submitted ones COMPLETED -> the rerun submits only the remaining four
    (tmp_path / 'second').mkdir()
    second = run_all('1952', 'train', slurm=True, MAX_SLURM='5', **slurm_env(tmp_path / 'second', sacct=TR[:2]), **UF1)
    assert _names(second) == TR[2:] and 'left' not in second.stdout
    assert sorted(_names(first) + _names(second)) == sorted(TR)


def test_run_all_max_slurm_counts_what_a_dry_run_would_submit(tmp_path):
    res = run_all('1952', 'train', slurm=True, DRY_RUN='1', MAX_SLURM='2', **slurm_env(tmp_path), **UF1)
    jobs = [l for l in res.stdout.splitlines() if l.startswith('SEED=1952 SEED_MODE=split sbatch --job-name=')]
    assert len(jobs) == 2 and '2 submitted (dry run)' in res.stdout and '4 left' in res.stdout
    assert not (tmp_path / 'queue.txt').exists()  # nothing really submitted
    unlimited = run_all('1952', 'train', slurm=True, DRY_RUN='1', **slurm_env(tmp_path, squeue=['x'] * 50), **UF1)
    assert '6 submitted (dry run)' in unlimited.stdout  # MAX_SLURM unset = no limit


def test_run_all_rejects_a_bad_max_slurm_and_warns_without_slurm():
    res = run_all('1952', 'train', MAX_SLURM='many')
    assert res.returncode != 0 and 'CMD ' not in res.stdout
    res = run_all('1952', 'train', MAX_SLURM='3', **UF1)  # no squeue/sacct on this machine: warn, do not guess
    assert res.returncode == 0 and 'squeue/sacct not found' in res.stderr and len(_cmds(res)) == 6


def _enc_checkpoint(root, last_epoch=99):
    """where the training run of sail-enc (seed 1952, split mode) leaves checkpoint-best.pth and log.txt, under a fake
    results root; log.txt ends at last_epoch (99 = the run reached its 100th epoch; None = no log.txt)"""
    [train] = dry_run('finetune_retfound_UFbenchmark_irb2024v5_smp_full.sh', 'DME_binary_all_split', 'SMP', SEG_CKPT,
                      '5e-4', '2', '1e-4', 'default', 'OCT', '0', *ENC_ARGS, seed=1952)
    tokens = train.split()
    run_dir = os.path.join(root, tokens[tokens.index('--task') + 1].rstrip('/') + seed_suffix(1952, 0, 0))
    os.makedirs(run_dir)
    open(os.path.join(run_dir, 'checkpoint-best.pth'), 'w').close()
    if last_epoch is not None:  # one json line per epoch, as main_finetune_smp.py writes it
        with open(os.path.join(run_dir, 'log.txt'), 'w') as f:
            for epoch in (0, last_epoch):
                f.write('{"train_loss": 0.5, "epoch": %d, "n_parameters": 1}\n' % epoch)


def test_run_all_eval_waits_while_the_training_job_is_running(tmp_path):
    results = tmp_path / 'results'
    _enc_checkpoint(str(results))
    env = dict(MODEL_DIR=str(results), **UF1)
    running = run_tmp('1952', 'eval', slurm=True, **env, **slurm_env(tmp_path, squeue=[TR[5]]))
    assert not _cmds(running) and '[skip] training still queued/running: ' + TR[5] in running.stderr
    # checkpoint-best.pth exists after the first epoch, so the checkpoint alone must not be enough
    (tmp_path / 'idle').mkdir()
    finished = run_tmp('1952', 'eval', slurm=True, **env, **slurm_env(tmp_path / 'idle'))
    assert _names(finished) == ['ms-split-1952-ev-enc-DME_binary_all_split-rise']
    (tmp_path / 'forced').mkdir()
    forced = run_tmp('1952', 'eval', slurm=True, CHECK_CKPT='0', **env, **slurm_env(tmp_path / 'forced', squeue=[TR[5]]))
    assert _names(forced) == ['ms-split-1952-ev-enc-DME_binary_all_split-rise']


def test_run_all_eval_resume_skips_completed_eval_jobs(tmp_path):
    env = slurm_env(tmp_path, sacct=['ms-split-1952-ev-base-DME_binary_all_split-resnet-50'])
    res = run_all('1952', 'eval', slurm=True, CHECK_CKPT='0', **env, **UF1)
    assert len(_names(res)) == 5 and 'ms-split-1952-ev-base-DME_binary_all_split-resnet-50' not in _names(res)
    assert '[skip] already done (unverified: no job log found): ms-split-1952-ev-base-DME_binary_all_split-resnet-50' in res.stderr


def test_run_all_resubmits_cancelled_and_failed_runs_and_says_why(tmp_path):
    states = ['CANCELLED by 12345', 'OUT_OF_MEMORY', 'FAILED', 'TIMEOUT', 'NODE_FAIL']
    sacct = [f'{name}:{state}' for name, state in zip(TR, states)] + [TR[5]]
    res = run_all('1952', 'train', slurm=True, **slurm_env(tmp_path, sacct=sacct), **UF1)
    assert res.returncode == 0 and _names(res) == TR[:5]
    for name, state in zip(TR, ['CANCELLED', 'OUT_OF_MEMORY', 'FAILED', 'TIMEOUT', 'NODE_FAIL']):
        assert f'[resume] {name}: last attempt {state} -> resubmitting' in res.stderr
    assert '5 submitted (5 of them rerun' in res.stdout and '1 already done' in res.stdout


def test_run_all_any_completed_attempt_counts_and_the_newest_failure_is_reported(tmp_path):
    sacct = [f'{TR[0]}:FAILED', TR[0],  # failed, then a rerun completed: done
             f'{TR[1]}:FAILED', f'{TR[1]}:CANCELLED']  # two failures: the newest state is the one reported
    res = run_all('1952', 'train', slurm=True, **slurm_env(tmp_path, sacct=sacct), **UF1)
    assert TR[0] not in _names(res) and TR[1] in _names(res)
    assert f'[skip] already done: {TR[0]}' in res.stderr
    assert f'[resume] {TR[1]}: last attempt CANCELLED -> resubmitting' in res.stderr


def test_run_all_a_resubmission_held_back_by_max_slurm_is_not_counted_as_resumed(tmp_path):
    env = slurm_env(tmp_path, squeue=['x1', 'x2'], sacct=[f'{TR[0]}:CANCELLED', f'{TR[1]}:FAILED'])
    res = run_all('1952', 'train', slurm=True, MAX_SLURM='3', **env, **UF1)
    assert _names(res) == [TR[0]] and res.stderr.count('[resume]') == 1
    assert '1 submitted (1 of them rerun' in res.stdout and '5 left' in res.stdout


def _eval_log(tmp_path, name, finished):
    """the job log of a COMPLETED eval job with `finished` XAI evaluations in it (None = no log file)"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    workdir = tmp_path / 'workdir'
    workdir.mkdir(exist_ok=True)
    log = workdir / f'{name}.1000.out'
    if finished is None:
        log.unlink(missing_ok=True)
    else:
        log.write_text('start\n' + 'XAI Evaluation time 0:12:34\n' * finished + 'end\n')
    return slurm_env(tmp_path, sacct=[name], workdir=workdir.as_posix())


def test_run_all_eval_job_that_completed_but_lost_a_method_is_rerun(tmp_path):
    name = 'ms-split-1952-ev-base-DME_binary_all_split-resnet-50'  # a driver job: 3 XAI methods inside
    res = run_all('1952', 'eval', slurm=True, CHECK_CKPT='0', **_eval_log(tmp_path / 'a', name, 2), **UF1)
    assert name in _names(res)  # exit code 0 only reflects the last method: 2 of 3 is not finished
    assert f'[resume] {name}: job COMPLETED but only 2/3 XAI evaluations finished in ' in res.stderr
    res = run_all('1952', 'eval', slurm=True, CHECK_CKPT='0', **_eval_log(tmp_path / 'b', name, 3), **UF1)
    assert name not in _names(res) and f'[skip] already done: {name}' in res.stderr
    res = run_all('1952', 'eval', slurm=True, CHECK_CKPT='0', **_eval_log(tmp_path / 'c', name, None), **UF1)
    assert name not in _names(res) and f'[skip] already done (unverified: no job log found): {name}' in res.stderr


def test_run_all_sail_enc_eval_is_one_xai_method_per_job(tmp_path):
    name = 'ms-split-1952-ev-enc-DME_binary_all_split-rise'
    env = _eval_log(tmp_path / 'a', name, 0)
    res = run_tmp('1952', 'eval', slurm=True, CHECK_CKPT='0', **env, **UF1)
    assert _names(res) == [name] and f'[resume] {name}: job COMPLETED but only 0/1 XAI evaluations' in res.stderr
    res = run_tmp('1952', 'eval', slurm=True, CHECK_CKPT='0', **_eval_log(tmp_path / 'b', name, 1), **UF1)
    assert not _names(res)


def test_run_all_eval_never_uses_a_cancelled_or_half_trained_model(tmp_path):
    enc = TR[5]
    base = dict(**UF1)
    cases = {  # (last logged epoch, sacct) -> what eval does
        'cancelled': (99, [f'{enc}:CANCELLED'], 'last attempt of ' + enc + ' was CANCELLED (rerun the train stage)'),
        'failed after the last epoch': (99, [f'{enc}:FAILED'], 'was FAILED'),
        'no job record, log stops early': (30, [], 'no job record for ' + enc + ' and log.txt stops at epoch 30 of 100'),
        'no job record, no log': (None, [], 'no log.txt in'),
    }
    for i, (label, (last_epoch, sacct, message)) in enumerate(cases.items()):
        root = tmp_path / f'c{i}'
        _enc_checkpoint(str(root), last_epoch)  # checkpoint-best.pth exists in every case
        res = run_tmp('1952', 'eval', slurm=True, MODEL_DIR=str(root), **slurm_env(root, sacct=sacct), **base)
        assert not _cmds(res) and message in res.stderr, label
    # a COMPLETED training job is enough on its own; so is a legacy run whose log.txt reached the last epoch
    for i, (last_epoch, sacct) in enumerate([(None, [enc]), (99, [])]):
        root = tmp_path / f'k{i}'
        _enc_checkpoint(str(root), last_epoch)
        res = run_tmp('1952', 'eval', slurm=True, MODEL_DIR=str(root), **slurm_env(root, sacct=sacct), **base)
        assert _names(res) == ['ms-split-1952-ev-enc-DME_binary_all_split-rise']


P_TRAIN, P_SMP, P_EVAL = 'RETFound_MAE', 'RETFound_MAE_XAI', 'RETFound_MAE_XAI_Evaluation'


def wb_env(train=None, smp=None, ev=None, fail=False):
    """env that turns the wandb lookup on, with fake tables {key: status} for the three projects"""
    def table(rows):
        return '\n'.join(f'{key}\t{status}' for key, status in (rows or {}).items())
    env = dict(WANDB_CHECK='1', WANDB_STATUS_CMD='fake_wandb', FAKE_WANDB_RETFound_MAE=table(train),
               FAKE_WANDB_RETFound_MAE_XAI=table(smp), FAKE_WANDB_RETFound_MAE_XAI_Evaluation=table(ev))
    if fail:
        env['FAKE_WANDB_FAIL'] = '1'
    return env


@functools.lru_cache(maxsize=None)
def _train_wandb_names():
    """job name -> (wandb project, wandb run name): run every training script the way the train stage submits it and
    apply the --task suffix like main_finetune*.py does, so the shell's own name templates are checked against it"""
    res = run_all('1952', 'train')
    names = {}
    for name, cmd in zip(_names(res), _cmds(res)):
        _, _, _, script, *args = cmd.split()
        [launch] = dry_run(script, *args, seed=1952)
        toks = launch.split()
        smp = 'main_finetune_smp.py' in toks
        default_seed = 42 if smp else 0

        def flag(f, default):
            return int(toks[toks.index(f) + 1]) if f in toks else default
        task = apply_seed_suffix(toks[toks.index('--task') + 1], flag('--split_seed', 42), flag('--seed', default_seed),
                                 default_seed)
        names[name] = (P_SMP if smp else P_TRAIN, task.rstrip('/'))
    return names


def wb_tables(job_status):
    """{job name: status} -> train/smp tables of fake wandb, using the run names the training scripts really produce"""
    train, smp = {}, {}
    for job, status in job_status.items():
        project, name = _train_wandb_names()[job]
        (smp if project == P_SMP else train)[name + '/'] = status
    return dict(train=train, smp=smp)


def _xai_runs(res):
    """eval job name -> [(resume, xai, data_path)] exactly as the eval runs record them: run each eval command the stage
    submitted (with the SEED/SEED_MODE it was submitted with) and read --resume/--xai/--data_path of every python call"""
    runs = {}
    for name, cmd in zip(_names(res), _cmds(res)):
        seed, mode = re.match(r'sbatch \[SEED=(\S*) MODE=(\S*)\] ', cmd).groups()
        _, _, _, script, *args = cmd.split()
        runs[name] = [tuple(re.search(rf'--{flag} (\S+)', line).group(1) for flag in ('resume', 'xai', 'data_path'))
                      for line in dry_run(script, *args, seed=seed, mode=mode) if 'main_XAI_evaluation.py' in line]
    return runs


@functools.lru_cache(maxsize=None)
def _eval_runs():
    return _xai_runs(run_all('1952', 'eval', CHECK_CKPT='0', **UF1))


@functools.lru_cache(maxsize=None)
def _transfer_runs():
    return _xai_runs(run_all('1952', 'transfer', CHECK_CKPT='0'))


def ev_table(job_status, runs=None):
    """{eval job: status} or {eval job: {xai: status}} -> the fake eval table keyed by checkpoint|method|data_path"""
    runs = runs or {**_eval_runs(), **_transfer_runs()}
    rows = {}
    for job, status in job_status.items():
        for resume, xai, data_path in runs[job]:
            rows[f'{resume}|{xai}|{data_path}'] = status[xai] if isinstance(status, dict) else status
    return rows


def test_wandb_run_names_in_the_shell_match_what_the_training_scripts_produce():
    names = _train_wandb_names()
    assert len(names) == 43 and len({n for _, n in names.values()}) == 43
    res = run_all('1952', 'train', **wb_env(**wb_tables({job: 'finished' for job in names})))
    assert res.returncode == 0 and not _names(res)  # every one of the 43 recognized as finished
    assert res.stderr.count('[skip] already done (wandb: finished)') == 43 and 'warning' not in res.stderr
    assert '0 submitted (0 of them rerun' in res.stdout and '43 already done' in res.stdout


def test_wandb_eval_keys_match_the_checkpoint_and_method_the_eval_runs_record():
    runs = _eval_runs()
    assert len(runs) == 6 and sorted(len(v) for v in runs.values()) == [1, 3, 3, 3, 3, 3]
    assert len(runs['ms-split-1952-ev-base-DME_binary_all_split-resnet-50']) == 3  # a driver: 3 XAI methods
    assert len(runs['ms-split-1952-ev-enc-DME_binary_all_split-rise']) == 1
    res = run_all('1952', 'eval', CHECK_CKPT='0', **UF1, **wb_env(ev=ev_table({job: 'finished' for job in runs})))
    assert res.returncode == 0 and not _names(res) and res.stderr.count('[skip] already done (wandb: finished)') == 6


def test_wandb_resubmits_runs_that_crashed_or_never_started_and_skips_finished_ones():
    def job(m):
        return f'ms-split-1952-tr-base-DME_binary_all_split-{m}'
    status = {job('RETFound_mae'): 'finished', job('resnet-50'): 'crashed', job('vit-base-patch16-224'): 'killed'}
    res = run_all('1952', 'train', **UF1, **wb_env(**wb_tables(status)))  # no SLURM info at all: old submissions
    assert _names(res) == [job('resnet-50'), job('vit-base-patch16-224'), job('timm_efficientnet-b4'),
                           'ms-split-1952-tr-sail-DME_binary_all_split', 'ms-split-1952-tr-enc-DME_binary_all_split']
    assert f'[resume] {job("resnet-50")}: wandb run(s) not finished (crashed) -> resubmitting' in res.stderr
    assert f'[resume] {job("vit-base-patch16-224")}: wandb run(s) not finished (killed) -> resubmitting' in res.stderr
    assert f'[skip] already done (wandb: finished): {job("RETFound_mae")}' in res.stderr
    assert '5 submitted (2 of them rerun' in res.stdout


def test_wandb_beats_slurm_both_ways(tmp_path):
    def job(m):
        return f'ms-split-1952-tr-base-DME_binary_all_split-{m}'
    tables = wb_tables({job('RETFound_mae'): 'crashed', job('resnet-50'): 'finished'})
    sacct = [job('RETFound_mae'), f'{job("resnet-50")}:CANCELLED']  # SLURM says the opposite of wandb
    res = run_all('1952', 'train', slurm=True, **slurm_env(tmp_path, sacct=sacct), **UF1, **wb_env(**tables))
    assert job('RETFound_mae') in _names(res) and job('resnet-50') not in _names(res)
    assert (f'[resume] {job("RETFound_mae")}: wandb run(s) not finished (crashed), SLURM job completed '
            '-> resubmitting') in res.stderr
    assert f'[skip] already done (wandb: finished): {job("resnet-50")}' in res.stderr


def test_wandb_without_any_run_falls_back_to_slurm_and_warns(tmp_path):
    name = 'ms-split-1952-tr-base-DME_binary_all_split-resnet-50'
    res = run_all('1952', 'train', slurm=True, **slurm_env(tmp_path, sacct=[name]), **UF1, **wb_env())
    assert name not in _names(res)
    assert ('[skip] already done [warning: no wandb run found, so aggregate_multiseed.py will not see it]: '
            + name) in res.stderr


def test_wandb_unavailable_is_reported_once_per_project_and_slurm_decides(tmp_path):
    name = 'ms-split-1952-tr-base-DME_binary_all_split-resnet-50'
    res = run_all('1952', 'train', slurm=True, **slurm_env(tmp_path, sacct=[name]), **UF1, **wb_env(fail=True))
    assert name not in _names(res) and len(_names(res)) == 5
    for project in (P_TRAIN, P_SMP):
        message = f'wandb status of {project} unavailable (wandb query failed: no login): using SLURM state only'
        assert res.stderr.count(message) == 1
    assert 'warning: no wandb run' not in res.stderr  # unknown is not the same as "no run"


def test_wandb_rerun_done_resubmits_finished_runs():
    job = 'ms-split-1952-tr-base-DME_binary_all_split-resnet-50'
    res = run_all('1952', 'train', RERUN_DONE='1', **UF1, **wb_env(**wb_tables({job: 'finished'})))
    assert job in _names(res) and len(_names(res)) == 6


def test_wandb_eval_driver_with_a_missing_or_crashed_method_is_rerun_as_a_whole():
    job = 'ms-split-1952-ev-base-DME_binary_all_split-resnet-50'
    ev = ev_table({job: {'hirescam': 'finished', 'gradcam++': 'finished', 'gradcamv2': 'crashed'}})
    res = run_all('1952', 'eval', CHECK_CKPT='0', **UF1, **wb_env(ev=ev))
    assert job in _names(res)
    assert f'[resume] {job}: wandb run(s) not finished (gradcamv2=crashed) -> resubmitting' in res.stderr
    ev = ev_table({job: 'finished'})
    del ev[next(k for k in ev if k.split('|')[1] == 'gradcam++')]  # that method never started: no wandb run at all
    res = run_all('1952', 'eval', CHECK_CKPT='0', **UF1, **wb_env(ev=ev))
    assert f'[resume] {job}: wandb run(s) not finished (gradcam++=no run) -> resubmitting' in res.stderr


def test_wandb_eval_waits_for_a_training_that_finished_in_wandb(tmp_path):
    enc = 'ms-split-1952-tr-enc-DME_binary_all_split'
    _enc_checkpoint(str(tmp_path), None)  # checkpoint-best.pth only: no log.txt, no SLURM record (an old submission)
    env = dict(MODEL_DIR=str(tmp_path), **UF1)
    ok = run_tmp('1952', 'eval', **env, **wb_env(**wb_tables({enc: 'finished'})))
    assert _names(ok) == ['ms-split-1952-ev-enc-DME_binary_all_split-rise']
    crashed = run_tmp('1952', 'eval', **env, **wb_env(**wb_tables({enc: 'crashed'})))
    assert not _names(crashed)
    assert (f'[skip] training not finished: wandb run(s) not finished (crashed) for {enc} (rerun the train stage)'
            in crashed.stderr)


def test_wandb_cli_accepts_exactly_the_arguments_the_shell_sends(tmp_path):
    """the fake wandb ignores its arguments, so feed what the shell really sends to multiseed_wandb_status.py's parser
    (the run-name regex starts with '-', which argparse takes for an option unless it is passed as --regex=VALUE)"""
    from multiseed_wandb_status import get_args_parser
    record = tmp_path / 'args.txt'
    run_all('1952', 'eval', CHECK_CKPT='0', FAKE_WANDB_ARGS=str(record), WANDB_ENTITY='my-team', **UF1, **wb_env())
    lines = record.read_text().splitlines()
    calls = [lines[i:i + 7] for i in range(0, len(lines), 7)]  # --project P --kind K --regex=R --entity E
    assert len(calls) == 1 and calls[0][0] == '--project'  # eval with CHECK_CKPT=0 only needs the eval project
    parsed = get_args_parser().parse_args(calls[0][:])
    assert (parsed.project, parsed.kind, parsed.entity) == (P_EVAL, 'eval', 'my-team')
    for name in ('DME-x-hirescam-224-blk-1-seed0-s1952', 'DME-x-blk-1-seed1952', 'A---s1952/'):
        assert re.search(parsed.regex, name), name
    for name in ('DME-x-blk-1-seed0-s5235', 'A---s19520x', 'DME-x-blk-1-seed0'):
        assert not re.search(parsed.regex, name), name


# --- public eval scripts: seed wiring of the transfer evals -------------------------------------------------------------
PUB_EVAL = ('DME_all', 'RETFound_mae', 'RETFound_mae_natureOCT', '/r/x/checkpoint-best.pth', '2', '224', 'hirescam',
            '224', '/m/', 'enc', 'weighted_sum', '0.5', 'decoder_to_encoder', '0', 'pre', '-1', '-1', 'encoder', '-1',
            'conv', '--no_save_heatmaps')


@pytest.mark.parametrize('script,csv', [('finetune_retfound_OCTDL_eval.sh', '/OCTDL/DME_all.csv'),
                                        ('finetune_retfound_Celldata_eval.sh', '/CellData/OCT/DME_all.csv')])
def test_public_eval_scripts_name_each_seed_apart_and_are_unchanged_without_one(script, csv):
    orig = dry_run(script, *PUB_EVAL)
    assert len(orig) == 3 and all(csv in c and '--seed' not in c and '--split_seed' not in c for c in orig)
    assert all(c.rstrip().endswith('--no_save_heatmaps') for c in orig)
    assert all('--split_seed 1952' in c and '--seed ' not in c for c in dry_run(script, *PUB_EVAL, seed=1952))
    assert all('--seed 1952' in c for c in dry_run(script, *PUB_EVAL, seed=1952, mode='train'))


# --- transfer stage ----------------------------------------------------------------------------------------------------
def _train_job_of(xfer_job):
    """ms-split-1952-xf-base-<D>-<PUB>-<model> -> ms-split-1952-tr-base-<D>-<model> (the training it evaluates)"""
    return re.sub(r'-(OCTDL|Celldata)(?=-|$)', '', xfer_job.replace('-xf-', '-tr-'), count=1)


def test_transfer_submits_every_uf_checkpoint_on_each_same_disease_public_split():
    res = run_all('1952', 'transfer', CHECK_CKPT='0')
    names, cmds = _names(res), _cmds(res)
    # DME -> OCTDL + CellData, AMD -> OCTDL, ERM -> OCTDL; each x (4 baselines + SAIL + sail-enc); Glaucoma has none
    assert res.returncode == 0 and len(names) == len(set(names)) == (2 + 1 + 1) * 6
    assert '[transfer] Glaucoma_binary_all_split: no public dataset of the same disease' in res.stderr
    assert not any('Glaucoma' in n for n in names)
    assert all(c.startswith('sbatch [SEED=1952 MODE=split] finetune_retfound_') and c.endswith('--no_save_heatmaps')
               for c in cmds)
    assert sum('_Celldata_eval.sh DME_all ' in c for c in cmds) == 6
    assert sum('_OCTDL_eval.sh DME_all ' in c for c in cmds) == 6
    assert sum('_OCTDL_eval.sh AMD_all ' in c for c in cmds) == 6 and sum('_OCTDL_eval.sh ERM_all ' in c for c in cmds) == 6
    assert 'ms-split-1952-xf-base-DME_binary_all_split-Celldata-timm_efficientnet-b4' in names
    assert 'ms-split-1952-xf-sail-AMD_all_split-OCTDL' in names and 'ms-split-1952-xf-enc-ERM_all_split-OCTDL' in names
    # KDD_UF_transfer_public_smp.sh argument order (fuse: head -1 conv + the training flags + alpha type)
    [sail] = [c for n, c in zip(names, cmds) if n == 'ms-split-1952-xf-sail-ERM_all_split-OCTDL']
    assert f' ERM_all SMP {SEG_CKPT} ' in sail
    assert sail.endswith(' 2 512 hirescam 1024 /orange/ruogu.fang/tienyuchang/OCTDL_masks_multiclass_resnet50_new/ fuse '
                         'weighted_sum 0.5 decoder_to_encoder 9 pre -2 -1 head -1 conv --seg_mask --smp_learnable_alpha '
                         '--smp_alpha_type scalar --no_save_heatmaps')
    [enc] = [c for n, c in zip(names, cmds) if n == 'ms-split-1952-xf-enc-DME_binary_all_split-Celldata']
    assert enc.endswith(' 2 512 hirescam 1024 /orange/ruogu.fang/tienyuchang/CellData_masks_multiclass_resnet50_new/ enc '
                        'weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 head -1 conv --no_save_heatmaps')


def test_transfer_evaluates_the_checkpoint_the_uf_training_of_this_seed_writes():
    trained = _train_wandb_names()
    runs = _transfer_runs()
    assert len(runs) == 24
    for job, calls in runs.items():
        _, run = trained[_train_job_of(job)]
        assert len(calls) == 3 and {x for _, x, _ in calls} == {'hirescam', 'gradcamv2', 'gradcam++'}, job
        for resume, _, data_path in calls:
            assert resume == f'{MODEL_DIR}/{run}/checkpoint-best.pth', job
            assert data_path.startswith(('/orange/ruogu.fang/tienyuchang/OCTDL/', '/orange/ruogu.fang/tienyuchang/CellData/'))
    # the eval runs get the UF seed, so main_XAI_evaluation.py names each seed apart
    res = run_all('1952', 'transfer', CHECK_CKPT='0', DATASETS='AMD_all_split')
    [cmd] = [c for n, c in zip(_names(res), _cmds(res)) if n == 'ms-split-1952-xf-base-AMD_all_split-OCTDL-resnet-50']
    _, _, _, script, *args = cmd.split()
    assert all('--split_seed 1952' in line for line in dry_run(script, *args, seed=1952))


def test_transfer_follows_seed_mode_train():
    res = run_all('1952', 'transfer', CHECK_CKPT='0', SEED_MODE='train', DATASETS='AMD_all_split')
    assert len(_names(res)) == 6 and all(n.startswith('ms-train-1952-xf-') for n in _names(res))
    assert all('-seed1952/checkpoint-best.pth ' in c for c in _cmds(res))


def test_transfer_waits_for_the_uf_training_and_only_sail_enc_with_only():
    res = run_all('1952', 'transfer', DATASETS='AMD_all_split')
    assert res.returncode == 0 and not _cmds(res) and res.stderr.count('[skip] training not finished') == 6
    only = _names(run_all('1952', 'transfer', CHECK_CKPT='0', ONLY='sail-enc'))
    assert only == ['ms-split-1952-xf-enc-DME_binary_all_split-OCTDL', 'ms-split-1952-xf-enc-DME_binary_all_split-Celldata',
                    'ms-split-1952-xf-enc-AMD_all_split-OCTDL', 'ms-split-1952-xf-enc-ERM_all_split-OCTDL']


def test_wandb_keeps_the_uf_eval_and_the_transfer_evals_of_one_checkpoint_apart():
    xfer = [n for n in _transfer_runs() if '-DME_binary_all_split-' in n]
    env = dict(CHECK_CKPT='0', DATASETS='DME_binary_all_split')
    # every UF test-split eval finished: the transfer evals of the same checkpoints are still to do
    res = run_all('1952', 'transfer', **env, **wb_env(ev=ev_table({j: 'finished' for j in _eval_runs()})))
    assert sorted(_names(res)) == sorted(xfer) and '[warning: no wandb run found' not in res.stderr
    # ... and the other way round
    res = run_all('1952', 'eval', **env, **wb_env(ev=ev_table({j: 'finished' for j in xfer})))
    assert sorted(_names(res)) == sorted(_eval_runs())
    # every transfer eval finished: nothing to do; one method crashed: that job is rerun
    done = run_all('1952', 'transfer', **env, **wb_env(ev=ev_table({j: 'finished' for j in xfer})))
    assert not _names(done) and done.stderr.count('[skip] already done (wandb: finished)') == len(xfer) == 12
    job = 'ms-split-1952-xf-sail-DME_binary_all_split-Celldata'
    status = {j: 'finished' for j in xfer} | {job: {'hirescam': 'finished', 'gradcamv2': 'crashed', 'gradcam++': 'finished'}}
    res = run_all('1952', 'transfer', **env, **wb_env(ev=ev_table(status)))
    assert _names(res) == [job] and f'[resume] {job}: wandb run(s) not finished (gradcamv2=crashed)' in res.stderr


# --- lesion stage ------------------------------------------------------------------------------------------------------
def test_lesion_submits_the_octdl_models_of_this_seed_on_the_full_test_split():
    res = run_all('1952', 'lesion', CHECK_CKPT='0', PUB_MODEL_DIR='/pub')
    names, cmds = _names(res), _cmds(res)
    models = ('RETFound_mae', 'resnet-50', 'vit-base-patch16-224', 'timm_efficientnet-b4', 'sail')
    assert res.returncode == 0 and names == [f'ms-train-1952-la-OCTDL-DME_all-{m}' for m in models]
    assert all(c.startswith('sbatch [SEED=1952 MODE=split] run_xai_layermap_bs_octdl_testset.sh OCTDL_DME-seed1952 DME_all ')
               for c in cmds)
    trained = _train_wandb_names()
    for name, cmd in zip(names, cmds):
        project, run = trained[name.replace('-la-', '-tr-')]
        root = MODEL_DIR if project == P_SMP else '/pub'  # OCTDL SAIL writes to RETfound_results, the baselines do not
        _, _, _, script, *args = cmd.split()
        [py] = dry_run(script, *args)
        assert f'--resume {root}/{run}/checkpoint-best.pth ' in py, name
        assert '--task OCTDL_DME-seed1952 ' in py and '--use_split test ' in py
        assert '--data_path /orange/ruogu.fang/tienyuchang/OCTDL/DME_all.csv ' in py
    # the rows of run_xai_layermap_multirun_octdl_testset.sh: baselines on the encoder, SAIL fuse on the head
    assert cmds[2].endswith(' 224 dec weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 encoder -1 conv')
    assert cmds[3].endswith(' 380 dec weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 encoder -1 conv')
    assert cmds[4].endswith(' 512 fuse weighted_sum 0.5 decoder_to_encoder 9 pre -2 -1 head -1 conv --seg_mask '
                            '--smp_learnable_alpha')
    # the OCTDL baseline trainings pass no --output_dir: by default their run dirs are under ./output_dir
    default = _cmds(run_all('1952', 'lesion', CHECK_CKPT='0'))
    assert f'/output_dir/{trained["ms-train-1952-tr-OCTDL-DME_all-resnet-50"][1]}/checkpoint-best.pth ' in default[1]


def test_lesion_waits_for_the_octdl_trainings_and_is_off_with_only_sail_enc(tmp_path):
    res = run_all('1952', 'lesion', PUB_MODEL_DIR=str(tmp_path), MODEL_DIR=str(tmp_path))
    assert res.returncode == 0 and not _cmds(res) and res.stderr.count('[skip] training not finished') == 5
    assert not _cmds(run_all('1952', 'lesion', CHECK_CKPT='0', ONLY='sail-enc'))


def test_lesion_resume_skips_completed_jobs_by_slurm_state(tmp_path):
    done = 'ms-train-1952-la-OCTDL-DME_all-resnet-50'
    res = run_all('1952', 'lesion', slurm=True, CHECK_CKPT='0', **slurm_env(tmp_path, sacct=[done]), **wb_env())
    assert len(_names(res)) == 4 and done not in _names(res) and f'[skip] already done: {done}' in res.stderr
    assert 'warning: no wandb run' not in res.stderr  # its runs log no test_* metrics: wandb is not consulted


ORIG_SAIL = 'fuse-smpweighted_sum-pre-9-fea-2-1-0.5-decoder_to_encoder-conv---seg_mask---smp_learnable_alpha-'


def test_seed_42_runs_transfer_and_lesion_on_the_original_checkpoints():
    xf = run_all('42', 'transfer', CHECK_CKPT='0')
    assert xf.returncode == 0 and len(_names(xf)) == 24 and all(n.startswith('ms-orig-xf-') for n in _names(xf))
    assert all(c.startswith('sbatch [SEED= MODE=split] ') for c in _cmds(xf))  # SEED unset: original run names
    [base] = [c for c, n in zip(_cmds(xf), _names(xf)) if n == 'ms-orig-xf-base-AMD_all_split-OCTDL-resnet-50']
    # the original UF runs have older names (NCex_sbatch_common.sh ref_ckpt): baselines bs16, SAIL without alpha<type>
    assert f' {MODEL_DIR}/AMD_all_split-IRB2024_v5_all-all-microsoft/resnet-50-OCT-bs16ep50lr5e-4optadamw-defaulteval-trsub0--/' in base
    by_name = dict(zip(_names(xf), _cmds(xf)))
    assert f'-trsub0-{ORIG_SAIL}/checkpoint-best.pth ' in by_name['ms-orig-xf-sail-DME_binary_all_split-OCTDL']
    assert ('-trsub0-enc-smpweighted_sum-pre-0-fea-1-1-0.5-decoder_to_encoder-conv---/checkpoint-best.pth '
            in by_name['ms-orig-xf-enc-DME_binary_all_split-OCTDL'])
    la = run_all('42', 'lesion', CHECK_CKPT='0')
    assert [n for n in _names(la)][-1] == 'ms-orig-la-OCTDL-DME_all-sail' and len(_names(la)) == 5
    # as run_xai_layermap_multirun_octdl_testset.sh: task OCTDL_DME, the OCTDL baselines read from RETfound_results
    assert all(' OCTDL_DME DME_all ' in c for c in _cmds(la))
    assert f' {MODEL_DIR}/DME_all-OCTDL-all-RETFound_mae_natureOCT-OCT-bs16ep50lr5e-4optadamw-defaulteval--/checkpoint-best.pth ' in _cmds(la)[0]
    for stage in ('train', 'eval'):  # these would overwrite the original runs
        assert run_all('42', stage).returncode != 0


def test_lesion_xf_maps_the_uf_models_of_this_seed_on_the_octdl_test_split(tmp_path):
    res = run_all('1952', 'lesion-xf', CHECK_CKPT='0')
    names, cmds = _names(res), _cmds(res)
    models = ('base-DME_binary_all_split-OCTDL-RETFound_mae', 'base-DME_binary_all_split-OCTDL-resnet-50',
              'base-DME_binary_all_split-OCTDL-vit-base-patch16-224',
              'base-DME_binary_all_split-OCTDL-timm_efficientnet-b4', 'sail-DME_binary_all_split-OCTDL')
    assert res.returncode == 0 and names == [f'ms-split-1952-lx-{m}' for m in models]
    # same layer-map script and rows as the lesion stage, only the checkpoints (UF, this split seed) and --task differ
    assert all(c.startswith('sbatch [SEED=1952 MODE=split] run_xai_layermap_bs_octdl_testset.sh OCTDL_DME-xfUF-s1952 DME_all ')
               for c in cmds)
    xfer = run_all('1952', 'transfer', CHECK_CKPT='0')
    xf = {n.replace('-xf-', '-lx-'): c for n, c in zip(_names(xfer), _cmds(xfer))}
    for name, cmd in zip(names, cmds):
        ckpt = next(w for w in xf[name].split() if w.endswith('/checkpoint-best.pth'))
        assert f' {ckpt} ' in cmd, name  # the checkpoint the transfer stage evaluates on OCTDL
        _, _, _, script, *args = cmd.split()
        [py] = dry_run(script, *args)
        assert '--task OCTDL_DME-xfUF-s1952 ' in py and '--use_split test ' in py
        assert '--data_path /orange/ruogu.fang/tienyuchang/OCTDL/DME_all.csv ' in py
    assert cmds[3].endswith(' 380 dec weighted_sum 0.5 decoder_to_encoder 0 pre -1 -1 encoder -1 conv')
    assert cmds[4].endswith(' 512 fuse weighted_sum 0.5 decoder_to_encoder 9 pre -2 -1 head -1 conv --seg_mask '
                            '--smp_learnable_alpha')
    # more OCTDL studies -> the UF models of the same disease; waits for the UF trainings; seed 42 = the original models
    more = run_all('1952', 'lesion-xf', CHECK_CKPT='0', LESION_STUDIES='DME_all AMD_all ERM_all')
    assert len(_names(more)) == 15 and ' OCTDL_AMD-xfUF-s1952 AMD_all ' in _cmds(more)[5]
    wait = run_all('1952', 'lesion-xf', MODEL_DIR=str(tmp_path))
    assert not _cmds(wait) and wait.stderr.count('[skip] training not finished') == 5
    orig = run_all('42', 'lesion-xf', CHECK_CKPT='0')
    assert orig.returncode == 0 and len(_names(orig)) == 5 and all(n.startswith('ms-orig-lx-') for n in _names(orig))
    assert all(' OCTDL_DME-xfUF DME_all ' in c and c.startswith('sbatch [SEED= MODE=split] ') for c in _cmds(orig))
    oc = _cmds(orig)
    assert (f' {MODEL_DIR}/DME_binary_all_split-IRB2024_v5_all-all-RETFound_mae_natureOCT-OCT-bs16ep50lr5e-4optadamw-'
            'defaulteval-trsub0--/checkpoint-best.pth ' in oc[0])
    assert f'-trsub0-{ORIG_SAIL}/checkpoint-best.pth ' in oc[4]
    # the sail-res variants of seed 42 were trained by the runner: their names keep alpha<type>
    res_xf = _cmds(run_all('42', 'transfer', CHECK_CKPT='0', ONLY='sail-res'))
    assert res_xf and all('-conv-alphascalar-' in c for c in res_xf)
