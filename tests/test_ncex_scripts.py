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


# --- golden dry-run commands of the NCex E4/E5 scripts (recorded before NCex_sbatch_common.sh existed) -----------------
# Record: UPDATE_GOLDEN=1 pytest tests/test_ncex_scripts.py -k unchanged   (only on the unmodified scripts)
GOLDEN = os.path.join(REPO, 'tests', 'golden')
NCEX_MODELS = ('SAIL', 'ResNet-50', 'RETFound', 'EffNet-B4', 'ViT-B16')
# Stubs (CMD lines on fd 3, so a command inside $(...) is still recorded): module/conda echo too (the conda env is part
# of the job), python shows a TIMM_FUSED_ATTN prefix, sbatch prints job ids job1, job2, ... (the --dependency lists).
NCEX_STUBS = ("exec 3>&1; export NCEX_JOBS=$(mktemp); trap 'rm -f \"$NCEX_JOBS\"' EXIT; "
              'torchrun(){ echo "CMD torchrun $*" >&3; }; '
              'python(){ echo "CMD python${TIMM_FUSED_ATTN:+ [TIMM_FUSED_ATTN=$TIMM_FUSED_ATTN]} $*" >&3; }; '
              'sbatch(){ echo "CMD sbatch $*" >&3; echo >> "$NCEX_JOBS"; echo "job$(( $(wc -l < "$NCEX_JOBS") ))"; }; '
              'module(){ echo "CMD module $*" >&3; }; conda(){ echo "CMD conda $*" >&3; }; '
              'export -f torchrun python sbatch module conda; ')
# environment knobs that would change the commands: the golden runs never inherit them
NCEX_CLEAR_ENV = ('RESULTS_ROOT_OVERRIDE', 'SAIL_EPOCHS', 'BASE_EPOCHS', 'RUN_SUFFIX', 'SPLIT_DIR', 'N_PER_CLASS',
                  'TIMM_FUSED_ATTN', 'RERUN_DONE', 'DRY_RUN')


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
}


def _ncex_env():
    env = _env(RUN_ID='R')
    for k in NCEX_CLEAR_ENV:
        env.pop(k, None)
    return env


def ncex_run(script, *args):
    return subprocess.run(['bash', '-c', NCEX_STUBS + 'bash "$@"', 'ncex_run', script, *args],
                          cwd=REPO, env=_ncex_env(), capture_output=True, text=True)


def ncex_dry_run(script, *args):
    out = ncex_run(script, *args)
    assert out.returncode == 0, out.stderr
    return [line[4:] for line in out.stdout.splitlines() if line.startswith('CMD ')]


def canon(cmds):
    """Flag order may change, flags may not. Each '--flag values...' group is kept whole (a swap like
    --enc_idx -1 --dec_idx -2 is caught) and the groups are sorted; the positional tokens (before the first flag,
    *.py / *.sh, and after a '--flag=value') keep their order in front."""
    out = []
    for c in cmds:
        pos, groups = [], []
        for tok in c.split():
            if tok.startswith('--'):
                groups.append([tok])
            elif groups and '=' not in groups[-1][0] and not tok.endswith(('.py', '.sh')):
                groups[-1].append(tok)
            else:
                pos.append(tok)
        out.append(' '.join(pos + sorted(' '.join(g) for g in groups)))
    return out


def _golden(name, got):
    path = os.path.join(GOLDEN, f'ncex_{name}.txt')
    if os.environ.get('UPDATE_GOLDEN') == '1':
        os.makedirs(GOLDEN, exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write('\n'.join(got) + '\n')
    with open(path, encoding='utf-8') as f:  # universal newlines: a CRLF checkout compares equal
        assert got == f.read().splitlines()


@pytest.mark.parametrize('name', sorted(CASES))
def test_ncex_commands_unchanged(name):
    script, args = CASES[name]
    got = canon(ncex_dry_run(script, *args))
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
