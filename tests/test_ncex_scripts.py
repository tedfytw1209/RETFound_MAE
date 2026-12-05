# tests/test_ncex_scripts.py
"""Dry-run the NCex sbatch scripts (stubs from test_multiseed_scripts)."""
import os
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
