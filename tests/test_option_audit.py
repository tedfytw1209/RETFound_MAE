# tests/test_option_audit.py
"""Audit of the options NCex E6 reuses (docs/plans/2026-12-04-ncex-e6-anatomy-retention.md, section 0)."""
import pytest
import torch

timm = pytest.importorskip('timm')
transformers = pytest.importorskip('transformers')
smp = pytest.importorskip('segmentation_models_pytorch')
import models_vit
from SMP.smp_classifier import SMPClassifier


def baseline_models():
    """The four baselines with the same classes main_finetune.get_model builds, without downloading weights."""
    return {
        'resnet-50': transformers.ResNetForImageClassification(transformers.ResNetConfig(num_labels=2)),
        'vit-base-patch16-224': transformers.ViTForImageClassification(
            transformers.ViTConfig(num_labels=2, hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2)),
        'timm_efficientnet-b4': timm.create_model('efficientnet_b4', pretrained=False, num_classes=2),
        'RETFound_mae': models_vit.RETFound_mae(img_size=224, num_classes=2, drop_path_rate=0.2, global_pool=True),
    }


def tiny_sail():
    return SMPClassifier(seg_arch='Unet', encoder_name='resnet18', encoder_weights=None, in_channels=3, num_classes=2,
                         seg_classes=9, seg_activation='softmax', mode='fuse', fuse_mode='weighted_sum', fusion_dim=9,
                         align='pre', learnable_alpha=True, alpha=0.5, alpha_type='scalar', pretrained_seg_ckpt='na',
                         dropout=0.0, size_match='decoder_to_encoder', use_mask=True, enc_idx=-2, dec_idx=-1,
                         smp_classifier='conv')


def head_names(model):
    """The classifier's parameter names, read from the module (what --fix_extractor should leave trainable)."""
    for attr in ('get_classifier', 'classifier', 'head'):
        if hasattr(model, attr):
            head = getattr(model, attr)
            head = head() if attr == 'get_classifier' else head
            ids = {id(p) for p in head.parameters()}
            return {n for n, p in model.named_parameters() if id(p) in ids}


def old_main_finetune_rule(model_name, model):
    """main_finetune.py:866-876 as of 2026-12-04."""
    hf = ['vit_base_patch16_224', 'efficientnet_b0', 'efficientnet_b4', 'resnet_50', 'dinov3',
          'vit-base-patch16-224', 'resnet-50', 'efficientnet-b0', 'efficientnet-b4']
    kw = 'classifier' if model_name in hf else 'head'
    return {n for n, _ in model.named_parameters() if kw in n}


@pytest.mark.parametrize('name', ['resnet-50', 'vit-base-patch16-224', 'RETFound_mae'])
def test_A1_old_rule_correct_for_three_baselines(name):
    model = baseline_models()[name]
    assert old_main_finetune_rule(name, model) == head_names(model)


def test_A1_old_rule_wrong_for_timm_efficientnet():
    model = baseline_models()['timm_efficientnet-b4']
    trainable = old_main_finetune_rule('timm_efficientnet-b4', model)
    assert 'classifier.weight' not in trainable and 'conv_head.weight' in trainable   # documents the bug


def test_A3_smp_rule_is_the_fusion_head():
    model = tiny_sail()
    old = {n for n, _ in model.named_parameters() if 'head' in n and 'segmentation_head' not in n}
    assert old == head_names(model) and all(n.startswith('head.') for n in old)


def test_A5_sail_seg_head_ends_in_softmax():
    seg = tiny_sail().eval()(torch.randn(1, 3, 64, 64), return_seg=True)[1]   # return_seg: Task 3
    torch.testing.assert_close(seg.sum(1), torch.ones(1, 64, 64), atol=1e-4, rtol=0)
