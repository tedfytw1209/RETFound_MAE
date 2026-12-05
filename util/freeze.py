"""--fix_extractor / --frozen_eval for every classifier the training mains build (NCex E6).

The head is taken from the module itself, not matched by name: timm models -> get_classifier(), HF models ->
.classifier, RETFound / SMPClassifier / custom -> .head. (The old name rule froze the classifier of timm EfficientNet
and trained its conv_head; see the E6 plan, section 0, A1.)
"""
import torch.nn as nn


def classifier_module(model):
    if hasattr(model, 'get_classifier'):
        return model.get_classifier()
    for attr in ('classifier', 'head'):
        if isinstance(getattr(model, attr, None), nn.Module):
            return getattr(model, attr)
    raise ValueError(f'No classifier head found on {type(model).__name__} (expected get_classifier/classifier/head)')


def freeze_backbone(model):
    """Only the classifier head stays trainable; returns the trainable parameter names."""
    head_ids = {id(p) for p in classifier_module(model).parameters()}
    if not head_ids:
        raise ValueError(f'The classifier head of {type(model).__name__} has no parameters')
    for p in model.parameters():
        p.requires_grad = id(p) in head_ids
    return [n for n, p in model.named_parameters() if p.requires_grad]


def set_frozen_eval(model):
    """Eval mode for every sub-module whose parameters are all frozen: BatchNorm statistics, dropout and drop-path
    inside the frozen backbone stop changing. Call after model.train(). Parameter-free modules with buffers (e.g.
    BatchNorm(affine=False)) are only frozen through a frozen ancestor."""
    for m in model.modules():
        params = list(m.parameters())
        if m is not model and params and not any(p.requires_grad for p in params):
            m.eval()
