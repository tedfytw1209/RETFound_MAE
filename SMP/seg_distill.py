"""Segmentation loss for SAIL Stage II (NCex E6, remedy 2): keep the Stage-I objective while training the classifier.

Loss = the Stage-I training loss of SMP/train.py:156, ``smp.losses.DiceLoss(mode='multiclass')`` (no other kwargs),
applied to the SAIL seg-head output against the per-pixel argmax of a frozen copy of the Stage-I network on the same
augmented batch. GT layer masks are not used: they would not follow RandAugment / random-resized-crop / random erasing.

Double softmax, on purpose: the student input is the Stage-I seg head's output, which is already softmax
probabilities (the Unet is built with activation='softmax', SMP/train.py:151), and DiceLoss(from_logits=True, its
default) applies softmax again. Stage I was trained with exactly this pairing, so Stage II optimises the same
objective rather than a re-tuned one.

The teacher lives in the loss module, never in the model or on ``args``, so it is not written into
checkpoint-best.pth (the model state_dict does not grow and args stays small/picklable).
"""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_stage1_seg_loss():
    """The Stage-I training loss, constructed exactly as SMP/train.py:156."""
    return smp.losses.DiceLoss(mode='multiclass')


def load_stage1_unet(ckpt_path, encoder_name='resnet50', classes=9):
    """Frozen-ready Stage-I Unet emitting raw logits (argmax equals that of the softmax head).

    Reads the SMP/train.py checkpoint format ({'model_state_dict': ...}) or a bare state_dict, as
    NCex_E5_make_data.load_seg_model and SMPClassifier(pretrained_seg_ckpt=...) do; strict loading, since a
    partially loaded teacher would silently produce wrong pseudo-labels.
    """
    model = smp.Unet(encoder_name=encoder_name, encoder_weights=None, classes=classes, activation=None)
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
    return model.eval()


class SegDistillLoss(nn.Module):
    """Stage-I DiceLoss on the student seg-head output vs. the frozen teacher's per-pixel argmax.

    forward(student_seg, images): student_seg (N, C, h, w) softmax seg-head output (carries grad); images (N, 3, H, W)
    the same augmented batch the student saw. student_seg is bilinearly resized to the teacher's output size if needed.
    """

    def __init__(self, teacher, seg_loss=None):
        super().__init__()
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.seg_loss = seg_loss if seg_loss is not None else build_stage1_seg_loss()

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()   # BN running stats / dropout of the teacher stay frozen
        return self

    def forward(self, student_seg, images):
        with torch.no_grad():
            target = self.teacher(images).argmax(dim=1)   # fp16 under autocast is fine for argmax
        if student_seg.shape[-2:] != target.shape[-2:]:
            student_seg = F.interpolate(student_seg, size=target.shape[-2:], mode='bilinear', align_corners=False)
        return self.seg_loss(student_seg.float(), target)   # Dice in fp32
