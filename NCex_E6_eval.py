"""NCex E6: anatomy retention of Stage-II variants (reviewer: "is SAIL still anatomy-aware after Stage II?").

--mode run       one checkpoint on --split val|test -> parts/NCex_E6-<model>-<variant>-<dataset><suffix>-<split>.csv
                   --variant_tag stage1 : the Stage-I network itself (--seg_ckpt_path), no classifier, no --resume
                   SAIL (--model SMP)   : the fine-tuned SMPClassifier (--resume); its .seg_model is the student
                   baselines            : AUROC / accuracy only (no seg head)
--mode merge     parts/*.csv -> anatomy.csv (every row); configs/*.yaml -> config.yaml
--mode select    val rows of the original seed -> lambda_grid.csv, selected_lambda.txt (the bare λ, e.g. "1")
--mode aggregate test rows -> anatomy_multiseed.csv (mean, sd and n over replicates per util.multiseed.base_name)

Per checkpoint and split (columns CSV_COLUMNS):
  auroc, acc       disease probability softmax(logits)[:, --disease_class], as NCex_E5_eval.predict
  retina_dice_gt   Dice(student seg > 0, OCTExplorer GT > 0), mean over the images that have a GT layer mask
  layer_dice_gt    mean over GT layers 1..K-1 present in the GT of Dice(student == c, GT == c), mean over images;
                   NaN for the whole run (with an ALERT) when the GT label range is not 0..K-1, because the class
                   numbers of the OCTExplorer layers and of Stage I then do not correspond
  dice_vs_stage1   the same layer Dice against the Stage-I argmax on the same input tensor
  cka_enc-2/-1     linear CKA over images between the GAP'd encoder features (encoder outputs -2 and -1) of the
                   student and of Stage I, on all images of the split at once (not averaged over batches)
  dcka_enc-2/-1    the same with the debiased (unbiased HSIC) estimator. Plain linear CKA is biased upward when the
                   feature width (1024 / 2048) is large against n_images: unrelated features can read 0.6-0.9.
                   Read cka_* together with n_images, and prefer dcka_* for small splits
Every image goes through the model's test transform (build_model's: build_transform('test') for SAIL / Stage I, the HF
processor for HF baselines); the Stage-I teacher sees the same tensor as the classifier. The OCTExplorer layer GT
(NCex_E5_make_data.LayerLoader, add_bound 0) is mapped onto that input grid with build_transform_mask, i.e. the same
Resize + CenterCrop with NEAREST interpolation (gt_to_input_grid).

Original seed = the rows whose run name carries no seed suffix (run == util.multiseed.base_name(run)); `select`
uses only those. `aggregate` groups every test row by base_name(run), the original seed included.
merge reads every parts/*.csv: clean parts/ (or use a new --run_id) when the λ grid changes, or select still sees the
old segloss<λ> rows.
See docs/plans/2026-12-04-ncex-e6-anatomy-retention.md.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import wandb
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from NCex_common import (get_ncex_parser, run_dir, set_seed, write_config, merge_configs, merge_parts, init_wandb,
                         build_model, model_logits, write_alert, save_example_grid, display_image)
from NCex_E5_make_data import LayerLoader, image_column, source_name
from SMP.seg_distill import load_stage1_unet
from util.datasets import Thickness_CSV, build_transform, build_transform_mask, retry_loader
from util.multiseed import base_name, seed_suffix

EXPERIMENT = 'E6'
CKA_LAYERS = (-2, -1)
CKA_COLS = [f'cka_enc{k}' for k in CKA_LAYERS]  # cka_enc-2, cka_enc-1
DCKA_COLS = [f'dcka_enc{k}' for k in CKA_LAYERS]  # dcka_enc-2, dcka_enc-1
METRICS = ['auroc', 'acc', 'retina_dice_gt', 'layer_dice_gt', 'dice_vs_stage1'] + CKA_COLS + DCKA_COLS
CSV_COLUMNS = (['model', 'variant', 'dataset', 'split', 'split_seed', 'seed', 'run'] + METRICS
               + ['n_images', 'n_gt', 'resume'])
STAGE1 = 'stage1'
SEGLOSS = 'segloss'


def get_args_parser():
    parser = get_ncex_parser('NCex E6 anatomy-retention evaluation')
    parser.add_argument('--mode', default='run', choices=['run', 'merge', 'select', 'aggregate'])
    parser.add_argument('--variant_tag', default='', type=str,
                        help='stage1 | full | frozen | segloss<lambda> (written to the CSV and the run name)')
    parser.add_argument('--split', default='test', choices=['val', 'test'],
                        help='run: rows of --data_path with this split value')
    parser.add_argument('--thickness_csv', default=Thickness_CSV, type=str,
                        help='UF table mapping each OCT folder to its layer-surface file (column "Surface Name")')
    parser.add_argument('--seg_ckpt_path', default='', type=str,
                        help='Stage-I segmentation checkpoint (smp Unet resnet50): the reference of dice_vs_stage1 / '
                             'CKA and the model of --variant_tag stage1 (not needed for baselines). Separate from '
                             '--finetune, which means something else for the baselines')
    parser.add_argument('--seg_classes', default=9, type=int, help='Stage-I classes K (0 = background)')
    parser.add_argument('--keep_dice', default=0.95, type=float,
                        help='select: lambda* = best val AUROC among segloss<lambda> with dice_vs_stage1 >= this')
    parser.add_argument('--select_model', default='SAIL', type=str, help='select: model tag of the lambda grid')
    parser.add_argument('--max_images', default=0, type=int,
                        help='run: at most this many images, the first max_images // n_classes of each class '
                             '(0 = all; smoke tests)')
    parser.add_argument('--n_examples', default=4, type=int,
                        help='run (test split, seg variants): example grids image | GT | Stage I | variant')
    return parser


def default_seed():
    """The --seed default of this parser: runs at this seed (and split_seed 42) carry no seed suffix."""
    return get_args_parser().get_default('seed')


# ----------------------------------------------------------------------------- metrics

def dice(pred, gt):
    """Dice of two boolean masks; 1.0 when both are empty."""
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    inter, total = np.logical_and(pred, gt).sum(), pred.sum() + gt.sum()
    return 1.0 if total == 0 else float(2 * inter / total)


def layer_dice(pred, gt, classes):
    """Mean Dice over the classes present in `gt` (the reference); NaN if none is present."""
    vals = [dice(pred == c, gt == c) for c in classes if (gt == c).any()]
    return float(np.mean(vals)) if vals else float('nan')


def linear_cka(x, y):
    """Linear CKA (Kornblith et al., 2019) between (N, D1) and (N, D2) features of the same N samples."""
    x = torch.as_tensor(x).double()
    y = torch.as_tensor(y).double()
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    return float((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


def _hsic_u(k, l):
    """Unbiased HSIC (Song et al., 2012) of two (n, n) Gram matrices whose diagonals are zero."""
    n = k.shape[0]
    k1, l1 = k.sum(1), l.sum(1)
    return float(((k * l).sum() + k1.sum() * l1.sum() / ((n - 1) * (n - 2)) - 2.0 / (n - 2) * (k1 @ l1))
                 / (n * (n - 3)))


def debiased_cka(x, y):
    """Debiased linear CKA (unbiased HSIC; Nguyen et al., 2021) between (N, D1) and (N, D2) features of the same N
    samples; ~0 for unrelated features however large D is against N. NaN for N < 4 or a non-positive denominator."""
    x = torch.as_tensor(x).double()
    y = torch.as_tensor(y).double()
    n = x.shape[0]
    if n < 4:
        return float('nan')
    x = x - x.mean(0, keepdim=True)   # HSIC_u is shift-invariant; centring only improves conditioning
    y = y - y.mean(0, keepdim=True)
    k, l = x @ x.T, y @ y.T
    k.fill_diagonal_(0)
    l.fill_diagonal_(0)
    denom = _hsic_u(k, k) * _hsic_u(l, l)
    if not denom > 0:
        return float('nan')
    return float(_hsic_u(k, l) / denom ** 0.5)


def gt_to_input_grid(labels, input_size):
    """Raw-size (H, W) integer labels -> (input_size, input_size) on the model input grid of build_transform('test'):
    the same Resize (short side, crop_pct as build_transform) + CenterCrop, NEAREST (util.datasets.build_transform_mask,
    which main_XAI_evaluation --output_mask uses)."""
    tf = build_transform_mask(argparse.Namespace(input_size=input_size))
    return tf(Image.fromarray(np.asarray(labels, dtype=np.uint8)))[0].numpy()


def image_metrics(pred_s, pred_t, gt, num_classes):
    """dice_vs_stage1 (and with a GT mask retina_dice_gt / layer_dice_gt) of one image; arrays on the same grid."""
    layers = range(1, num_classes)
    out = {'dice_vs_stage1': layer_dice(pred_s, pred_t, layers)}
    if gt is not None:
        if gt.shape != pred_s.shape:
            raise ValueError(f'GT grid {gt.shape} != prediction {pred_s.shape}; check --input_size')
        out['retina_dice_gt'] = dice(pred_s > 0, gt > 0)
        out['layer_dice_gt'] = layer_dice(pred_s, gt, layers)
    return out


def tapped_forward(encoder, fn, xb, layers=CKA_LAYERS):
    """fn(xb) with a forward hook on `encoder`: (fn's output, {k: GAP of encoder output k, (B, C) float on CPU})."""
    captured = {}
    handle = encoder.register_forward_hook(lambda module, inputs, output: captured.__setitem__('feats', output))
    try:
        result = fn(xb)
    finally:
        handle.remove()
    feats = captured['feats']
    return result, {k: feats[k].float().mean((2, 3)).cpu() for k in layers}


@torch.no_grad()
def batch_metrics(teacher, student, classifier, xb, gts, num_classes, layers=CKA_LAYERS):
    """One batch.

    teacher    Stage-I smp net (logits).
    student    smp net whose seg output is scored: the teacher itself (stage1), the SAIL classifier's .seg_model, or
               None (baseline: no seg head).
    classifier the classification model (SAIL: called as classifier(x, return_seg=True), so the seg output and the
               logits come from the same pass), or None (stage1).
    gts        per image a GT label array on the input grid, or None.
    Returns {'logits': (B, n_cls) or None, 'per_image': [dict], 'feat_t' / 'feat_s': {k: (B, C)},
             'pred_t' / 'pred_s': (B, H, W) long or None}.
    """
    if student is None:
        logits = model_logits(classifier, xb)
        return {'logits': logits, 'per_image': [{} for _ in range(xb.shape[0])], 'feat_t': {}, 'feat_s': {},
                'pred_t': None, 'pred_s': None}
    seg_t, feat_t = tapped_forward(teacher.encoder, teacher, xb, layers)
    pred_t = seg_t.argmax(1)
    logits = None
    if student is teacher:
        pred_s, feat_s = pred_t, feat_t
    elif classifier is not None:
        (logits, seg_s), feat_s = tapped_forward(student.encoder, lambda x: classifier(x, return_seg=True), xb, layers)
        pred_s = seg_s.argmax(1)
    else:
        seg_s, feat_s = tapped_forward(student.encoder, student, xb, layers)
        pred_s = seg_s.argmax(1)
    ps, pt = pred_s.cpu().numpy(), pred_t.cpu().numpy()
    per_image = [image_metrics(ps[i], pt[i], gts[i], num_classes) for i in range(xb.shape[0])]
    return {'logits': logits, 'per_image': per_image, 'feat_t': feat_t, 'feat_s': feat_s,
            'pred_t': pred_t.cpu(), 'pred_s': pred_s.cpu()}


def aggregate_cka(feats_t, feats_s):
    """{cka_enc<k>, dcka_enc<k>: linear / debiased CKA over all images} from per-batch lists of GAP features (the
    batches are concatenated first: CKA of the whole split, not a mean of per-batch CKAs)."""
    out = {}
    for k, col, dcol in zip(CKA_LAYERS, CKA_COLS, DCKA_COLS):
        if feats_t.get(k):
            ft, fs = torch.cat(feats_t[k]), torch.cat(feats_s[k])
            out[col], out[dcol] = linear_cka(ft, fs), debiased_cka(ft, fs)
        else:
            out[col] = out[dcol] = float('nan')
    return out


def nanmean(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float('nan')


def auroc_acc(probs, preds, labels, disease_class):
    """AUROC of the disease probability (NaN with a single class) and accuracy of the argmax."""
    if not len(labels):
        return float('nan'), float('nan')
    y = (np.asarray(labels) == disease_class).astype(int)
    auroc = float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else float('nan')
    return auroc, float(np.mean(np.asarray(preds) == np.asarray(labels)))


# ----------------------------------------------------------------------------- data

def load_rows(args):
    """Rows of --data_path with split == --split; class_to_idx as NCex_E5_make_data (sorted integer codes of the
    train/val/test rows), which equals CSV_Dataset's for splits holding every class."""
    df = pd.read_csv(args.data_path)
    df = df[df['split'].isin(['train', 'val', 'test'])].reset_index(drop=True)
    col = image_column(df, args.modality)
    class_to_idx = {c: i for i, c in enumerate(sorted(df['label'].astype(str).unique(), key=int))}
    df['class_idx'] = df['label'].astype(str).map(class_to_idx)
    rows = df[df['split'] == args.split].reset_index(drop=True)
    own = sorted(rows['label'].astype(str).unique(), key=int)
    if own != list(class_to_idx):
        print(f'[E6] WARNING: split {args.split} holds labels {own}, the CSV {list(class_to_idx)}; CSV_Dataset would '
              f'index this split on its own labels')
    if args.max_images > 0:
        per_class = max(1, args.max_images // len(class_to_idx))
        rows = rows.groupby('class_idx', group_keys=False).head(per_class).reset_index(drop=True)
    print(f'class_to_idx: {class_to_idx} (disease_class={args.disease_class}); split {args.split}: {len(rows)} images')
    return rows, col, class_to_idx


class RowDataset(Dataset):
    """(input tensor, class index, row index, GT labels on the input grid, has GT) per CSV row."""

    def __init__(self, rows, col, img_dir, transform, layer_loader=None, input_size=None):
        self.rows, self.col, self.img_dir = rows, col, img_dir
        self.transform, self.layer_loader, self.input_size = transform, layer_loader, input_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        name = row[self.col]
        img = retry_loader(os.path.join(self.img_dir, source_name(name)))
        x = self.transform(img)
        gt, has_gt = torch.zeros((1, 1), dtype=torch.uint8), False
        if self.layer_loader is not None:
            labels, reason = self.layer_loader(row, name, img.size)
            if labels is None:
                gt = torch.zeros((self.input_size, self.input_size), dtype=torch.uint8)
            else:
                gt, has_gt = torch.from_numpy(gt_to_input_grid(labels, self.input_size)), True
        return x, int(row['class_idx']), i, gt, has_gt


# ----------------------------------------------------------------------------- run

def model_kind(args):
    if args.variant_tag == STAGE1:
        return STAGE1
    return 'sail' if args.model.startswith('SMP') else 'baseline'


def run_name(args):
    return (f'NCex_E6-{args.model_tag}-{args.variant_tag}-{args.dataset_tag}'
            + seed_suffix(args.split_seed, args.seed, default_seed()))


def run(args):
    for flag in ('model_tag', 'variant_tag', 'dataset_tag'):
        if not getattr(args, flag):
            raise ValueError(f'--mode run needs --{flag}')
    kind = model_kind(args)
    if kind != 'baseline' and not args.seg_ckpt_path:
        raise ValueError(f'--mode run ({kind}) needs --seg_ckpt_path')
    out_dir = run_dir(args, EXPERIMENT)
    args.task = run_name(args)
    part = f'{args.task}-{args.split}'
    set_seed(args.seed)
    init_wandb(argparse.Namespace(**{**vars(args), 'task': part}), EXPERIMENT)
    try:
        return _run(args, out_dir, part, kind)
    finally:
        wandb.finish()


def _run(args, out_dir, part, kind):
    write_config(args, out_dir, part)
    start = time.time()
    teacher = (load_stage1_unet(args.seg_ckpt_path, classes=args.seg_classes).to(args.device).eval()
               if kind != 'baseline' else None)
    model = student = None
    if kind == STAGE1:
        student, transform = teacher, build_transform('test', args)
    else:
        model, _, _, transform = build_model(args)   # processor for HF baselines, else build_transform('test')
        if kind == 'sail':
            student = model.seg_model
    print(f'E6 {part}: {kind}; Stage I {args.seg_ckpt_path}; checkpoint {args.resume if kind != STAGE1 else "-"}')

    rows, col, _ = load_rows(args)
    layer_loader = LayerLoader(args) if student is not None else None
    dataset = RowDataset(rows, col, args.img_dir, transform, layer_loader, args.input_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=args.pin_mem)
    K = args.seg_classes
    probs, preds, labels, per_image = [], [], [], []
    feats_t, feats_s = {k: [] for k in CKA_LAYERS}, {k: [] for k in CKA_LAYERS}
    gt_values, examples = set(), []
    want_examples = args.n_examples if (args.split == 'test' and student is not None) else 0
    for b, (xb, yb, idx, gt, has_gt) in enumerate(loader):
        xb = xb.to(args.device)
        gts = [gt[i].numpy() if has_gt[i] else None for i in range(xb.shape[0])]
        out = batch_metrics(teacher, student, model, xb, gts, K)
        labels.append(yb.numpy())
        if out['logits'] is not None:
            p = torch.softmax(out['logits'].float(), dim=1)
            probs.append(p[:, args.disease_class].cpu().numpy())
            preds.append(p.argmax(1).cpu().numpy())
        per_image += out['per_image']
        for k in out['feat_t']:
            feats_t[k].append(out['feat_t'][k])
            feats_s[k].append(out['feat_s'][k])
        for i, g in enumerate(gts):
            if g is None:
                continue
            gt_values.update(np.unique(g).tolist())
            if len(examples) < want_examples:
                r = rows.iloc[int(idx[i])]
                examples.append((f'{os.path.basename(str(r[col]))}\nlabel={int(r["class_idx"])}',
                                 display_image(xb[i].cpu()), g, out['pred_t'][i].numpy(), out['pred_s'][i].numpy()))
        if (b + 1) % 20 == 0:
            print(f'[{min((b + 1) * args.batch_size, len(dataset))}/{len(dataset)}] images')

    labels = np.concatenate(labels) if labels else np.zeros(0, dtype=int)
    if probs:
        auroc, acc = auroc_acc(np.concatenate(probs), np.concatenate(preds), labels, args.disease_class)
    else:
        auroc, acc = float('nan'), float('nan')
    with_gt = [m for m in per_image if 'retina_dice_gt' in m]
    row = {'model': args.model_tag, 'variant': args.variant_tag, 'dataset': args.dataset_tag, 'split': args.split,
           'split_seed': args.split_seed, 'seed': args.seed, 'run': args.task, 'auroc': auroc, 'acc': acc,
           'retina_dice_gt': nanmean([m['retina_dice_gt'] for m in with_gt]) if with_gt else float('nan'),
           'layer_dice_gt': nanmean([m['layer_dice_gt'] for m in with_gt]) if with_gt else float('nan'),
           'dice_vs_stage1': (nanmean([m['dice_vs_stage1'] for m in per_image])
                              if student is not None else float('nan')),
           **(aggregate_cka(feats_t, feats_s) if student is not None
              else {c: float('nan') for c in CKA_COLS + DCKA_COLS}),
           'n_images': len(labels), 'n_gt': len(with_gt),
           'resume': args.seg_ckpt_path if kind == STAGE1 else args.resume}
    gt_labels = sorted(int(v) for v in gt_values)
    if gt_labels and max(gt_labels) != K - 1:
        write_alert(out_dir, f'{part}_gt_labels', f'E6 {part}: GT layer labels do not match Stage I',
                    f'OCTExplorer GT labels {gt_labels} vs Stage-I classes 0..{K - 1}: the layer numbers do not '
                    f'correspond, so layer_dice_gt (was {row["layer_dice_gt"]:.4f}) is set to NaN. '
                    f'retina_dice_gt (label > 0) stays valid.')
        row['layer_dice_gt'] = float('nan')

    df = pd.DataFrame([row], columns=CSV_COLUMNS)
    os.makedirs(os.path.join(out_dir, 'parts'), exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'parts', f'{part}.csv'), index=False)
    write_config(args, out_dir, part, extra={'gt_labels': gt_labels, 'kind': kind})
    if examples:
        save_examples(args, out_dir, part, examples, max([K - 1] + gt_labels))
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df.round(4).to_string(index=False))
    wandb.run.summary.update({k: row[k] for k in METRICS + ['n_images', 'n_gt']})
    wandb.log({'anatomy_row': wandb.Table(dataframe=df)})
    print(f'E6 {part} finished in {time.time() - start:.0f}s')
    return row


def save_examples(args, out_dir, part, examples, top):
    """image | GT | Stage I | variant; label maps on one colour scale (label / top)."""
    fig_rows = [(title, gray, [g / top, t / top, s / top]) for title, gray, g, t, s in examples]
    fig = save_example_grid(fig_rows, ['input', 'GT (OCTExplorer)', 'Stage I', args.variant_tag],
                            os.path.join(out_dir, 'examples', f'{part}.png'),
                            title=f'{args.model_tag} {args.variant_tag}: layer labels on {args.split}')
    wandb.log({'examples': wandb.Image(fig)})


# ----------------------------------------------------------------------------- merge / select / aggregate

def read_anatomy(out_dir):
    path = os.path.join(out_dir, 'anatomy.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found; run --mode merge first')
    return pd.read_csv(path)


def merge(args):
    out_dir = run_dir(args, EXPERIMENT)
    args.task = 'NCex_E6-merge'
    init_wandb(args, EXPERIMENT)
    df = merge_parts(out_dir, 'anatomy.csv')
    df = df[CSV_COLUMNS + [c for c in df.columns if c not in CSV_COLUMNS]]
    df = df.sort_values(['model', 'variant', 'dataset', 'split', 'split_seed', 'seed'], kind='mergesort')
    df.to_csv(os.path.join(out_dir, 'anatomy.csv'), index=False)
    merge_configs(out_dir)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df.round(4).to_string(index=False))
    wandb.log({'anatomy_table': wandb.Table(dataframe=df)})
    wandb.finish()
    return df


def is_original_seed(runs):
    """True for run names without a seed suffix (the original split and training seed)."""
    return runs.astype(str).map(lambda r: base_name(r) == r)


def select_lambda(grid, keep_dice):
    """(λ*, fallback) from the segloss<λ> rows of `grid`: the best AUROC among the λ with dice_vs_stage1 >= keep_dice
    (ties: higher dice_vs_stage1, then smaller λ). If none qualifies: the λ with the highest dice_vs_stage1 (ties:
    higher AUROC, then smaller λ) and fallback=True. Rows with NaN AUROC never qualify; NaN dice rows are last."""
    g = grid[grid['variant'].astype(str).str.startswith(SEGLOSS)].copy()
    if g.empty:
        raise ValueError(f'no {SEGLOSS}<lambda> rows to select from')
    g['lam'] = g['variant'].astype(str).str[len(SEGLOSS):]
    g['lam_value'] = g['lam'].astype(float)
    ok = g[(g['dice_vs_stage1'] >= keep_dice) & g['auroc'].notna()]
    if len(ok):
        best = ok.sort_values(['auroc', 'dice_vs_stage1', 'lam_value'], ascending=[False, False, True],
                              kind='mergesort')
        return str(best['lam'].iloc[0]), False
    cand = g[g['dice_vs_stage1'].notna()]
    if cand.empty:
        raise ValueError(f'every {SEGLOSS}<lambda> row has NaN dice_vs_stage1')
    best = cand.sort_values(['dice_vs_stage1', 'auroc', 'lam_value'], ascending=[False, False, True],
                            na_position='last', kind='mergesort')
    return str(best['lam'].iloc[0]), True


def lambda_grid(df, model, dataset=''):
    """Val rows of the original seed for `model` (stage1, full, frozen, segloss<λ>), ordered full -> segloss by λ ->
    frozen -> stage1 (increasing anatomy constraint), for the AUROC vs anatomy trade-off curve."""
    g = df[(df['split'] == 'val') & (df['model'] == model) & is_original_seed(df['run'])].copy()
    if dataset:
        g = g[g['dataset'] == dataset]
    if g['dataset'].nunique() > 1:
        raise ValueError(f'val rows of {model} span datasets {sorted(g["dataset"].unique())}; pass --dataset_tag')
    if g['variant'].duplicated().any():
        raise ValueError(f'duplicated val rows for {model}: {g.loc[g["variant"].duplicated(), "variant"].tolist()}')
    variant = g['variant'].astype(str)
    g['lam'] = np.where(variant.str.startswith(SEGLOSS), variant.str[len(SEGLOSS):], '')
    order = {'full': 0, 'frozen': 2, STAGE1: 3}
    g['_o1'] = variant.map(lambda v: 1 if v.startswith(SEGLOSS) else order.get(v, 4))
    g['_o2'] = pd.to_numeric(g['lam'], errors='coerce')
    g = g.sort_values(['_o1', '_o2', 'variant'], kind='mergesort').drop(columns=['_o1', '_o2'])
    return g.reset_index(drop=True)


def select(args):
    out_dir = run_dir(args, EXPERIMENT)
    args.task = 'NCex_E6-select'
    init_wandb(args, EXPERIMENT)
    grid = lambda_grid(read_anatomy(out_dir), args.select_model, args.dataset_tag)
    lam, fallback = select_lambda(grid, args.keep_dice)
    grid['selected'] = grid['variant'] == f'{SEGLOSS}{lam}'
    grid['keep_dice'] = args.keep_dice
    grid.to_csv(os.path.join(out_dir, 'lambda_grid.csv'), index=False)
    with open(os.path.join(out_dir, 'selected_lambda.txt'), 'w') as f:
        f.write(lam + '\n')
    if fallback:
        write_alert(out_dir, 'E6_lambda_fallback', f'E6 select: no lambda keeps dice_vs_stage1 >= {args.keep_dice}',
                    f'Fell back to lambda={lam}, the highest dice_vs_stage1 on val. See lambda_grid.csv.')
    cols = (['variant', 'lam', 'auroc', 'acc', 'dice_vs_stage1', 'layer_dice_gt', 'retina_dice_gt']
            + CKA_COLS + DCKA_COLS)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(grid[cols + ['selected']].round(4).to_string(index=False))
    print('grid rows (check that every part belongs to the current λ grid):')
    for r in grid.itertuples():
        print(f'  {r.variant}: resume={r.resume}  part={os.path.join(out_dir, "parts", f"{r.run}-{r.split}.csv")}')
    print(f'lambda* = {lam}{" (FALLBACK)" if fallback else ""} -> {os.path.join(out_dir, "selected_lambda.txt")}')
    wandb.run.summary.update({'selected_lambda': lam, 'fallback': fallback})
    wandb.log({'lambda_grid': wandb.Table(dataframe=grid)})
    wandb.finish()
    return lam, fallback


def aggregate_seeds(df):
    """Test rows grouped by base_name(run): n replicates (group size), and per metric mean / sd (ddof 1) / n (the
    non-NaN count, so a NaN replicate shows)."""
    t = df[df['split'] == 'test'].copy()
    t['group'] = t['run'].astype(str).map(base_name)
    out = []
    for group, g in t.groupby('group', sort=True):
        row = {'group': group, 'model': g['model'].iloc[0], 'variant': g['variant'].iloc[0],
               'dataset': g['dataset'].iloc[0], 'n': len(g),
               'replicates': ' '.join(sorted(f'{a}/{b}' for a, b in zip(g['split_seed'], g['seed'])))}
        for m in METRICS:
            v = pd.to_numeric(g[m], errors='coerce')
            row[f'{m}_mean'], row[f'{m}_sd'], row[f'{m}_n'] = v.mean(), v.std(ddof=1), int(v.notna().sum())
        out.append(row)
    return pd.DataFrame(out)


def aggregate(args):
    out_dir = run_dir(args, EXPERIMENT)
    args.task = 'NCex_E6-aggregate'
    init_wandb(args, EXPERIMENT)
    summary = aggregate_seeds(read_anatomy(out_dir))
    summary.to_csv(os.path.join(out_dir, 'anatomy_multiseed.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(summary.round(4).to_string(index=False))
    wandb.log({'anatomy_multiseed': wandb.Table(dataframe=summary)})
    wandb.finish()
    return summary


MODES = {'run': run, 'merge': merge, 'select': select, 'aggregate': aggregate}


def main(argv=None):
    args = get_args_parser().parse_args(argv)
    return MODES[args.mode](args)


if __name__ == '__main__':
    main()
