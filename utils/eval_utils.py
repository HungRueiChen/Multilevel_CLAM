import itertools
import numpy as np
import torch
import torch.nn.functional as F
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.model_mil import MIL_fc, MIL_fc_mc
from models.model_clam import CLAM_SB, CLAM_MB
from models.model import CLAM_MultiLevel
from utils.utils import get_split_loader, get_simple_loader, calculate_error
from utils.core_utils import Accuracy_Logger

from sklearn.metrics import (
    roc_auc_score, roc_curve, auc,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    balanced_accuracy_score,
)
from sklearn.preprocessing import label_binarize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model init ────────────────────────────────────────────────────────────────

def initiate_model(args, ckpt_path):
    print('Init Model')
    model_dict = {
        'dropout': args.drop_out,
        'n_classes': args.n_classes,
        'embed_dim': args.embed_dim,
    }

    if args.model_type in ['clam_sb', 'clam_mb', 'multi'] and args.model_size is not None:
        model_dict['size_arg'] = args.model_size

    if args.model_type == 'clam_sb':
        model = CLAM_SB(**model_dict)
    elif args.model_type == 'clam_mb':
        model = CLAM_MB(**model_dict)
    elif args.model_type == 'multi':
        if hasattr(args, 'deeper_head'):
            model_dict['deeper_head'] = args.deeper_head
        model = CLAM_MultiLevel(**model_dict)
    else:  # mil
        model = MIL_fc_mc(**model_dict) if args.n_classes > 2 else MIL_fc(**model_dict)

    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_clean = {k.replace('.module', ''): v
                  for k, v in ckpt.items() if 'instance_loss_fn' not in k}
    model.load_state_dict(ckpt_clean, strict=True)
    model.to(device)
    model.eval()
    return model


# ── Metrics & plots ───────────────────────────────────────────────────────────

def compute_metrics(all_labels, all_preds, all_probs, n_classes):
    """Return dict of scalar metrics."""
    metrics = {}

    # Basic
    metrics['accuracy']          = float(np.mean(all_labels == all_preds))
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(all_labels, all_preds))
    metrics['f1_macro']          = float(f1_score(all_labels, all_preds, average='macro',  zero_division=0))
    metrics['f1_micro']          = float(f1_score(all_labels, all_preds, average='micro',  zero_division=0))
    metrics['matthews_CC']       = float(matthews_corrcoef(all_labels, all_preds))
    metrics['cohen_kappa']       = float(cohen_kappa_score(all_labels, all_preds))

    # AUC
    if len(np.unique(all_labels)) < 2:
        metrics['macro_auc'] = float('nan')
        metrics['micro_auc'] = float('nan')
        return metrics

    if n_classes == 2:
        metrics['macro_auc'] = float(roc_auc_score(all_labels, all_probs[:, 1]))
        metrics['micro_auc'] = metrics['macro_auc']
    else:
        bin_labels = label_binarize(all_labels, classes=list(range(n_classes)))
        # macro AUC (average of per-class OvR AUCs)
        per_class_auc = []
        for c in range(n_classes):
            if c in all_labels:
                fpr, tpr, _ = roc_curve(bin_labels[:, c], all_probs[:, c])
                per_class_auc.append(auc(fpr, tpr))
            else:
                per_class_auc.append(float('nan'))
        metrics['macro_auc'] = float(np.nanmean(per_class_auc))
        # micro AUC (treat all classes together)
        fpr_m, tpr_m, _ = roc_curve(bin_labels.ravel(), all_probs.ravel())
        metrics['micro_auc'] = float(auc(fpr_m, tpr_m))

    return metrics


def plot_confusion_matrix(all_labels, all_preds, class_names, save_dir, prefix=''):
    n = len(class_names)
    cm      = confusion_matrix(all_labels, all_preds, labels=list(range(n)))
    cm_norm = confusion_matrix(all_labels, all_preds, labels=list(range(n)), normalize='true')

    fig, axes = plt.subplots(1, 2, figsize=(max(10, n * 2.5), max(4, n * 1.5)))
    for ax, mtx, title in zip(axes,
                               [cm, cm_norm.round(3)],
                               ['Confusion Matrix', 'Normalized Confusion Matrix']):
        im = ax.imshow(mtx, interpolation='nearest', cmap=plt.cm.Blues,
                       vmin=0, vmax=(1 if 'Normalized' in title else None))
        plt.colorbar(im, ax=ax)
        ticks = np.arange(n)
        ax.set_xticks(ticks); ax.set_xticklabels(class_names, rotation=30, ha='right', fontsize=9)
        ax.set_yticks(ticks); ax.set_yticklabels(class_names, fontsize=9)
        thresh = mtx.max() / 2.
        for i, j in itertools.product(range(n), range(n)):
            ax.text(j, i, mtx[i, j],
                    ha='center', va='center', fontsize=10,
                    color='white' if mtx[i, j] > thresh else 'black')
        ax.set_ylabel('Ground Truth'); ax.set_xlabel('Prediction')
        ax.set_title(title)

    plt.tight_layout()
    fname = '{}_confusion_matrix.png'.format(prefix) if prefix else 'confusion_matrix.png'
    fig.savefig(os.path.join(save_dir, fname), dpi=100, bbox_inches='tight')
    plt.close(fig)


def plot_roc_curves(all_labels, all_probs, class_names, save_dir, prefix=''):
    n = len(class_names)
    bin_labels = label_binarize(all_labels, classes=list(range(n)))
    colors = plt.cm.tab10(np.linspace(0, 1, n))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Per-class OvR
    ax = axes[0]
    for i, (cls, col) in enumerate(zip(class_names, colors)):
        if i in all_labels:
            fpr, tpr, _ = roc_curve(bin_labels[:, i], all_probs[:, i])
            area = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=col, lw=1.5, label='{} AUC={:.3f}'.format(cls, area))
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title('Per-class ROC (OvR)')
    ax.legend(loc='lower right', fontsize=8)

    # Micro & macro
    ax = axes[1]
    fpr_mi, tpr_mi, _ = roc_curve(bin_labels.ravel(), all_probs.ravel())
    auc_mi = auc(fpr_mi, tpr_mi)

    fpr_grid = np.linspace(0, 1, 1001)
    mean_tpr = np.zeros_like(fpr_grid)
    cnt = 0
    for i in range(n):
        if i in all_labels:
            fpr_i, tpr_i, _ = roc_curve(bin_labels[:, i], all_probs[:, i])
            mean_tpr += np.interp(fpr_grid, fpr_i, tpr_i)
            cnt += 1
    mean_tpr /= max(cnt, 1)
    auc_ma = auc(fpr_grid, mean_tpr)

    ax.plot(fpr_mi, tpr_mi, color='red',  lw=1.5, label='micro AUC={:.3f}'.format(auc_mi))
    ax.plot(fpr_grid, mean_tpr, color='blue', lw=1.5, label='macro AUC={:.3f}'.format(auc_ma))
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title('Micro / Macro ROC')
    ax.legend(loc='lower right', fontsize=9)

    plt.tight_layout()
    fname = '{}_roc_curves.png'.format(prefix) if prefix else 'roc_curves.png'
    fig.savefig(os.path.join(save_dir, fname), dpi=100, bbox_inches='tight')
    plt.close(fig)


# ── Summary functions ─────────────────────────────────────────────────────────

def summary_multi(model, split_dataset, args, save_dir):
    """Inference + metrics for CLAM_MultiLevel (3-level input)."""
    loader = get_split_loader(split_dataset, use_multi=True)

    n_classes   = args.n_classes
    class_names = args.class_names

    all_probs  = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader), dtype=int)
    all_preds  = np.zeros(len(loader), dtype=int)
    slide_ids  = split_dataset.slide_data['slide_id'].reset_index(drop=True)

    with torch.no_grad():
        for idx, (lv0, lv1, lv2, label) in enumerate(loader):
            lv0 = lv0.to(device); lv1 = lv1.to(device); lv2 = lv2.to(device)
            label = label.to(device)
            logits, Y_prob, Y_hat, _, _, _ = model(lv0, lv1, lv2)
            all_probs[idx]  = Y_prob.cpu().numpy()
            all_labels[idx] = label.item()
            all_preds[idx]  = Y_hat.item()

    metrics = compute_metrics(all_labels, all_preds, all_probs, n_classes)
    plot_confusion_matrix(all_labels, all_preds, class_names, save_dir)
    plot_roc_curves(all_labels, all_probs, class_names, save_dir)

    results = {'slide_id': slide_ids, 'Y': all_labels, 'Y_hat': all_preds}
    for c in range(n_classes):
        results['p_{}'.format(c)] = all_probs[:, c]
    df = pd.DataFrame(results)
    return df, metrics


def summary_single(model, split_dataset, args, save_dir):
    """Inference + metrics for single-level models (clam_sb/mb, mil)."""
    loader = get_simple_loader(split_dataset)

    n_classes   = args.n_classes
    class_names = args.class_names

    all_probs  = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader), dtype=int)
    all_preds  = np.zeros(len(loader), dtype=int)
    slide_ids  = split_dataset.slide_data['slide_id'].reset_index(drop=True)

    with torch.no_grad():
        for idx, (data, label) in enumerate(loader):
            data  = data.to(device)
            label = label.to(device)
            logits, Y_prob, Y_hat, _, _ = model(data)
            all_probs[idx]  = Y_prob.cpu().numpy()
            all_labels[idx] = label.item()
            all_preds[idx]  = Y_hat.item()

    metrics = compute_metrics(all_labels, all_preds, all_probs, n_classes)
    plot_confusion_matrix(all_labels, all_preds, class_names, save_dir)
    plot_roc_curves(all_labels, all_probs, class_names, save_dir)

    results = {'slide_id': slide_ids, 'Y': all_labels, 'Y_hat': all_preds}
    for c in range(n_classes):
        results['p_{}'.format(c)] = all_probs[:, c]
    df = pd.DataFrame(results)
    return df, metrics
