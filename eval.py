from __future__ import print_function

import numpy as np
import argparse
import torch
import os
import pandas as pd
from utils.utils import *
from dataset_modules.dataset_generic import Generic_MIL_Dataset, save_splits
from utils.eval_utils import initiate_model, summary_single, summary_multi

# Evaluation settings
parser = argparse.ArgumentParser(description='CLAM Evaluation Script')
parser.add_argument('--data_root_dir', type=str, default=None)
parser.add_argument('--results_dir', type=str, default='./results')
parser.add_argument('--save_exp_code', type=str, default=None)
parser.add_argument('--models_exp_code', type=str, default=None)
parser.add_argument('--splits_dir', type=str, default=None)
parser.add_argument('--model_size', type=str, choices=['small', 'big'], default='small')
parser.add_argument('--model_type', type=str,
                    choices=['clam_sb', 'clam_mb', 'mil', 'multi'], default='clam_sb')
parser.add_argument('--levels', type=int, nargs='+', default=[0, 1, 2])
parser.add_argument('--k', type=int, default=10)
parser.add_argument('--k_start', type=int, default=-1)
parser.add_argument('--k_end', type=int, default=-1)
parser.add_argument('--fold', type=int, default=-1)
parser.add_argument('--split', type=str, choices=['train', 'val', 'test', 'all'], default='test')
parser.add_argument('--task', type=str,
                    choices=['task_1_tumor_vs_normal', 'task_2_tumor_subtyping',
                             'KVGH_Multilevel', 'TVGH_Multilevel'])
parser.add_argument('--drop_out', type=float, default=0.25)
parser.add_argument('--embed_dim', type=int, default=1024)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--deeper_head', action='store_true', default=False,
                    help='use deeper FC head (must match training config)')
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

args.models_dir = os.path.join(args.results_dir, str(args.models_exp_code))
args.save_dir = args.models_dir
os.makedirs(args.save_dir, exist_ok=True)

if args.splits_dir is None:
    args.splits_dir = args.models_dir

assert os.path.isdir(args.models_dir)
assert os.path.isdir(args.splits_dir)

settings = {
    'task': args.task, 'split': args.split,
    'save_dir': args.save_dir, 'models_dir': args.models_dir,
    'model_type': args.model_type, 'drop_out': args.drop_out,
    'model_size': args.model_size, 'embed_dim': args.embed_dim,
}
with open(os.path.join(args.save_dir, 'eval_experiment_{}.txt'.format(args.save_exp_code)), 'w') as f:
    print(settings, file=f)
print(settings)

# ── Dataset ──────────────────────────────────────────────────────────────────
if args.task == 'task_1_tumor_vs_normal':
    args.n_classes = 2
    args.class_names = ['normal_tissue', 'tumor_tissue']
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/tumor_vs_normal_dummy_clean.csv',
        data_dir=os.path.join(args.data_root_dir, 'tumor_vs_normal_resnet_features'),
        shuffle=False, print_info=True,
        label_dict={'normal_tissue': 0, 'tumor_tissue': 1},
        levels=args.levels, patient_strat=False, ignore=[])

elif args.task == 'task_2_tumor_subtyping':
    args.n_classes = 3
    args.class_names = ['subtype_1', 'subtype_2', 'subtype_3']
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/tumor_subtyping_dummy_clean.csv',
        data_dir=os.path.join(args.data_root_dir, 'tumor_subtyping_resnet_features'),
        shuffle=False, print_info=True,
        label_dict={'subtype_1': 0, 'subtype_2': 1, 'subtype_3': 2},
        levels=args.levels, patient_strat=False, ignore=[])

elif args.task == 'KVGH_Multilevel':
    assert args.model_type == 'multi' and len(args.levels) == 3
    args.n_classes = 3
    args.class_names = ['AML', 'ALL', 'MM']
    dataset = Generic_MIL_Dataset(
        csv_path=os.path.join(os.path.dirname(__file__),
                              'dataset_csv/KVGH_cytology_merge_aml.csv'),
        data_dir=os.path.join(args.data_root_dir, 'KVGH_feat'),
        shuffle=False, seed=args.seed, print_info=True,
        label_dict={'AML': 0, 'ALL': 1, 'MM': 2},
        levels=args.levels, patient_strat=True, ignore=[])

elif args.task == 'TVGH_Multilevel':
    assert args.model_type == 'multi' and len(args.levels) == 3
    args.n_classes = 5
    args.class_names = ['ALL', 'AML_APL', 'CML', 'Lymphoma_CLL', 'MM']
    dataset = Generic_MIL_Dataset(
        csv_path=os.path.join(os.path.dirname(__file__),
                              'dataset_csv/TVGH_cytology.csv'),
        data_dir=os.path.join(args.data_root_dir, 'TVGH_feat'),
        shuffle=False, seed=args.seed, print_info=True,
        label_dict={'ALL': 0, 'AML_APL': 1, 'CML': 2, 'Lymphoma_CLL': 3, 'MM': 4},
        levels=args.levels, patient_strat=True, ignore=[])

else:
    raise NotImplementedError

# ── Fold setup ────────────────────────────────────────────────────────────────
start = 0 if args.k_start == -1 else args.k_start
end   = args.k if args.k_end == -1 else args.k_end
folds = list(range(start, end)) if args.fold == -1 else [args.fold]

ckpt_paths = [os.path.join(args.models_dir, 's_{}_checkpoint.pt'.format(f)) for f in folds]
datasets_id = {'train': 0, 'val': 1, 'test': 2, 'all': -1}

summary_fn = summary_multi if args.model_type == 'multi' else summary_single

# ── Main loop ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    all_metrics = []

    for ckpt_idx, fold in enumerate(folds):
        print('\n========== Fold {} =========='.format(fold))

        if datasets_id[args.split] < 0:
            split_dataset = dataset
        else:
            csv_path = '{}/splits_{}.csv'.format(args.splits_dir, fold)
            datasets = dataset.return_splits(from_id=False, csv_path=csv_path)
            split_dataset = datasets[datasets_id[args.split]]

        model = initiate_model(args, ckpt_paths[ckpt_idx])
        fold_dir = os.path.join(args.save_dir, 'fold_{}'.format(fold))
        os.makedirs(fold_dir, exist_ok=True)

        df, metrics = summary_fn(model, split_dataset, args, fold_dir)
        df.to_csv(os.path.join(fold_dir, 'predictions.csv'), index=False)
        metrics['fold'] = fold
        all_metrics.append(metrics)

        print('Fold {} results:'.format(fold))
        for k, v in metrics.items():
            if k != 'fold':
                print('  {:25s} {:.4f}'.format(k, v))

    # ── Aggregate summary ─────────────────────────────────────────────────────
    summary_df = pd.DataFrame(all_metrics).set_index('fold')

    mean_row = summary_df.mean().rename('mean')
    std_row  = summary_df.std().rename('std')
    summary_df = pd.concat([summary_df, mean_row.to_frame().T, std_row.to_frame().T])

    save_name = 'summary.csv' if len(folds) == args.k else \
                'summary_partial_{}_{}.csv'.format(folds[0], folds[-1])
    summary_df.to_csv(os.path.join(args.save_dir, save_name))
    print('\nAggregate results saved to', os.path.join(args.save_dir, save_name))
    print(summary_df)
