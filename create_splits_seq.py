"""
Stratified K-Fold Cross-Validation Split Generator

Creates proper stratified k-fold splits where:
- Each case appears in exactly 1 test set and 1 validation set across all folds
- Train:Val:Test ratio is 3:1:1 (with k=5)
- Disease classes are evenly distributed across groups

Usage:
    python create_splits_seq.py \
        --csv_path dataset_csv/KVGH_cytology_merge_aml.csv \
        --output_dir splits/KVGH_Multilevel_Classification_100 \
        --k 5 --seed 1
"""

import os
import argparse
import numpy as np
import pandas as pd


def stratified_group_assignment(df, k, seed):
    """
    Divide all cases into k groups, stratified by disease class.

    For each class, shuffles slide IDs and assigns them round-robin to k groups.
    This ensures each group has approximately the same number of slides per class.

    Args:
        df: DataFrame with 'slide_id' and 'label' columns
        k: number of groups (folds)
        seed: random seed for reproducibility

    Returns:
        groups: list of k lists, each containing slide_ids for that group
    """
    rng = np.random.default_rng(seed)
    groups = [[] for _ in range(k)]

    classes = sorted(df['label'].unique())
    print(f"\nDetected {len(classes)} classes: {classes}")

    for cls in classes:
        cls_ids = df[df['label'] == cls]['slide_id'].values.tolist()
        rng.shuffle(cls_ids)
        for idx, sid in enumerate(cls_ids):
            groups[idx % k].append(sid)

    # Print group summary
    for g_idx, group in enumerate(groups):
        group_labels = df[df['slide_id'].isin(group)]['label'].value_counts().to_dict()
        print(f"  Group {g_idx}: {len(group)} slides — {group_labels}")

    return groups


def create_fold_splits(groups, k):
    """
    Create k folds from the groups using rotation.

    For fold i:
        - Test = group[i]
        - Val  = group[(i+1) % k]
        - Train = remaining groups

    Args:
        groups: list of k lists of slide_ids
        k: number of folds

    Returns:
        folds: list of k dicts, each with 'train', 'val', 'test' keys
    """
    folds = []
    for i in range(k):
        test_ids = groups[i]
        val_ids = groups[(i + 1) % k]
        train_ids = []
        for j in range(k):
            if j != i and j != (i + 1) % k:
                train_ids.extend(groups[j])

        folds.append({
            'train': sorted(train_ids),
            'val': sorted(val_ids),
            'test': sorted(test_ids),
        })
    return folds


def save_splits_csv(fold, fold_idx, output_dir):
    """
    Save splits_{i}.csv in columnar format: columns = [train, val, test],
    rows filled with slide_ids, shorter columns padded with NaN.
    """
    train = fold['train']
    val = fold['val']
    test = fold['test']

    max_len = max(len(train), len(val), len(test))

    # Pad shorter lists with None
    def pad(lst, length):
        return lst + [None] * (length - len(lst))

    df = pd.DataFrame({
        'train': pad(train, max_len),
        'val': pad(val, max_len),
        'test': pad(test, max_len),
    })

    path = os.path.join(output_dir, f'splits_{fold_idx}.csv')
    df.to_csv(path)
    print(f"  Saved {path}")


def save_splits_bool_csv(fold, fold_idx, output_dir):
    """
    Save splits_{i}_bool.csv: index = slide_id, columns = [train, val, test],
    values = True/False.
    """
    rows = []
    for split_name in ['train', 'val', 'test']:
        for sid in fold[split_name]:
            rows.append({
                'slide_id': sid,
                'train': split_name == 'train',
                'val': split_name == 'val',
                'test': split_name == 'test',
            })

    df = pd.DataFrame(rows).set_index('slide_id')
    path = os.path.join(output_dir, f'splits_{fold_idx}_bool.csv')
    df.to_csv(path)
    print(f"  Saved {path}")


def save_splits_descriptor_csv(fold, fold_idx, output_dir, full_df):
    """
    Save splits_{i}_descriptor.csv: index = class labels,
    columns = [train, val, test], values = counts per class per split.
    """
    classes = sorted(full_df['label'].unique())
    descriptor = {}

    for split_name in ['train', 'val', 'test']:
        split_ids = fold[split_name]
        split_df = full_df[full_df['slide_id'].isin(split_ids)]
        counts = split_df['label'].value_counts()
        descriptor[split_name] = {cls: counts.get(cls, 0) for cls in classes}

    desc_df = pd.DataFrame(descriptor, index=classes)
    desc_df.index.name = ''
    path = os.path.join(output_dir, f'splits_{fold_idx}_descriptor.csv')
    desc_df.to_csv(path)
    print(f"  Saved {path}")


def main():
    parser = argparse.ArgumentParser(
        description='Stratified K-Fold Cross-Validation Split Generator'
    )
    parser.add_argument('--csv_path', type=str, required=True,
                        help='Path to CSV with slide_id and label columns '
                             '(also accepts New_Image_ID/StudyGroup format)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save split CSV files')
    parser.add_argument('--k', type=int, default=5,
                        help='Number of folds (default: 5)')
    parser.add_argument('--seed', type=int, default=1,
                        help='Random seed (default: 1)')

    args = parser.parse_args()

    # Load CSV
    df = pd.read_csv(args.csv_path, encoding='utf-8-sig')

    # Handle alternative column names (e.g. from KVGH_all.csv)
    if 'New_Image_ID' in df.columns and 'StudyGroup' in df.columns:
        df = df.rename(columns={'New_Image_ID': 'slide_id', 'StudyGroup': 'label'})
    elif 'slide_id' not in df.columns or 'label' not in df.columns:
        raise ValueError(
            f"CSV must have 'slide_id'+'label' or 'New_Image_ID'+'StudyGroup' columns. "
            f"Found: {list(df.columns)}"
        )

    # Keep only the columns we need
    df = df[['slide_id', 'label']].dropna().reset_index(drop=True)

    print(f"Loaded {len(df)} slides from {args.csv_path}")
    print(f"Class distribution:\n{df['label'].value_counts().to_string()}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: Stratified grouping
    print(f"\nCreating {args.k} stratified groups (seed={args.seed})...")
    groups = stratified_group_assignment(df, args.k, args.seed)

    # Step 2: Create fold splits via rotation
    print(f"\nGenerating {args.k} folds (train:val:test = {args.k-2}:1:1)...")
    folds = create_fold_splits(groups, args.k)

    # Step 3: Save output files
    for i, fold in enumerate(folds):
        print(f"\nFold {i}: train={len(fold['train'])}, "
              f"val={len(fold['val'])}, test={len(fold['test'])}")
        save_splits_csv(fold, i, args.output_dir)
        save_splits_bool_csv(fold, i, args.output_dir)
        save_splits_descriptor_csv(fold, i, args.output_dir, df)

    # Verification summary
    print("\n" + "=" * 50)
    print("VERIFICATION SUMMARY")
    print("=" * 50)
    all_slides = set(df['slide_id'])
    test_union = set()
    val_union = set()
    for i, fold in enumerate(folds):
        train_set = set(fold['train'])
        val_set = set(fold['val'])
        test_set = set(fold['test'])

        # No overlap within fold
        assert train_set & val_set == set(), f"Fold {i}: train/val overlap!"
        assert train_set & test_set == set(), f"Fold {i}: train/test overlap!"
        assert val_set & test_set == set(), f"Fold {i}: val/test overlap!"

        # All slides accounted for
        assert train_set | val_set | test_set == all_slides, \
            f"Fold {i}: not all slides covered!"

        test_union |= test_set
        val_union |= val_set

    assert test_union == all_slides, "Not all slides appear in a test set!"
    assert val_union == all_slides, "Not all slides appear in a validation set!"

    print("✓ Every slide appears in exactly 1 test set across folds")
    print("✓ Every slide appears in exactly 1 validation set across folds")
    print("✓ No overlap between train/val/test within any fold")
    print("✓ All slides accounted for in every fold")
    print(f"\nSplits saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
