import pdb
import os
import pandas as pd
from dataset_modules.dataset_generic import Generic_WSI_Classification_Dataset, Generic_MIL_Dataset, save_splits
import argparse
import numpy as np
import time

parser = argparse.ArgumentParser(description='Creating splits for whole slide classification')
parser.add_argument('--label_frac', type=float, default= 1.0,
                    help='fraction of labels (default: 1)')
parser.add_argument('--seed', type=int, default=1,
                    help='random seed (default: 1)')
parser.add_argument('--k', type=int, default=5,
                    help='number of splits (default: 5)')
parser.add_argument('--task', type=str, choices=['task_1_tumor_vs_normal', 'task_2_tumor_subtyping', 'KVGH_Multilevel_Classification'])
parser.add_argument('--val_frac', type=float, default= 0.2,
                    help='fraction of labels for validation (default: 0.2)')
parser.add_argument('--test_frac', type=float, default= 0.2,
                    help='fraction of labels for test (default: 0.2)')

args = parser.parse_args()

# Load the original CSV file
input_file = "/media/chia/_note/16tb1/KVGH_all/KVGH_all.csv"
output_file = "/media/chia/_note/16tb2/Multilevel_Hema_Cancer_Classification/Multilevel_Hema_Classifier/CLAM/dataset_csv/KVGH_cytology_merge_aml.csv"
df = pd.read_csv(input_file)

# Create a new DataFrame with renamed and new columns
df_transformed = pd.DataFrame({
    "slide_id": df["New_Image_ID"],
    "label": df["StudyGroup"]
})
# Replace "APL" with "AML" in the 'label' column
df_transformed["label"] = df_transformed["label"].replace("APL", "AML")
# Add dummy 'case_id' column identical to 'slide_id'
df_transformed["case_id"] = df_transformed["slide_id"]
df_transformed.to_csv(output_file, index=False)
print(f'Transformed file saved as {output_file}')


if args.task == 'task_1_tumor_vs_normal':
    args.n_classes=2
    dataset = Generic_WSI_Classification_Dataset(csv_path = 'dataset_csv/tumor_vs_normal_dummy_clean.csv',
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            label_dict = {'normal_tissue':0, 'tumor_tissue':1},
                            patient_strat=True,
                            ignore=[])

elif args.task == 'task_2_tumor_subtyping':
    args.n_classes=3
    dataset = Generic_WSI_Classification_Dataset(csv_path = 'dataset_csv/tumor_subtyping_dummy_clean.csv',
                            shuffle = False, 
                            seed = args.seed, 
                            print_info = True,
                            label_dict = {'subtype_1':0, 'subtype_2':1, 'subtype_3':2},
                            patient_strat= True,
                            patient_voting='maj',
                            ignore=[])

elif args.task == 'KVGH_Multilevel_Classification':
    args.n_classes=3
    dataset = Generic_WSI_Classification_Dataset(csv_path = output_file,
                            shuffle = True, 
                            seed = None, 
                            print_info = True,
                            label_dict = {'AML': 0, 'ALL': 1, 'MM': 2},
                            patient_strat= True,
                            patient_voting='maj',
                            ignore=[])

else:
    raise NotImplementedError

num_slides_cls = np.array([len(cls_ids) for cls_ids in dataset.patient_cls_ids])
val_num = np.round(num_slides_cls * args.val_frac).astype(int)
test_num = np.round(num_slides_cls * args.test_frac).astype(int)

if __name__ == '__main__':
    if args.label_frac > 0:
        label_fracs = [args.label_frac]
    else:
        label_fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    
    for lf in label_fracs:
        split_dir = '/media/chia/_note/16tb2/Multilevel_Hema_Cancer_Classification/Multilevel_Hema_Classifier/CLAM/splits/'+ str(args.task) + '_{}'.format(int(lf * 100))
        os.makedirs(split_dir, exist_ok=True)
        dataset.create_splits(k = args.k, val_num = val_num, test_num = test_num, label_frac=lf)
        for i in range(args.k):
            dataset.set_splits()
            descriptor_df = dataset.test_split_gen(return_descriptor=True)
            splits = dataset.return_splits(from_id=True)
            save_splits(splits, ['train', 'val', 'test'], os.path.join(split_dir, 'splits_{}.csv'.format(i)))
            save_splits(splits, ['train', 'val', 'test'], os.path.join(split_dir, 'splits_{}_bool.csv'.format(i)), boolean_style=True)
            descriptor_df.to_csv(os.path.join(split_dir, 'splits_{}_descriptor.csv'.format(i)))



