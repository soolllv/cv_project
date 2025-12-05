import os
import glob
import json
import shutil
from sklearn.model_selection import train_test_split

# Configuration
data_root = "./data"
task_id = 17  # Common task ID for LiTS in nnUNet
task_name = "LiTS"
nnunet_raw = os.environ.get("nnUNet_raw")
test_size = 0.2
random_seed = 42

# Get all files (LiTS uses volume-X.nii and segmentation-X.nii)
volumes = sorted(glob.glob(os.path.join(data_root, "volume-*.nii*")))
segs = sorted(glob.glob(os.path.join(data_root, "segmentation-*.nii*")))

assert len(volumes) == len(segs), f"Mismatch: {len(volumes)} volumes, {len(segs)} segmentations"

# Split into train and test
train_vols, test_vols, train_segs, test_segs = train_test_split(
    volumes, segs, test_size=test_size, random_state=random_seed, shuffle=True
)

print(f"Total LiTS cases: {len(volumes)}")
print(f"Train: {len(train_vols)} cases ({(1-test_size)*100:.0f}%)")
print(f"Test: {len(test_vols)} cases ({test_size*100:.0f}%)\n")

# Create folder structure
task_folder = os.path.join(nnunet_raw, f"Dataset{task_id:03d}_{task_name}")
imagesTr = os.path.join(task_folder, "imagesTr")
labelsTr = os.path.join(task_folder, "labelsTr")
imagesTs = os.path.join(task_folder, "imagesTs")
labelsTs = os.path.join(task_folder, "labelsTs")
os.makedirs(imagesTr, exist_ok=True)
os.makedirs(labelsTr, exist_ok=True)
os.makedirs(imagesTs, exist_ok=True)
os.makedirs(labelsTs, exist_ok=True)

# Convert training set
train_case_ids = []
for idx, (vol, seg) in enumerate(zip(train_vols, train_segs), start=1):
    case_id = f"LiTS_{idx:03d}"
    train_case_ids.append(case_id)
    shutil.copy(vol, os.path.join(imagesTr, f"{case_id}_0000.nii.gz"))
    shutil.copy(seg, os.path.join(labelsTr, f"{case_id}.nii.gz"))

# Convert test set - FIXED: added zip()
test_case_ids = []
for idx, (vol, seg) in enumerate(zip(test_vols, test_segs), start=1):
    case_id = f"LiTS_test_{idx:03d}"
    test_case_ids.append(case_id)
    shutil.copy(vol, os.path.join(imagesTs, f"{case_id}_0000.nii.gz"))
    shutil.copy(seg, os.path.join(labelsTs, f"{case_id}.nii.gz"))

print(f"✓ Converted {len(train_case_ids)} training cases")
print(f"✓ Converted {len(test_case_ids)} test cases\n")

# Create dataset.json for LiTS (multi-class: background, liver, tumor)
dataset_json = {
    "channel_names": {
        "0": "CT"
    },
    "labels": {
        "background": 0,
        "liver": 1,
        "tumor": 2
    },
    "numTraining": len(train_case_ids),
    "numTest": len(test_case_ids),
    "file_ending": ".nii.gz"
}

json_path = os.path.join(task_folder, "dataset.json")
with open(json_path, 'w') as f:
    json.dump(dataset_json, f, indent=4)

print(f"✓ Created dataset.json with LiTS labels (background, liver, tumor)")
print(f"\n=== LiTS dataset ready at: {task_folder} ===")
print(f"\nNext steps:")
print(f"1. nnUNetv2_plan_and_preprocess -d {task_id} --verify_dataset_integrity")
print(f"2. nnUNetv2_train {task_id} 3d_fullres 0")
print(f"3. nnUNetv2_predict -i {imagesTs} -o ./predictions -d {task_id} -c 3d_fullres -f 0")

