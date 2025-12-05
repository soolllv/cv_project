import os
import glob
import SimpleITK as sitk
from tqdm import tqdm

# Paths
nnunet_raw = os.environ.get("nnUNet_raw")
task_folder = os.path.join(nnunet_raw, "Dataset017_LiTS")
imagesTr = os.path.join(task_folder, "imagesTr")
labelsTr = os.path.join(task_folder, "labelsTr")
imagesTs = os.path.join(task_folder, "imagesTs")
labelsTs = os.path.join(task_folder, "labelsTs")

def fix_segmentation_metadata(img_path, seg_path):
    """Copy image metadata (spacing, origin, direction) to segmentation"""
    # Read image and segmentation
    img = sitk.ReadImage(img_path)
    seg = sitk.ReadImage(seg_path)
    
    # Check if shapes match
    if img.GetSize() != seg.GetSize():
        print(f"ERROR: Size mismatch for {os.path.basename(seg_path)}")
        print(f"  Image size: {img.GetSize()}, Seg size: {seg.GetSize()}")
        return False
    
    # Copy metadata from image to segmentation
    seg.SetSpacing(img.GetSpacing())
    seg.SetOrigin(img.GetOrigin())
    seg.SetDirection(img.GetDirection())
    
    # Save corrected segmentation
    sitk.WriteImage(seg, seg_path)
    return True

# Fix training segmentations
print("Fixing training segmentations...")
train_images = sorted(glob.glob(os.path.join(imagesTr, "*_0000.nii.gz")))
for img_path in tqdm(train_images):
    case_id = os.path.basename(img_path).replace("_0000.nii.gz", "")
    seg_path = os.path.join(labelsTr, f"{case_id}.nii.gz")
    
    if os.path.exists(seg_path):
        fix_segmentation_metadata(img_path, seg_path)

# Fix test segmentations
print("\nFixing test segmentations...")
test_images = sorted(glob.glob(os.path.join(imagesTs, "*_0000.nii.gz")))
for img_path in tqdm(test_images):
    case_id = os.path.basename(img_path).replace("_0000.nii.gz", "")
    seg_path = os.path.join(labelsTs, f"{case_id}.nii.gz")
    
    if os.path.exists(seg_path):
        fix_segmentation_metadata(img_path, seg_path)

print("\n✓ Metadata fixed! Now run preprocessing again.")

