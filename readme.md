# Efficient Transfer Learning for Medical Image Segmentation

This repository implements transfer learning for medical image segmentation using nnU-Net.[web:4][web:6] We pretrain on BTCV and KITS datasets, then fine-tune on the LiTS (Liver Tumor Segmentation) dataset.[web:67][web:69]

## Overview

We investigate the effectiveness of transfer learning for liver and tumor segmentation by:
1. Pretraining nnU-Net models on BTCV and KITS19 datasets
2. Extracting checkpoints at different training stages (early, middle, final)
3. Fine-tuning these checkpoints on the LiTS dataset
4. Comparing performance across different pretraining stages[web:4][web:16]

## Datasets

### Pretraining Datasets
- **BTCV (Multi-Atlas Labeling Beyond the Cranial Vault)**: Abdominal multi-organ segmentation dataset
  - Task ID: Dataset501_BTCV_noLiv
- **KITS19 (Kidney Tumor Segmentation Challenge)**: Kidney and tumor segmentation
  - Task ID: Dataset001

### Target Dataset
- **LiTS (Liver Tumor Segmentation Challenge)**: Liver and tumor segmentation[web:67][web:72]
  - Task ID: Dataset017_LiTS
  - Classes: Background (0), Liver (1), Tumor (2)

## Repository Structure

.
├── scripts/ # Preprocessing and training scripts
├── pretraining/ # Pretrained model checkpoints
│ ├── btcv/
│ │ ├── early/ # 100 epochs checkpoint
│ │ ├── middle/ # 250 epochs checkpoint
│ │ └── final/ # Best validation Dice checkpoint
│ └── kits/
│ ├── early/ # 100 epochs checkpoint
│ ├── middle/ # 250 epochs checkpoint
│ └── final/ # Best validation Dice checkpoint
├── predictions/ # Model predictions on test set
├── results/ # Evaluation metrics and analysis
└── README.md



## Methodology

### 1. Pretraining Phase

We trained nnU-Net models on BTCV and KITS datasets until convergence, saving checkpoints at:
- **Early**: 100 epochs (early features)
- **Middle**: 250 epochs (intermediate learning)
- **Final**: Best validation Dice score (fully converged)[web:88]


### 2. Dataset Preparation

#### LiTS Preprocessing
We preprocessed LiTS using the same plans as the pretraining datasets to ensure architecture compatibility:[web:4][web:13]

Copy preprocessing plans from source dataset

cp $nnUNet_preprocessed/Dataset501_BTCV/nnUNetPlans.json
$nnUNet_preprocessed/Dataset017_LiTS/nnUNetPlans_BTCV.json
Repreprocess LiTS with BTCV plans

nnUNetv2_preprocess -d 17 -c 3d_fullres


#### Metadata Correction
Fixed spacing, origin, and direction mismatches between LiTS images and segmentation masks:[web:68][web:79]

#### Data Splitting
Created train/test splits (80%/20%) with consistent splits across all experiments:[web:61]

### 3. Custom Trainer

Created a custom trainer limiting training to 100 epochs for efficient fine-tuning:[web:88][web:90]



## Usage

### 1. Download Datasets
- BTCV: [Synapse Multi-Atlas Challenge](https://www.synapse.org/#!Synapse:syn3193805/wiki/)
- KITS19: [Kidney Tumor Segmentation](https://kits19.grand-challenge.org/)
- LiTS: [Liver Tumor Segmentation](https://competitions.codalab.org/competitions/17094)[web:67][web:72]

### 2. Preprocess Data

Preprocess BTCV

nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
Preprocess KITS

nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity
Preprocess LiTS (after fixing metadata)

python scripts/fix_lits_metadata.py
nnUNetv2_plan_and_preprocess -d 17 --verify_dataset_integrity

BTCV pretraining

nnUNetv2_train 501 3d_fullres 0
KITS pretraining

nnUNetv2_train 1 3d_fullres Dataset001


### 4. Fine-tune on LiTS



## Citation

@article{isensee2021nnunet,
title={nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation},
author={Isensee, Fabian and Jaeger, Paul F and Kohl, Simon AA and Petersen, Jens and Maier-Hein, Klaus H},
journal={Nature methods},
year={2021}
}


## References

- [nnU-Net GitHub Repository](https://github.com/MIC-DKFZ/nnUNet)[web:6]
- [BTCV Dataset](https://www.synapse.org/#!Synapse:syn3193805/wiki/)
- [KITS19 Challenge](https://kits19.grand-challenge.org/)
- [LiTS Challenge](https://competitions.codalab.org/competitions/17094)[web:67]

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- nnU-Net framework by MIC-DKFZ[web:6]
- Dataset providers: BTCV, KITS19, LiTS challenge organizers

