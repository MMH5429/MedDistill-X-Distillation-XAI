# MedDistill-X: Distillation, Explainability and Routing

My part of [MedDistill-X](https://github.com/MMH5429/MedDistill-X), a four-person final-year project on multi-domain medical image classification. The accompanying paper was accepted at IEEE ICIITCEE 2027.

I worked on two of its four parts:

1. **Student model and knowledge distillation:** a ResNet-50 trained with and without soft labels from a frozen DINOv2 teacher.
2. **Evaluation, Grad-CAM++ and dataset router:** the three-way comparison on 12 datasets, the heatmaps, and the classifier that picks the right model for an image.

## What is mine and what is not

| Files | Part |
|---|---|
| `src/student.py`, `src/distill.py`, `src/train.py`, `src/utils.py`, `scripts/02`, `scripts/03` | **Mine:** student and distillation |
| `src/evaluate.py`, `src/gradcam_viz.py`, `src/router.py`, `scripts/05`, `scripts/06`, `scripts/08` | **Mine:** evaluation, Grad-CAM++, router |
| `src/data.py`, `src/teacher.py`, `src/cache.py`, `scripts/01` | **Teammates' work:** data and DINOv2 teacher, included so this repo runs on its own |

The serving, deployment and reporting code, also by teammates, is only in the [full project](https://github.com/MMH5429/MedDistill-X).

## How it works

### Distillation loss (`src/distill.py`)

```
L = α · CE(student, labels) + (1 − α) · T² · KL(softmax(teacher/T) ‖ softmax(student/T))
```

With α = 0.2 and T = 2.0, 80% of the weight is on matching the teacher. The T² factor keeps the soft-label gradients on a comparable scale. ChestMNIST is multi-label, so there cross-entropy becomes BCE and the KL term becomes BCE between temperature-softened sigmoids.

### Trainer (`src/train.py`)

- One trainer runs both modes with the same architecture and schedule, so baseline and distilled models are directly comparable.
- `_DistillDataset` pairs each image with its cached teacher logit by index, so a normal multi-worker DataLoader can be used. The earlier single-threaded lookup took about 70 s per batch on the cluster.
- It uses mixed precision, picks the largest batch size that fits in GPU memory, and keeps the checkpoint with the best validation AUC.

### Evaluation (`src/evaluate.py`)

Scores the baseline, DINOv2 linear probe and distilled student on the official test splits. AUC is computed per task type: positive class for binary, one-vs-rest macro for multi-class, macro for multi-label.

### Grad-CAM++ (`src/gradcam_viz.py`)

Hooks the last convolutional block of the distilled student. For each dataset it looks for a confident correct prediction, a confident wrong one and a random one, so failures are shown as well as successes.

### Dataset router (`src/router.py`)

A small MLP (384 → 256 → 12) on the frozen DINOv2 features predicts which dataset an image belongs to, and so which student should classify it.

## Results

| Dataset | Baseline AUC / Acc | DINOv2 probe AUC / Acc | Distilled AUC / Acc | Δ Acc (distilled − baseline) |
|---|---|---|---|---|
| pathmnist | 0.990 / 0.888 | 0.992 / 0.915 | 0.995 / 0.940 | +0.052 |
| chestmnist | 0.769 / 0.948 | 0.718 / 0.947 | 0.755 / 0.948 | -0.000 |
| dermamnist | 0.892 / 0.710 | 0.921 / 0.753 | 0.909 / 0.742 | +0.032 |
| octmnist | 0.971 / 0.768 | 0.904 / 0.582 | 0.965 / 0.669 | -0.099 |
| pneumoniamnist | 0.961 / 0.837 | 0.957 / 0.856 | 0.960 / 0.859 | +0.022 |
| retinamnist | 0.721 / 0.522 | 0.731 / 0.530 | 0.731 / 0.557 | +0.035 |
| breastmnist | 0.872 / 0.865 | 0.791 / 0.801 | 0.825 / 0.801 | -0.064 |
| bloodmnist | 0.997 / 0.960 | 0.988 / 0.892 | 0.995 / 0.931 | -0.029 |
| tissuemnist | 0.939 / 0.704 | 0.888 / 0.595 | 0.917 / 0.651 | -0.053 |
| organamnist | 0.998 / 0.944 | 0.993 / 0.895 | 0.997 / 0.935 | -0.009 |
| organcmnist | 0.993 / 0.914 | 0.987 / 0.860 | 0.993 / 0.909 | -0.004 |
| organsmnist | 0.979 / 0.791 | 0.971 / 0.745 | 0.979 / 0.795 | +0.004 |
| **Mean** | 0.923 / 0.821 | 0.903 / 0.781 | 0.918 / 0.812 | -0.009 |

Distillation is not a universal win. It improves accuracy on 5 of 12 datasets (path, derma, pneumonia, retina, organs) and AUC on 4 of 12, while the mean over all 12 is slightly below the baseline. In four of the five accuracy wins, the frozen DINOv2 probe also beats the from-scratch ResNet-50. Where the teacher is weaker (OCT, breast, tissue), distilling from it hurts the student.

### Router

About 98.5% validation accuracy across 12 datasets (98.47% reported in the paper). Nearly all errors are between the three OrganMNIST views.

<img src="results/router_confusion.png" width="560" alt="Router confusion matrix">

### Grad-CAM++ on the distilled students

| Dataset | Grad-CAM++ on three test images |
|---|---|
| pathmnist | ![pathmnist](results/gradcam/pathmnist.png) |
| chestmnist | ![chestmnist](results/gradcam/chestmnist.png) |
| dermamnist | ![dermamnist](results/gradcam/dermamnist.png) |
| octmnist | ![octmnist](results/gradcam/octmnist.png) |
| pneumoniamnist | ![pneumoniamnist](results/gradcam/pneumoniamnist.png) |
| retinamnist | ![retinamnist](results/gradcam/retinamnist.png) |
| breastmnist | ![breastmnist](results/gradcam/breastmnist.png) |
| bloodmnist | ![bloodmnist](results/gradcam/bloodmnist.png) |
| tissuemnist | ![tissuemnist](results/gradcam/tissuemnist.png) |
| organamnist | ![organamnist](results/gradcam/organamnist.png) |
| organcmnist | ![organcmnist](results/gradcam/organcmnist.png) |
| organsmnist | ![organsmnist](results/gradcam/organsmnist.png) |

Training curves for every dataset are in [`results/curves`](results/curves).

## Running it

Needs Python 3.9+ and an NVIDIA GPU. MedMNIST and the DINOv2 weights download automatically.

```bash
pip install -r requirements.txt
python scripts/01_cache_teacher.py     # teacher features and soft labels
python scripts/02_train_baseline.py    # ResNet-50 on hard labels
python scripts/03_train_distill.py     # ResNet-50 with distillation
python scripts/05_eval_all.py          # writes results/metrics.csv
python scripts/06_gradcam_gallery.py   # writes results/gradcam/
python scripts/08_train_router.py      # needs cached features for all 12 datasets
```

For a quick trial of everything except the router, set `subsets: [breastmnist]` in `config.yaml`. Note that stage 05 overwrites the committed `results/metrics.csv`.

## Limitations

- Single seed (42), with no significance testing.
- Images are 28×28 MedMNIST sources upsampled to 224×224. This is a research project, not a clinical tool.
- The ResNet-50 student (about 23.5M parameters) is not smaller than the ViT-S/14 teacher (about 22M), so this studies knowledge transfer, not parameter compression.
- Router errors are almost entirely among the three OrganMNIST views, which show the same organs from different planes. The router is only evaluated on the 12 MedMNIST datasets.

## Credits

MedDistill-X is joint work by Mrinaal M Harihar, Raksha R, Risha and Rishabh Singh, guided by Dr. Niharika P Kumar, at RV Institute of Technology and Management, Bengaluru.

## About the commit history

This project was moved into git in December 2026. Earlier commits were rebuilt from the original files and backups, and are dated by when each file was last saved. Commits containing teammates' work say so.
