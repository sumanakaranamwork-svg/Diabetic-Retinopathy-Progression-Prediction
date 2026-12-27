# Diabetic retinopathy severity from fundus images

## Introduction and task

Diabetic retinopathy affects the retinal blood vessels. This research prototype grades the severity visible in a colour fundus photograph. It predicts one of five grades from the image alone. It does not predict future progression or use clinical measurements as model inputs.

| Grade | Description |
| --- | --- |
| 1 | No apparent retinopathy |
| 2 | Mild non-proliferative DR |
| 3 | Moderate non-proliferative DR |
| 4 | Severe non-proliferative DR |
| 5 | Proliferative DR |

## Dataset and labels

The local dataset contains a workbook with separate right-eye (OD) and left-eye (OS) grades at baseline and two years. The corrected manifest pairs baseline and follow-up images of the same eye. The manifest has 1,115 pairs from 572 patients, including 29 patients with one pair and 543 with two. Grades 6, 7 and blanks are excluded from modelling. Each retained image receives its own eye's grade at its own visit. The worse-eye grade is never used as an image label.

The code reads printed R/L marks on follow-up images where recognised. It estimates laterality from optic-disc position on both images. Unprinted pairs require agreement between both estimates and a minimum offset. Baseline images must agree with the assigned eye. Uncertain or duplicate assignments are excluded. The printed mark and follow-up disc estimate agreed in 688 of 705 comparable pairs, or 97.6%. All 344 patients with two recognised printed marks had opposite marks. These are consistency checks, and the eye assignment can still be wrong.

After exclusions, 1,958 images from 549 patients remained. The assignment audit and individual labels stay local. Aggregate workbook grade counts, differences between eyes, assignment sources and checks are in [eye_results](eye_results/).

## Preprocessing and eye orientation

The largest retinal field is cropped, masked outside the field, padded to a square and resized to 320 pixels. This removes most corner text and black borders. The network receives 224-pixel images with ImageNet normalization. The workflow leaves eye orientation unchanged and uses random horizontal flips in training. Both orientations can therefore occur during training.

## Patient split

The split is stratified by the highest retained grade per patient with seed 42. Both eyes and visits remain in the same split. The patient overlap check found zero patients in multiple splits.

| Split | Patients | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Grade 5 | Images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 385 | 1061 | 120 | 154 | 19 | 13 | 1367 |
| Validation | 82 | 234 | 28 | 28 | 4 | 3 | 297 |
| Test | 82 | 217 | 26 | 42 | 5 | 4 | 294 |

See [split counts](eye_results/split_grade_counts.csv), [counts by eye](eye_results/eye_grade_counts.csv) and [patient checks](eye_results/patient_split_checks.csv).

## Training-only augmentation

Only minority training grades receive augmented copies. Random flips, rotation up to 15 degrees, small scale changes and mild brightness, contrast and saturation changes generate the copies. The retinal field is masked again. Validation and test images retain their natural distribution.

| Grade | Original | Added | Balanced |
| --- | ---: | ---: | ---: |
| 1 | 1061 | 0 | 1061 |
| 2 | 120 | 941 | 1061 |
| 3 | 154 | 907 | 1061 |
| 4 | 19 | 1042 | 1061 |
| 5 | 13 | 1048 | 1061 |

See [augmentation counts](eye_results/augmentation_counts.csv). Copies do not add independent patients.

## Model and selection

An ImageNet-pretrained ResNet18 extracts frozen 512-dimensional features. A trainable 512-to-128-to-5 neural head predicts the grade. AdamW uses batch size 32, weight decay 0.0001, up to 25 epochs and early stopping after five epochs without improved validation macro F1. Features are cached for efficient CPU training.

Learning rates are compared at dropout 0.3, then dropout is compared at the best learning rate. Selection uses validation macro F1. The chosen checkpoint is frozen before test inference. The [tuning log](eye_results/tuning_log.csv), [settings](eye_results/selected_settings.json) and [training curves](eye_results/training_curves.png) record the selection.

| Learning rate | Dropout | Best epoch | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: | ---: | ---: |
| 0.0003 | 0.3 | 10 | 70.7% | 0.214 |
| 0.001 | 0.3 | 8 | 73.4% | 0.285 |
| 0.0001 | 0.3 | 12 | 65.7% | 0.191 |
| 0.00003 | 0.3 | 2 | 54.9% | 0.202 |
| 0.001 | 0 | 4 | 71.0% | 0.257 |
| 0.001 | 0.5 | 8 | 70.7% | 0.267 |

The selected run uses learning rate 0.001, dropout 0.3 and epoch 8.

## Test results

The test set is evaluated once after selection. Class-wise accuracy is the diagonal of the confusion matrix divided by the true-grade row total, equal to sensitivity. Specificity and ROC AUC use one grade versus the rest. Macro averages give each grade equal weight.

| Grade | Test images | Class accuracy / sensitivity | Specificity | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| 1 | 217 | 93.1% | 18.2% | 0.624 |
| 2 | 26 | 11.5% | 94.8% | 0.559 |
| 3 | 42 | 2.4% | 98.4% | 0.598 |
| 4 | 5 | 0.0% | 99.3% | 0.461 |
| 5 | 4 | 0.0% | 98.3% | 0.884 |
| Macro average | 294 | 21.4% | 81.8% | 0.625 |

Overall accuracy was 70.1% and macro F1 was 0.204. A constant Grade 1 prediction would score 73.8% accuracy on this test set. The low balanced accuracy shows that the model did not reliably distinguish the five grades.

| Test subset | Images | Accuracy | Balanced accuracy / macro sensitivity | Macro specificity |
| --- | ---: | ---: | ---: | ---: |
| OD | 157 | 66.9% | 19.7% | 81.1% |
| OS | 137 | 73.7% | 24.0% | 82.7% |
| All | 294 | 70.1% | 21.4% | 81.8% |

![Confusion matrices](eye_results/confusion_matrix.png)

![ROC curves](eye_results/roc_curves.png)

The [class metrics](eye_results/class_metrics.csv), [confusion counts](eye_results/confusion_counts.csv), [overall metrics](eye_results/test_metrics.csv) and [eye metrics](eye_results/eye_metrics.csv) contain the underlying values.

## Explainability and discussion

Grad-CAM uses gradients of the predicted class score at the last ResNet18 convolutional block. Local overlays show up to two correct and two incorrect predictions per true grade when available. Heatmaps indicate model attribution and cannot establish that the model detected a lesion correctly.

The model predicted Grade 1 for 265 of 294 images. It assigned Grade 1 to 18 of 26 Grade 2 images, 38 of 42 Grade 3 images, four of five Grade 4 images and three of four Grade 5 images. Neither Grade 4 nor Grade 5 was correctly classified. High specificity for these grades reflects the many images from other grades. Grade 5 AUC is based on only four positive images and is highly uncertain.

The Grade 3 Grad-CAM examples show broad highlighted regions in some predictions. These maps do not establish that the model used a particular lesion. The local `data/eye_severity/gradcam/` folder contains the examples for review. Image overlays remain local because the dataset restricts redistribution.

Rare grades have few independent examples, even after balancing. The test set has only five Grade 4 and four Grade 5 images. A single image changes sensitivity by 20 or 25 percentage points respectively. Images from the same patient are correlated. Laterality and human grading can introduce label errors. Resizing may remove small lesions. Previous experiments used this dataset, so this is exploratory research requiring independent external validation before any clinical use.

## Reproduction and conclusion

See [README](README.md) for commands and data requirements. The test command locks the study after selection. Future improvements should be evaluated on a new independent test cohort. More independently graded severe cases and higher-resolution experiments are priorities.
