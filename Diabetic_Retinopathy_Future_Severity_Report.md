# Future severity prediction report

## Study design

The task is to predict the recorded two-year worse-eye grade from baseline fundus images. A frozen ImageNet ResNet18 extracts features from each photograph. The model averages these features per patient and trains a neural classification head. Grad-CAM explains the same model's prediction.

The patient split contains 401 training, 85 validation and 85 test patients. Each patient's photographs stay in one split. The training grade counts are 273, 57, 53, 8 and 10. Fresh random transformations produce 964 additional training examples. Grades 2, 3, 4 and 5 receive 216, 220, 265 and 263 added examples respectively. Each grade then has 273 patient examples. Each example pools transformed photographs from one patient. These views do not represent additional patients.

Validation macro F1 selects the neural checkpoint. The test set is held out during selection. The test split contains 58, 12, 11, 2 and 2 patients in Grades 1 through 5.

## Held-out test results

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro ROC AUC |
|---|---:|---:|---:|---:|
| ResNet18 | 52.94% | 40.27% | 26.82% | 67.07% |

Grade 1 accounts for 68.24% of test patients. A prediction of Grade 1 for every patient would achieve 68.24% accuracy and 20.00% balanced accuracy. The model's balanced accuracy remains low. This test cohort was used in an earlier experiment, so these revised results are exploratory. An independent cohort is needed for a fresh final evaluation.

## Class results and Grad-CAM

The file `image_results/class_metrics.csv` gives class accuracy, sensitivity, specificity and one-versus-rest ROC AUC for each grade. The confusion matrix in `image_results/` shows counts by actual and predicted grade. Its diagonal contains correct predictions. The Grad-CAM notebook generates an attribution illustration for a validation patient locally.

## Limitations

Grades 4 and 5 each have two test patients. Their metrics are highly unstable. The target describes the worse eye at follow-up, and the input pools baseline images for each patient. The model does not establish which eye will progress. No independent external validation has been performed. This academic prototype is unsuitable for clinical decisions.

## Reproduction

Follow the setup in README.md and run `python src/image_only.py`. The local models directory contains cached features and trained weights. The dataset is required and is subject to the provider's license.
