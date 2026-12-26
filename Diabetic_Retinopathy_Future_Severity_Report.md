# Future severity prediction report

## Study design

The task is to predict the recorded two-year worse-eye grade from baseline fundus images. The workbook supplies the outcome only. The models use ResNet18 image features pooled across each patient's baseline photographs.

The patient split contains 401 training, 85 validation and 85 test patients. Each patient's photographs stay in one split. The training grade counts are 273, 57, 53, 8 and 10. Augmented training views are sampled to bring each grade to 273 rows. These views do not represent additional patients.

Validation macro F1 selects the Random Forest depth, logistic regression regularization and neural head checkpoint. The test set is held out during selection. The reported test split contains 58, 12, 11, 2 and 2 patients in Grades 1 through 5.

## Held-out test results

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro ROC AUC |
|---|---:|---:|---:|---:|
| Random Forest | 52.94% | 32.08% | 35.10% | 68.73% |
| Logistic Regression | 54.12% | 33.75% | 36.18% | 67.53% |
| ResNet18 + neural head | 54.12% | 29.48% | 25.99% | 67.02% |
| Training majority baseline | 68.24% | 20.00% | 16.22% | 50.00% |

The majority baseline predicts Grade 1 for every patient. Its high accuracy reflects the class distribution. The image models improve balanced accuracy and macro F1 over that baseline, with limited evidence for rare grades.

## Class results

The tables in image_results/class_metrics.csv give class accuracy, sensitivity, specificity and one-versus-rest ROC AUC for each model and grade. The confusion matrices in image_results show counts by actual and predicted grade. The diagonal contains correct predictions.

## Limitations

Grades 4 and 5 each have two test patients. Their metrics are highly unstable. The target describes the worse eye at follow-up, and the input pools baseline images for each patient. The model does not establish which eye will progress. No independent external validation has been performed. This academic prototype is unsuitable for clinical decisions.

## Reproduction

Follow the setup in README.md and run python src/image_only.py. The local models directory contains cached features and trained models. The dataset is required and is subject to the provider's license.
