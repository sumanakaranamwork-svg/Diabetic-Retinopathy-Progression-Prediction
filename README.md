## Model Performance Comparison

All models were evaluated using the same patient-level test set of 113 patients, selected from a common dataset of 562 patients.

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Clinical Logistic Regression | 55.75% | 40.32% | 34.04% |
| Clinical Random Forest | 70.80% | 38.60% | 40.16% |
| ResNet18 Aligned | 67.26% | 19.49% | 16.26% |
| Combined Model Aligned | 67.26% | 20.56% | 18.57% |

### Key Findings

- Clinical Random Forest achieved the highest accuracy (70.80%) and Macro F1-score (40.16%).
- Logistic Regression achieved the highest balanced accuracy (40.32%).
- ResNet18 struggled to identify minority severity grades.
- Multimodal fusion showed a small improvement over ResNet18 in balanced accuracy and Macro F1, but did not outperform the clinical models.
- Class imbalance remains a major challenge, particularly for Grades 4 and 5.

### Dataset Split

- Common patients: 562
- Training patients: 449
- Testing patients: 113
- Severity categories: 5

### Project Limitation

The models are experimental and have not undergone independent external clinical validation. They are not intended for clinical diagnosis.