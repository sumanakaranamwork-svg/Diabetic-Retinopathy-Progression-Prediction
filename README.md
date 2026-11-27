# Diabetic Retinopathy – Future Severity Prediction

## Overview

This project explores the prediction of future Diabetic Retinopathy (DR) severity using baseline clinical information and retinal fundus images.

The objective is to predict one of five future severity grades using machine learning, deep learning, and multimodal prediction approaches.

## Objectives

- Predict future DR severity from Grade 1 to Grade 5.
- Analyze clinical patient information using machine learning.
- Apply deep learning to retinal fundus images.
- Explore multimodal prediction by combining clinical and image-based predictions.
- Compare models using multiple evaluation metrics.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch
- Torchvision
- ResNet18
- Matplotlib and Seaborn
- SHAP
- OpenCV
- Jupyter Notebook

## Models Implemented

| Approach | Models |
|---|---|
| Clinical ML | Logistic Regression, Random Forest |
| Image DL | ResNet18, Fine-tuned ResNet18 |
| Multimodal | Clinical and image probability fusion |

## Results

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Clinical Logistic Regression | 53.10% | 35.58% | 32.63% |
| Clinical Random Forest | 70.80% | 40.87% | 37.29% |
| ResNet18 Initial | 54.87% | 19.13% | 19.46% |
| ResNet18 Fine-tuned | 66.37% | 25.61% | 24.60% |
| Combined Model | 69.91% | 25.64% | 23.68% |

Clinical Random Forest achieved the strongest overall performance among the evaluated models.

## Project Structure

```text
DR_Progression_Project/
│
├── dataset/
│   └── retinal-dr-longitudinal/
│
├── models/
│   ├── severity_logistic_regression.joblib
│   ├── severity_random_forest.joblib
│   ├── resnet18_severity.pth
│   └── resnet18_severity_finetuned.pth
│
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_explainable_ai.ipynb
│   └── 03_final_results.ipynb
│
├── outputs/
│   └── severity/
│
├── results/
│   └── severity_model_comparison.csv
│
├── reports/
│   └── Diabetic_Retinopathy_Future_Severity_Report.md
│
├── src/
│
└── README.md
```

## Evaluation

The models were evaluated using a patient-level training and testing split. Accuracy, balanced accuracy, Macro F1-score, classification reports, and confusion matrices were used to assess performance.

## Limitations

- The dataset has an imbalanced severity distribution.
- Grades 4 and 5 have very few samples.
- Minority-grade predictions remain challenging.
- Results are based on a single held-out test split.
- Further validation with larger datasets is required.

## Disclaimer

This project is an experimental research prototype for academic purposes. It is not intended for clinical diagnosis or medical decision-making.