## Local Setup (Windows)

1. Create and activate a virtual environment from the repository root:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Place the dataset under `dataset/retinal-dr-longitudinal/`. The notebooks expect `Organized_Data of Patients.xlsx` and `corrected_manifest.csv` there. Dataset files and trained model weights are intentionally kept out of Git.
3. Start Jupyter from the repository root. The notebooks locate the root automatically; set `DR_PROJECT_ROOT` if your notebook server starts outside the repository.

## Model Performance Comparison

All models were evaluated using the same patient-level test set of 113 patients, selected from a common dataset of 562 patients.

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Clinical Logistic Regression | 55.75% | 40.32% | 34.04% |
| Clinical Random Forest | 70.80% | 38.60% | 40.16% |
| ResNet18 (single-eye proxy) | 67.26% | 19.49% | 16.26% |
| Combined Model (exploratory) | 67.26% | 20.56% | 18.57% |

**Image-label limitation:** The image model used one baseline eye per patient, selected by match quality, while the target is the patient's future worse-eye grade. The manifest does not link each image to the clinical OS/OD grade. Patient IDs are aligned, but eye labels are not; treat image and fusion scores as exploratory. The held-out set contains only one Grade 5 patient.

### Key Findings

- Clinical Random Forest achieved the highest accuracy (70.80%) and Macro F1-score (40.16%).
- Logistic Regression achieved the highest balanced accuracy (40.32%).
- ResNet18 struggled to identify minority severity grades.
- The image and fusion scores are exploratory because the single selected eye is not linked to the patient’s worse-eye label.
- The common cohort has 389 Grade 1, 81 Grade 2, 74 Grade 3, 12 Grade 4, and 6 Grade 5 patients; the test split has one Grade 5 patient, so minority-grade metrics are highly unstable.

### Dataset Split

- Common patients: 562
- Training patients: 449
- Testing patients: 113
- Severity categories: 5

### Project Limitation

The models are experimental and have not undergone independent external clinical validation. They are not intended for clinical diagnosis.