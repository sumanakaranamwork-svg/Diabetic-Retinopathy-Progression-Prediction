# Diabetic Retinopathy Future Severity Prediction

This research prototype predicts the recorded two-year worse-eye severity grade (1–5) from baseline retinal fundus photographs. It uses image features only. Clinical measurements and follow-up images are excluded from model inputs.

## Workflow

1. Load baseline images by patient folder and the follow-up worse-eye grade as the target. Exclude grades outside 1–5 and patients without baseline images.
2. Split patients into approximately 70% training, 15% validation and 15% test within each grade. All photographs from a patient stay together.
3. Extract ImageNet ResNet18 features from each baseline image and average features per patient. Train Random Forest, logistic regression and a neural classification head on these features.
4. Create up to three augmented views per minority-grade training patient and sample these views to match the training counts. Validation and test images remain unaugmented. Augmented views do not add independent patients.
5. Select model settings and the neural checkpoint using validation macro F1. Evaluate the selected models on the held-out test set.
6. Report accuracy, balanced accuracy, macro F1, one-versus-rest ROC AUC, class sensitivity and specificity, and confusion matrices.

## Run locally

Place the dataset in `dataset/retinal-dr-longitudinal/`. The workflow expects the workbook `Organized_Data of Patients.xlsx` and the `baseline fundus images/` folder. The dataset and trained models are excluded from Git. Follow the dataset's license terms.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/image_only.py
```

The first run downloads ImageNet weights if they are absent from the PyTorch cache. Image extraction and augmentation can take substantial time on CPU. Cached features and trained models are stored under `models/image_only/`. Run Jupyter from the project folder to use the three notebooks for cohort inspection, Grad-CAM and results.

The training majority baseline is included for comparison. In this run it achieved 68.24% test accuracy and 20.00% balanced accuracy. The image models achieved 52.94–54.12% accuracy and 29.48–33.75% balanced accuracy. See the report for the complete results.

Aggregate results are written to `image_results/`. The local split file contains patient identifiers and is kept under the ignored models directory. The Grad-CAM notebook saves its example locally.

Run the unit tests with `python -m unittest discover -s tests`.

Older clinical model outputs are retained locally in the legacy results folders and are excluded from Git. They do not describe the current workflow.

## Interpretation

The target is a patient-level future worse-eye grade. Image filenames do not reliably identify clinical left/right grades, so the model pools baseline photographs for each patient. This prototype does not produce validated eye-specific diagnoses. Rare grades have very few independent patients, making class metrics unstable. External validation is needed before any clinical use.

The dataset is described in the local dataset README and is licensed CC BY-NC 4.0. Raw images must remain local under the dataset provider's terms. The project uses ImageNet pretrained weights through torchvision.
