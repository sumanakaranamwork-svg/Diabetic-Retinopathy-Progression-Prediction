# Diabetic Retinopathy Future Severity Prediction

This research prototype predicts the recorded two-year worse-eye grade (1–5) from baseline retinal fundus photographs using ResNet18. Grad-CAM explains the same model's prediction.

## Workflow

1. Load baseline images by patient folder and the follow-up worse-eye grade as the target. Exclude grades outside 1–5 and patients without baseline images.
2. Split patients into approximately 70% training, 15% validation and 15% test within each grade. All photographs from a patient stay in one split.
3. Extract ImageNet ResNet18 features from each baseline image and average them per patient. Train a neural classification head on these features. The ResNet18 feature extractor stays frozen.
4. Draw a fresh brightness, contrast, saturation and flip transformation for each added minority-grade training example. Balance the number of patient examples per grade. Validation and test images remain unaugmented. Augmented views do not add independent patients.
5. Select the neural checkpoint using validation macro F1. Evaluate on the held-out test set.
6. Report accuracy, balanced accuracy, macro F1, one-versus-rest ROC AUC, class sensitivity and specificity, and a confusion matrix. Use Grad-CAM to inspect the model's image attribution.

## Run locally

Place the dataset in `dataset/retinal-dr-longitudinal/`. The workflow expects `Organized_Data of Patients.xlsx` and the `baseline fundus images/` folder. The dataset and trained models are excluded from Git. Follow the dataset's license terms.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/image_only.py
```

The first run downloads ImageNet weights if they are absent from the PyTorch cache. Image extraction and augmentation can take substantial time on CPU. Cached features and trained weights are stored under `models/image_only/`. Run Jupyter from the project folder to use the notebooks for cohort inspection, Grad-CAM and results.

Aggregate results are written to `image_results/`. The local split file contains patient identifiers and is kept under the ignored models directory. The Grad-CAM notebook saves its example locally.

Run the unit tests with `python -m unittest discover -s tests`.

## Interpretation

The target is a patient-level future worse-eye grade. Image filenames do not reliably identify clinical left/right grades, so the model pools baseline photographs for each patient. This prototype does not produce validated eye-specific diagnoses. Rare grades have very few independent patients, making class metrics unstable. External validation is needed before any clinical use.

The dataset is described in the local dataset README and is licensed CC BY-NC 4.0. Raw images must remain local under the dataset provider's terms. The project uses ImageNet pretrained weights through torchvision.

## Evaluation history

The same test patients were evaluated in an earlier experiment. Results from this revised augmentation run are exploratory. An independent cohort is needed for a fresh final evaluation.
