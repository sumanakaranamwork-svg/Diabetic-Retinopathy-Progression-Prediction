# Diabetic Retinopathy Severity from Fundus Images

This research prototype classifies the severity visible in each fundus photograph into Grades 1–5. The model uses one image at a time. It does not predict future progression. The repository previously explored future worse-eye prediction. Those results describe a different task.

## Current results

The held-out test set contained 294 images. Overall accuracy was 70.1%, balanced accuracy was 21.4% and macro F1 was 0.204. Grades 4 and 5 had zero correct predictions. These results are preliminary. See the [severity report](Diabetic_Retinopathy_Severity_Report.md) for the class metrics, confusion matrix, tuning results and limitations.

## Workflow

1. Read the OD and OS grades for each visit from the workbook. Use the corrected image manifest to locate photographs. Exclude grades 6, 7 and missing grades.
2. Read the printed R or L mark on follow-up images when available. Estimate the optic-disc position on both visits. For unprinted pairs, require agreement between the two disc estimates and a minimum offset. Exclude uncertain or duplicate assignments. The baseline image must agree with the assigned eye. The assignment audit records the evidence locally.
3. Crop the largest retinal field, mask its surroundings, pad to a square and resize to 320 pixels. Use random horizontal flips during training, without imposing a fixed eye orientation.
4. Split by patient, stratified by the highest included grade, using approximately 70% training, 15% validation and 15% test. Both eyes and visits stay together.
5. Save fresh augmented images for minority training grades until all five training image counts match. Validation and test images remain unaugmented.
6. Extract features with a frozen ImageNet ResNet18 and train a five-class head. Select the learning rate, dropout and checkpoint using validation macro F1. Test once after selection.
7. Report class accuracy, sensitivity, specificity, one-versus-rest ROC AUC, confusion matrices and results by eye. Generate Grad-CAM examples from the selected model.

## Run locally

Place the dataset in `dataset/retinal-dr-longitudinal/`. The workflow needs the workbook, corrected manifest and both image folders. Follow the dataset provider's license. Raw images and patient identifiers remain local.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/eye_training.py prepare
python src/eye_training.py train
python src/eye_training.py evaluate
python src/eye_training.py explain
python src/eye_training.py preview
```

The first run may download ImageNet weights. Preparation and feature extraction can take time on CPU. The local `data/eye_severity/` folder contains images, labels, the assignment audit, model weights and individual predictions. Aggregate tables and figures go to `eye_results/`. The notebooks follow the same steps.

Grad-CAM grids are saved under `data/eye_severity/gradcam/`. The augmentation preview is saved locally as `data/eye_severity/augmentation_preview.png`. These contain dataset images and are excluded from Git. The downloadable project archive includes the selected model checkpoint under `models/final_model.pth`. To use it locally, copy it to `data/eye_severity/final_model.pth` after preparing the dataset.

The evaluation command locks the test run. Read the saved results after evaluation. A failed evaluation requires a documented recovery. For further model changes, use a new independent test cohort.

Run checks with `python -m unittest discover -s tests`.

## Interpretation

Eye assignments based on image appearance can be wrong. The printed mark is a reference for measuring disc agreement, and the measured agreement is reported in the results. It is not an independent clinical validation. Previous experiments used this dataset, so the new study is exploratory. Rare grades remain scarce even after augmentation. The prototype has no external clinical validation and is unsuitable for clinical decisions.

The local dataset README identifies the data as CC BY-NC 4.0 and describes restrictions on raw image redistribution. ImageNet weights are provided through torchvision. Historical results from the earlier task remain in local ignored folders and in Git history.
