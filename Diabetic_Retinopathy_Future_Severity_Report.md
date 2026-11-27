# Diabetic Retinopathy – Future Severity Prediction

## 1. Introduction

Diabetic Retinopathy (DR) is an eye condition associated with diabetes that can lead to vision impairment if it progresses without timely detection and management.

This project focuses on predicting a patient's future diabetic retinopathy severity grade using baseline clinical information and retinal fundus images.

Unlike binary classification approaches that predict only whether progression occurs, this project explores five-class severity prediction.

## 2. Project Objectives

- Predict future diabetic retinopathy severity grades from 1 to 5.
- Analyze baseline clinical information using machine learning.
- Extract retinal image features using ResNet18.
- Explore multimodal prediction by combining clinical and image model outputs.
- Compare model performance using appropriate classification metrics.

## 3. Dataset Description

The project uses longitudinal diabetic retinopathy patient data containing baseline clinical records, retinal fundus images, and two-year follow-up information.

### Dataset Summary

- 563 patients with valid baseline and follow-up severity grades.
- 562 patients with usable matched baseline retinal images.
- A corrected image manifest was used to associate baseline and follow-up images with patient IDs.
- One highest-quality matched baseline image was selected per patient for the initial image-model experiment.

### Severity Grade Distribution

| Grade | Description | Patients |
|---|---|---:|
| 1 | No Apparent Retinopathy | 390 |
| 2 | Mild NPDR | 81 |
| 3 | Moderate NPDR | 74 |
| 4 | Severe NPDR | 12 |
| 5 | Proliferative DR | 6 |

## 4. Methodology

### 4.1 Clinical Machine Learning

Baseline clinical information was used to predict the recorded future severity grade.

Two machine learning algorithms were implemented:
- Logistic Regression
- Random Forest

Missing values were handled through imputation, numerical features were standardized, and categorical features were encoded.

### 4.2 Retinal Image Classification

ResNet18, a pretrained convolutional neural network, was used for retinal fundus image classification.

The workflow included:
- Resizing images to 224 × 224 pixels.
- Applying ImageNet normalization.
- Using pretrained ResNet18 weights.
- Replacing the final classification layer with five output classes.
- Initially freezing the feature extraction layers.
- Fine-tuning the final ResNet18 block and classification layer.

Class weights were used to address the imbalance in severity grades.

### 4.3 Multimodal Prediction

A late-fusion approach was explored by combining the probability outputs of the Clinical Random Forest and fine-tuned ResNet18 models.

The two sets of class probabilities were averaged to obtain the final severity prediction.

### 4.4 Model Evaluation

The dataset was divided into training and testing subsets using stratified patient-level splitting.

The models were evaluated using:
- Accuracy
- Balanced Accuracy
- Macro F1-score
- Classification Report
- Confusion Matrix

## 5. Experimental Results and Analysis

### 5.1 Model Performance Comparison

The following results were obtained on the held-out test set of 113 patients.

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Clinical Logistic Regression | 53.10% | 35.58% | 32.63% |
| Clinical Random Forest | 70.80% | 40.87% | 37.29% |
| ResNet18 Initial | 54.87% | 19.13% | 19.46% |
| ResNet18 Fine-tuned | 66.37% | 25.61% | 24.60% |
| Combined Model | 69.91% | 25.64% | 23.68% |

### 5.2 Clinical Model Results

Clinical Random Forest achieved the strongest overall performance among the evaluated approaches.

- Accuracy: 70.80%
- Balanced Accuracy: 40.87%
- Macro F1-score: 37.29%

It performed better than Logistic Regression across all three reported metrics.

### 5.3 Image Model Results

The initial ResNet18 model achieved 54.87% accuracy.

After fine-tuning the final ResNet18 block and classification layer, performance improved:

- Accuracy increased from 54.87% to 66.37%.
- Balanced Accuracy increased from 19.13% to 25.61%.
- Macro F1 increased from 19.46% to 24.60%.

This indicates an improvement in image classification performance, although the model continued to struggle with minority severity grades.

### 5.4 Multimodal Model Results

The combined model achieved:

- Accuracy: 69.91%
- Balanced Accuracy: 25.64%
- Macro F1-score: 23.68%

Although its accuracy was higher than that of the individual image models, it did not outperform Clinical Random Forest in balanced accuracy or Macro F1-score.

Therefore, multimodal fusion did not demonstrate an overall improvement in this experiment.

### 5.5 Overall Observation

Clinical Random Forest was the strongest model based on accuracy, balanced accuracy, and Macro F1-score.

However, all approaches struggled with the less-represented severity grades. Accuracy alone does not fully describe performance on this imbalanced dataset.

## 6. Limitations

The project has several limitations:

1. **Class imbalance:** Grade 1 accounts for most of the dataset, while Grades 4 and 5 have very few samples.
2. **Limited minority-class performance:** The models struggled to identify Grades 2, 4, and 5 consistently.
3. **Dataset size:** The image experiment used 562 patients, with 449 for training and 113 for testing.
4. **Limited validation:** Results are based on a single patient-level train-test split and require further independent validation.
5. **Image-model performance:** Fine-tuning improved ResNet18, but its predictions were still weak across all five grades.
6. **Multimodal fusion:** Combining clinical and image predictions did not improve overall performance compared with Clinical Random Forest.

## 7. Future Scope

The project can be improved through:

- Collecting a larger and more balanced retinal image dataset.
- Exploring data augmentation and class-imbalance handling techniques.
- Evaluating ordinal classification methods that account for the ordered nature of severity grades.
- Experimenting with more advanced retinal image architectures.
- Applying cross-validation and independent external validation.
- Exploring improved multimodal fusion strategies.
- Incorporating explainable AI techniques to understand model predictions.

## 8. Conclusion

This project explored the prediction of future diabetic retinopathy severity using baseline clinical information and retinal fundus images.

Clinical Logistic Regression, Clinical Random Forest, ResNet18, and a multimodal fusion approach were implemented and evaluated.

Clinical Random Forest achieved the strongest overall results, with 70.80% accuracy, 40.87% balanced accuracy, and 37.29% Macro F1-score.

Fine-tuning improved the image model, while multimodal fusion did not demonstrate an overall improvement.

Although the results show the potential of machine learning and deep learning for future severity prediction, further research using larger, more balanced datasets and independent validation is necessary before any clinical application.

The developed system is an experimental research prototype and is not intended for clinical diagnosis.