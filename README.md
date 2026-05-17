# Heart Disease Prediction using Machine Learning

## Overview
This project builds a binary classification pipeline to predict the presence of heart disease in patients using the UCI Heart Disease dataset (302 patients, 13 clinical features). Four ML algorithms are trained, evaluated, and compared using confusion matrices, ROC curves, and precision-recall curves.

## Dataset
**UCI Heart Disease Dataset** — 302 samples after deduplication, 13 features:

| Feature | Description |
|---------|-------------|
| age | Age in years |
| sex | Sex (1=male, 0=female) |
| cp | Chest pain type (0-3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results (0-2) |
| thalach | Maximum heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression induced by exercise |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels colored by fluoroscopy |
| thal | Thalassemia (0-3) |
| target | Diagnosis (1=disease, 0=no disease) |

**Target distribution:** 165 disease / 137 no disease (balanced)

## Pipeline

### 1. Data Cleaning
- Removed 1 duplicate row
- Analyzed outliers using IQR method (trestbps: 9, chol: 5, oldpeak: 5, thalach: 1)
- No missing values in any column

### 2. Feature Engineering
Three domain-specific features added:
- `age_chol_ratio` — age-to-cholesterol ratio
- `hr_reserve` — heart rate reserve (220 - age - max_hr)
- `bp_age_ratio` — blood pressure to age ratio

### 3. Models Trained
- Logistic Regression
- Random Forest (200 trees, max_depth=10)
- XGBoost (200 estimators, max_depth=5, lr=0.1)
- Support Vector Machine (RBF kernel)

### 4. Evaluation
- 5-fold stratified cross-validation
- 80/20 train-test split (stratified)
- StandardScaler for feature normalization

## Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.7869 | 0.7632 | 0.8788 | 0.8169 | 0.8626 |
| Random Forest | 0.8197 | 0.7750 | 0.9394 | 0.8493 | 0.8918 |
| XGBoost | 0.7705 | 0.7317 | 0.9091 | 0.8108 | 0.8496 |
| SVM | 0.8197 | 0.7895 | 0.9091 | 0.8451 | 0.8777 |

**Best Model: Random Forest** — F1: 0.8493, AUC: 0.8918

## Visualizations
All charts saved in `outputs/`:

1. Target distribution & age distribution by class
2. Feature correlation heatmap
3. Feature distributions by disease status
4. Feature-target correlation ranking
5. Confusion matrices (all models)
6. ROC curves with AUC scores
7. Precision-Recall curves
8. Model performance comparison bar chart
9. Feature importance (Random Forest + XGBoost)

## How to Run
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
python main.py
```

## Tech Stack
Python, Pandas, Scikit-learn, XGBoost, Matplotlib, Seaborn
