import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, precision_recall_curve)
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs('outputs', exist_ok=True)

# ─────────────────────────────────────────────
# 1. LOAD & INSPECT
# ─────────────────────────────────────────────
df = pd.read_csv('heart.csv')
print("=" * 60)
print("HEART DISEASE PREDICTION — ML PIPELINE")
print("=" * 60)
print(f"\nShape: {df.shape}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nTarget distribution:\n{df['target'].value_counts()}")
print(f"\nDtypes:\n{df.dtypes}")
print(f"\nBasic stats:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

# Check for duplicates
duplicates = df.duplicated().sum()
print(f"Duplicate rows: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"After removing duplicates: {df.shape}")

# Check for outliers using IQR
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
outlier_info = {}
for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_info[col] = outliers
    print(f"  {col}: {outliers} outliers (IQR method)")

print(f"\nClean dataset shape: {df.shape}")

# ─────────────────────────────────────────────
# 3. EDA VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("GENERATING EDA VISUALIZATIONS")
print("=" * 60)

# 3a. Target distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df['target'].value_counts().plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'])
axes[0].set_title('Target Distribution', fontsize=14, fontweight='bold')
axes[0].set_xticklabels(['No Disease (0)', 'Disease (1)'], rotation=0)
axes[0].set_ylabel('Count')

# 3b. Age distribution by target
for label in [0, 1]:
    subset = df[df['target'] == label]['age']
    axes[1].hist(subset, bins=20, alpha=0.6, label=f'{"Disease" if label else "No Disease"}')
axes[1].set_title('Age Distribution by Target', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Age')
axes[1].legend()
plt.tight_layout()
plt.savefig('outputs/01_target_and_age_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 01_target_and_age_dist.png")

# 3c. Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax)
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 02_correlation_heatmap.png")

# 3d. Feature distributions by target
fig, axes = plt.subplots(3, 3, figsize=(16, 14))
feature_names = {
    'age': 'Age', 'sex': 'Sex', 'cp': 'Chest Pain Type',
    'trestbps': 'Resting BP', 'chol': 'Cholesterol',
    'thalach': 'Max Heart Rate', 'exang': 'Exercise Angina',
    'oldpeak': 'ST Depression', 'ca': 'Major Vessels'
}
plot_cols = list(feature_names.keys())
for idx, col in enumerate(plot_cols):
    ax = axes[idx // 3][idx % 3]
    for label in [0, 1]:
        subset = df[df['target'] == label][col]
        ax.hist(subset, bins=20, alpha=0.6,
                label=f'{"Disease" if label else "No Disease"}')
    ax.set_title(feature_names[col], fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)
axes[2][1].set_visible(False)
axes[2][2].set_visible(False)
plt.suptitle('Feature Distributions by Heart Disease Status', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('outputs/03_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 03_feature_distributions.png")

# 3e. Top correlations with target
target_corr = corr['target'].drop('target').abs().sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#e74c3c' if corr['target'][col] > 0 else '#3498db' for col in target_corr.index]
target_corr.plot(kind='barh', ax=ax, color=colors)
ax.set_title('Feature Correlation with Target (Absolute)', fontsize=14, fontweight='bold')
ax.set_xlabel('Absolute Correlation')
plt.tight_layout()
plt.savefig('outputs/04_target_correlations.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 04_target_correlations.png")

# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING & PREPROCESSING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE ENGINEERING & PREPROCESSING")
print("=" * 60)

X = df.drop('target', axis=1)
y = df['target']

# Feature engineering
X['age_chol_ratio'] = X['age'] / (X['chol'] + 1)
X['hr_reserve'] = 220 - X['age'] - X['thalach']
X['bp_age_ratio'] = X['trestbps'] / X['age']
print(f"Engineered features: age_chol_ratio, hr_reserve, bp_age_ratio")
print(f"Total features: {X.shape[1]}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled with StandardScaler")

# ─────────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                              random_state=42, eval_metric='logloss'),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n--- {name} ---")

    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
    print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Train on full training set
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"  Test Accuracy:  {acc:.4f}")
    print(f"  Precision:      {prec:.4f}")
    print(f"  Recall:         {rec:.4f}")
    print(f"  F1 Score:       {f1:.4f}")

    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }

# ─────────────────────────────────────────────
# 6. CONFUSION MATRICES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("CONFUSION MATRICES")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for idx, (name, res) in enumerate(results.items()):
    ax = axes[idx // 2][idx % 2]
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    ax.set_title(f'{name}\nAccuracy: {res["accuracy"]:.4f}', fontsize=12, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
plt.suptitle('Confusion Matrices — All Models', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('outputs/05_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 05_confusion_matrices.png")

# ─────────────────────────────────────────────
# 7. ROC CURVES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ROC CURVES")
print("=" * 60)

fig, ax = plt.subplots(figsize=(10, 8))
colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    roc_auc = auc(fpr, tpr)
    res['roc_auc'] = roc_auc
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f'{name} (AUC = {roc_auc:.4f})')
    print(f"  {name}: AUC = {roc_auc:.4f}")

ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/06_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 06_roc_curves.png")

# ─────────────────────────────────────────────
# 8. PRECISION-RECALL CURVES
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
for (name, res), color in zip(results.items(), colors):
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, res['y_prob'])
    pr_auc = auc(recall_curve, precision_curve)
    ax.plot(recall_curve, precision_curve, color=color, lw=2,
            label=f'{name} (AUC = {pr_auc:.4f})')
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
ax.legend(loc='lower left', fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/07_precision_recall_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 07_precision_recall_curves.png")

# ─────────────────────────────────────────────
# 9. MODEL COMPARISON BAR CHART
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

metrics_df = pd.DataFrame({
    name: {
        'Accuracy': res['accuracy'],
        'Precision': res['precision'],
        'Recall': res['recall'],
        'F1 Score': res['f1'],
        'ROC AUC': res['roc_auc']
    }
    for name, res in results.items()
}).T

fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(len(metrics_df.columns))
width = 0.18
for i, (model_name, row) in enumerate(metrics_df.iterrows()):
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, row.values, width, label=model_name, alpha=0.85)
    for bar, val in zip(bars, row.values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7, rotation=45)

ax.set_xlabel('Metrics', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_df.columns)
ax.legend(loc='lower right')
ax.set_ylim(0, 1.15)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('outputs/08_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 08_model_comparison.png")

# ─────────────────────────────────────────────
# 10. FEATURE IMPORTANCE (Random Forest + XGBoost)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
feature_names = X.columns.tolist()

for idx, model_name in enumerate(['Random Forest', 'XGBoost']):
    model = results[model_name]['model']
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)
    axes[idx].barh(range(len(sorted_idx)), importances[sorted_idx], color=colors[idx], alpha=0.85)
    axes[idx].set_yticks(range(len(sorted_idx)))
    axes[idx].set_yticklabels([feature_names[i] for i in sorted_idx])
    axes[idx].set_title(f'{model_name} — Feature Importance', fontsize=13, fontweight='bold')
    axes[idx].set_xlabel('Importance')
plt.suptitle('Feature Importance Comparison', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('outputs/09_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 09_feature_importance.png")

# ─────────────────────────────────────────────
# 11. FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)
print(f"\n{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}")
print("-" * 75)
for name, res in results.items():
    print(f"{name:<25} {res['accuracy']:>10.4f} {res['precision']:>10.4f} "
          f"{res['recall']:>10.4f} {res['f1']:>10.4f} {res['roc_auc']:>10.4f}")

best_model = max(results.items(), key=lambda x: x[1]['f1'])
print(f"\nBest Model (by F1): {best_model[0]} — F1: {best_model[1]['f1']:.4f}")

print("\nAll visualizations saved to outputs/")
print("=" * 60)
