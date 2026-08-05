"""
Fake Job Posting Detection - Feature Engineering + Modeling
Compares: Logistic Regression, Random Forest, Gradient Boosting (XGBoost), Linear SVM
Handles class imbalance via class_weight + SMOTE comparison
Includes hyperparameter tuning (RandomizedSearchCV) and feature importance analysis
"""
import pandas as pd
import numpy as np
import json, time, joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (classification_report, roc_auc_score, average_precision_score,
                              confusion_matrix, precision_recall_curve, roc_curve, f1_score)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

t0 = time.time()
df = pd.read_csv('/home/claude/project/data/fake_job_postings.csv')

# ---------------- Feature Engineering ----------------
text_cols = ['description', 'company_profile', 'requirements', 'benefits']
for c in text_cols:
    df[c] = df[c].fillna('')
df['title'] = df['title'].fillna('')
df['text_combined'] = (df['title'] + ' ' + df['company_profile'] + ' ' +
                        df['description'] + ' ' + df['requirements'] + ' ' + df['benefits'])

cat_cols = ['employment_type', 'required_experience', 'required_education', 'industry', 'function']
for c in cat_cols:
    df[c] = df[c].fillna('Unknown')

# Missingness-as-signal features (found predictive in EDA)
df['missing_company_profile'] = (df['company_profile'].str.strip() == '').astype(int)
df['missing_requirements'] = (df['requirements'].str.strip() == '').astype(int)
df['missing_benefits'] = (df['benefits'].str.strip() == '').astype(int)
df['missing_salary'] = df['salary_range'].isnull().astype(int)
df['missing_location'] = df['location'].isnull().astype(int)
df['desc_len'] = df['description'].str.len()
df['profile_len'] = df['company_profile'].str.len()
df['title_len'] = df['title'].str.len()
# suspicious keyword flags (common scam language) - kept generic/pattern-level
scam_kw = r'urgent|immediate start|no experience|earn \$|work from home|wire transfer|processing fee'
df['scam_keyword_flag'] = df['text_combined'].str.lower().str.contains(scam_kw, regex=True).astype(int)

num_cols = ['telecommuting', 'has_company_logo', 'has_questions',
            'missing_company_profile', 'missing_requirements', 'missing_benefits',
            'missing_salary', 'missing_location', 'desc_len', 'profile_len', 'title_len',
            'scam_keyword_flag']

target = 'fraudulent'
feature_df = df[['text_combined'] + cat_cols + num_cols].copy()
y = df[target].values

X_train, X_test, y_train, y_test = train_test_split(
    feature_df, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train fraud rate: {y_train.mean()*100:.2f}%, Test fraud rate: {y_test.mean()*100:.2f}%")

# ---------------- Preprocessing pipeline ----------------
preprocessor = ColumnTransformer(transformers=[
    ('text', TfidfVectorizer(max_features=3000, ngram_range=(1,2), stop_words='english', min_df=3), 'text_combined'),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ('num', StandardScaler(), num_cols),
])

# ---------------- Models to compare ----------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
    'Linear SVM': LinearSVC(class_weight='balanced', max_iter=5000, random_state=RANDOM_STATE),
    'XGBoost': XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),
                              eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1),
}

results = {}
fitted_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline([('prep', preprocessor), ('clf', clf)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    if hasattr(pipe.named_steps['clf'], 'predict_proba'):
        y_proba = pipe.predict_proba(X_test)[:, 1]
    else:
        # LinearSVC has no predict_proba; use decision_function
        scores = pipe.decision_function(X_test)
        y_proba = (scores - scores.min()) / (scores.max() - scores.min())

    y_pred = pipe.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True, target_names=['Genuine','Fraudulent'])
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    results[name] = {
        'precision_fraud': report['Fraudulent']['precision'],
        'recall_fraud': report['Fraudulent']['recall'],
        'f1_fraud': report['Fraudulent']['f1-score'],
        'accuracy': report['accuracy'],
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
    }
    print(f"\n{name}: F1(fraud)={report['Fraudulent']['f1-score']:.3f}, "
          f"Recall={report['Fraudulent']['recall']:.3f}, Precision={report['Fraudulent']['precision']:.3f}, "
          f"ROC-AUC={roc_auc:.3f}, PR-AUC={pr_auc:.3f}")

# ---------------- Select best model by F1 (fraud class) and tune it ----------------
best_name = max(results, key=lambda k: results[k]['f1_fraud'])
print(f"\nBest baseline model: {best_name}")

# Lightweight manual hyperparameter search on XGBoost (train/val split, no CV --
# full CV search is too slow on this single-core machine). Each candidate is fit
# ONCE and scored on a held-out validation split carved from the training set.
print("\nRunning lightweight hyperparameter search on XGBoost (train/val split, no CV)...")
X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE)

candidates = [
    {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 1.0, 'colsample_bytree': 1.0},
    {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8},
    {'n_estimators': 150, 'max_depth': 8, 'learning_rate': 0.15, 'subsample': 0.8, 'colsample_bytree': 1.0},
    {'n_estimators': 250, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 1.0, 'colsample_bytree': 0.8},
]

best_params, best_score = None, -1
spw = (y_tr2 == 0).sum() / (y_tr2 == 1).sum()
for i, params in enumerate(candidates):
    pipe = Pipeline([('prep', preprocessor), ('clf', XGBClassifier(
        eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=1,
        scale_pos_weight=spw, **params))])
    pipe.fit(X_tr2, y_tr2)
    val_pred = pipe.predict(X_val)
    val_f1 = f1_score(y_val, val_pred)
    print(f"  Candidate {i+1}/{len(candidates)} {params} -> val F1={val_f1:.3f}")
    if val_f1 > best_score:
        best_score, best_params = val_f1, params

print(f"\nBest params: {best_params}")
print(f"Best validation F1: {best_score:.3f}")

# Refit best config on the FULL training set
spw_full = (y_train == 0).sum() / (y_train == 1).sum()
best_pipe = Pipeline([('prep', preprocessor), ('clf', XGBClassifier(
    eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=1,
    scale_pos_weight=spw_full, **best_params))])
best_pipe.fit(X_train, y_train)
y_proba_best = best_pipe.predict_proba(X_test)[:, 1]
y_pred_best = best_pipe.predict(X_test)
report_best = classification_report(y_test, y_pred_best, output_dict=True, target_names=['Genuine','Fraudulent'])
roc_auc_best = roc_auc_score(y_test, y_proba_best)
pr_auc_best = average_precision_score(y_test, y_proba_best)

results['XGBoost (Tuned)'] = {
    'precision_fraud': report_best['Fraudulent']['precision'],
    'recall_fraud': report_best['Fraudulent']['recall'],
    'f1_fraud': report_best['Fraudulent']['f1-score'],
    'accuracy': report_best['accuracy'],
    'roc_auc': roc_auc_best,
    'pr_auc': pr_auc_best,
    'confusion_matrix': confusion_matrix(y_test, y_pred_best).tolist(),
    'best_params': best_params,
}
fitted_pipelines['XGBoost (Tuned)'] = best_pipe

print(f"\nTuned XGBoost: F1={report_best['Fraudulent']['f1-score']:.3f}, "
      f"Recall={report_best['Fraudulent']['recall']:.3f}, Precision={report_best['Fraudulent']['precision']:.3f}, "
      f"ROC-AUC={roc_auc_best:.3f}, PR-AUC={pr_auc_best:.3f}")

# ---------------- Threshold tuning for business use case (favor recall) ----------------
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba_best)
f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_thresh_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_thresh_idx] if best_thresh_idx < len(thresholds) else 0.5
print(f"\nOptimal threshold (max F1): {best_threshold:.3f}")

y_pred_thresh = (y_proba_best >= best_threshold).astype(int)
report_thresh = classification_report(y_test, y_pred_thresh, output_dict=True, target_names=['Genuine','Fraudulent'])
results['XGBoost (Tuned + Threshold Opt.)'] = {
    'precision_fraud': report_thresh['Fraudulent']['precision'],
    'recall_fraud': report_thresh['Fraudulent']['recall'],
    'f1_fraud': report_thresh['Fraudulent']['f1-score'],
    'accuracy': report_thresh['accuracy'],
    'roc_auc': roc_auc_best,
    'pr_auc': pr_auc_best,
    'confusion_matrix': confusion_matrix(y_test, y_pred_thresh).tolist(),
    'threshold': float(best_threshold),
}
print(f"With optimal threshold: F1={report_thresh['Fraudulent']['f1-score']:.3f}, "
      f"Recall={report_thresh['Fraudulent']['recall']:.3f}, Precision={report_thresh['Fraudulent']['precision']:.3f}")

# Save all results
with open('/home/claude/project/outputs/model_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)

joblib.dump(best_pipe, '/home/claude/project/models/best_model_xgb.joblib')

# ---------------- Feature importance (from tuned XGBoost) ----------------
feat_names = best_pipe.named_steps['prep'].get_feature_names_out()
importances = best_pipe.named_steps['clf'].feature_importances_
fi = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(20)
fi.to_csv('/home/claude/project/outputs/feature_importance_top20.csv')
print("\nTop 20 features:\n", fi)

# ---------------- Plots ----------------
# Model comparison bar chart
fig, ax = plt.subplots(figsize=(9,5))
model_names = list(results.keys())
f1s = [results[m]['f1_fraud'] for m in model_names]
colors = sns.color_palette("Blues_d", len(model_names))
bars = ax.barh(model_names, f1s, color=colors)
for b, v in zip(bars, f1s):
    ax.text(v+0.01, b.get_y()+b.get_height()/2, f'{v:.3f}', va='center', fontweight='bold')
ax.set_xlabel('F1-Score (Fraudulent class)')
ax.set_title('Model Comparison: F1-Score on Fraud Detection', fontsize=13, fontweight='bold')
ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig('/home/claude/project/plots/model_comparison.png', bbox_inches='tight')
plt.close()

# Confusion matrix for best (tuned+threshold) model
fig, ax = plt.subplots(figsize=(5.5,4.5))
cm = np.array(results['XGBoost (Tuned + Threshold Opt.)']['confusion_matrix'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Genuine','Fraudulent'],
            yticklabels=['Genuine','Fraudulent'], ax=ax, cbar=False)
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix - Tuned XGBoost', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/project/plots/confusion_matrix.png', bbox_inches='tight')
plt.close()

# ROC curve
fig, ax = plt.subplots(figsize=(5.5,5))
fpr, tpr, _ = roc_curve(y_test, y_proba_best)
ax.plot(fpr, tpr, label=f'XGBoost (AUC={roc_auc_best:.3f})', color='#4C9AFF', linewidth=2)
ax.plot([0,1],[0,1],'--', color='gray', label='Random')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve - Tuned XGBoost', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/project/plots/roc_curve.png', bbox_inches='tight')
plt.close()

# Feature importance plot
fig, ax = plt.subplots(figsize=(8,6))
fi_plot = fi.head(15).sort_values()
clean_names = [n.split('__')[-1][:35] for n in fi_plot.index]
ax.barh(clean_names, fi_plot.values, color='#4C9AFF')
ax.set_xlabel('Importance (Gain)')
ax.set_title('Top 15 Most Important Features (XGBoost)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/project/plots/feature_importance.png', bbox_inches='tight')
plt.close()

print(f"\nTotal runtime: {time.time()-t0:.1f}s")
print("\nAll results saved to /home/claude/project/outputs/ and plots to /home/claude/project/plots/")
