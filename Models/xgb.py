import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from xgboost import XGBClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve)

import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv('../Data/KOI_Data_Cleaned.csv')

X = df.iloc[:,4:18].values
y = df.iloc[:,2].values
groups = df['kepid'].values

gas = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gas.split(X,y,groups=groups))
groups_train = groups[train_idx]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

gas_val = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tr_idx, val_idx = next(gas_val.split(X_train, y_train, groups=groups_train))
X_tr, X_val = X_train[tr_idx], X_train[val_idx]
y_tr, y_val = y_train[tr_idx], y_train[val_idx]

pos = (y_tr == 1).sum()
neg = (y_tr == 0).sum()
scale_pos_weight = (neg / max(pos, 1))

xgb = XGBClassifier(
    objective='binary:logistic',
    tree_method='hist',
    n_estimators=2000,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    eval_metric=['auc', 'aucpr'],
    random_state=42,
    early_stopping_rounds=50
)

xgb.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
    verbose=False
)

best_iter = xgb.best_iteration + 1 if hasattr(xgb, "best_iteration") else xgb.get_params()['n_estimators']
print(f"Best n_estimators (early-stopped): {best_iter}")

probs = xgb.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

accuracy = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, probs)
cm = confusion_matrix(y_test, preds)

print(f'Accuracy:  {accuracy:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall:    {recall:.4f}')
print(f'F1 Score:  {f1:.4f}')
print(f'ROC-AUC:   {roc_auc:.4f}')
print('Confusion Matrix:')
print(cm)


fpr, tpr, _ = roc_curve(y_test, probs)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("XGBoost ROC Curve (Test Set)")
plt.legend()
plt.show()

# Precision–Recall
prec, rec, _ = precision_recall_curve(y_test, probs)
plt.figure()
plt.plot(rec, prec, label="PR Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("XGBoost Precision–Recall Curve (Test Set)")
plt.legend()
plt.show()

# Confusion Matrix
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=["False Positive", "Confirmed"],
            yticklabels=["False Positive", "Confirmed"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("XGBoost Confusion Matrix (Test Set)")
plt.show()

feature_names = df.columns[4:18]

booster = xgb.get_booster()
gain_dict = booster.get_score(importance_type='gain')  # keys are f0,f1,...
# Map f{i} -> feature_names[i]
gain_arr = np.zeros(len(feature_names))
for k, v in gain_dict.items():
    idx = int(k[1:])  # remove 'f'
    if idx < len(gain_arr):
        gain_arr[idx] = v

order = np.argsort(gain_arr)
plt.figure(figsize=(8, 6))
plt.barh(np.array(feature_names)[order], gain_arr[order])
plt.xlabel('Gain-based Importance')
plt.title('XGBoost Feature Importances (Gain)')
plt.tight_layout()
plt.show()

do_cv = False
if do_cv:
    cv = GroupKFold(n_splits=5)
    # shallow copy with best n_estimators found above (for a fair-ish fixed model)
    xgb_cv = XGBClassifier(**{**xgb.get_params(), "n_estimators": best_iter})
    f1_scores = cross_val_score(xgb_cv, X_train, y_train, cv=cv, groups=groups_train, scoring='f1')
    roc_scores = cross_val_score(xgb_cv, X_train, y_train, cv=cv, groups=groups_train, scoring='roc_auc')
    print(f"XGB CV F1 scores:  {f1_scores}  | mean={f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
    print(f"XGB CV ROC-AUCs:   {roc_scores}  | mean={roc_scores.mean():.4f} ± {roc_scores.std():.4f}")