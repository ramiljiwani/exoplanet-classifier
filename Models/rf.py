import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import numpy as np

from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.ensemble import RandomForestClassifier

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

clf = RandomForestClassifier(
    n_estimators=100,
    random_state=0,
    class_weight='balanced',
    oob_score=True)
clf.fit(X_train,y_train)

print(f'Out-of-Bag Score: {clf.oob_score_:.4f}')

predictions = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)
roc_auc = roc_auc_score(y_test, probabilities)
cm = confusion_matrix(y_test, predictions)

print(f'Accuracy: {accuracy:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1 Score: {f1:.4f}')
print(f'ROC-AUC: {roc_auc:.4f}')
print('Confusion Matrix:')
print(cm)

fpr, tpr, _ = roc_curve(y_test, probabilities)
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve (Test Set)")
plt.legend()
plt.show()

prec, rec, _ = precision_recall_curve(y_test, probabilities)
plt.plot(rec, prec, label="PR Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Random Forest Precision–Recall Curve (Test Set)")
plt.legend()
plt.show()

sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=["False Positive", "Confirmed"],
            yticklabels=["False Positive", "Confirmed"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest Confusion Matrix (Test Set)")
plt.show()

cv = GroupKFold(n_splits=5)
f1_scores = cross_val_score(clf, X_train, y_train, cv=cv, groups=groups_train, scoring='f1')
roc_scores = cross_val_score(clf, X_train, y_train, cv=cv, groups=groups_train, scoring='roc_auc')

print(f"CV F1 scores:  {f1_scores}  | mean={f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
print(f"CV ROC-AUCs:   {roc_scores}  | mean={roc_scores.mean():.4f} ± {roc_scores.std():.4f}")

feature_names = df.columns[4:18]

importances = clf.feature_importances_
idx = np.argsort(importances)

plt.figure(figsize=(8, 6))
plt.barh(np.array(feature_names)[idx], importances[idx])
plt.xlabel('Feature Importance')
plt.title('Random Forest Feature Importances')
plt.tight_layout()
plt.show()