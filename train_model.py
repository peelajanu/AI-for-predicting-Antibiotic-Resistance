# train_model.py
import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import joblib
import matplotlib.pyplot as plt

# Ensure matplotlib backend works in headless envs
plt.switch_backend("Agg")

# --- Paths and output dir ---
OUT_DIR = Path("metrics")
OUT_DIR.mkdir(exist_ok=True)

print("📥 Loading prepared_card_data.csv ...")
df = pd.read_csv("prepared_card_data.csv")

# Handle missing data
df = df.fillna("")

# Combine description + mechanisms for text input
df["combined_text"] = df["description"].astype(str) + " " + df["mechanisms"].astype(str)

# Filter classes with at least 2 samples
y_full = df["drug_classes"].astype(str)
class_counts = y_full.value_counts()
valid_classes = class_counts[class_counts >= 2].index
mask = y_full.isin(valid_classes)

df = df[mask]
X_text = df["combined_text"].values
y = df["drug_classes"].astype(str)

print(f"✅ Filtered dataset: {len(df)} samples across {len(valid_classes)} valid classes.")

# Vectorization
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(X_text)

# Label encoding
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Train model
print("🧠 Training Random Forest model ...")
clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

# Predict
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)

# Compute metrics
print("\n📊 Classification Report:\n")
labels_used = np.unique(np.concatenate([y_test, y_pred]))
target_names = label_encoder.inverse_transform(labels_used)

report_dict = classification_report(
    y_test, y_pred, labels=labels_used, target_names=target_names, output_dict=True, zero_division=0
)
report_df = pd.DataFrame(report_dict).T
report_csv = OUT_DIR / "classification_report.csv"
report_df.to_csv(report_csv)
print(f"✅ Saved classification report to: {report_csv.resolve()}")

acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Overall Accuracy: {acc*100:.2f}%")

# Precision/Recall/F1 arrays
prec, rec, f1, sup = precision_recall_fscore_support(y_test, y_pred, zero_division=0)

# Save confusion matrix (normalized)
cm = confusion_matrix(y_test, y_pred, labels=labels_used)
cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)

plt.figure(figsize=(10, 8))
plt.imshow(cm_norm, interpolation="nearest", aspect="auto")
plt.title("Normalized Confusion Matrix")
plt.colorbar(format="%.2f")
# tick labels may be many; draw them rotated and smaller
tick_loc = np.arange(len(labels_used))
plt.xticks(tick_loc, [label_encoder.inverse_transform([i])[0] for i in labels_used], rotation=90, fontsize=6)
plt.yticks(tick_loc, [label_encoder.inverse_transform([i])[0] for i in labels_used], fontsize=6)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.tight_layout()
cm_path = OUT_DIR / "confusion_matrix.png"
plt.savefig(cm_path, dpi=200)
plt.close()
print(f"✅ Saved confusion matrix to: {cm_path.resolve()}")

# Bar chart: top-K classes by support with precision/recall/f1
top_k = 25
order = np.argsort(sup)[::-1][:top_k]
labels_top = [label_encoder.inverse_transform([i])[0] for i in labels_used[order]]
prec_top = prec[order]
rec_top = rec[order]
f1_top = f1[order]
sup_top = sup[order]

x = np.arange(len(labels_top))
width = 0.28

plt.figure(figsize=(12, 6))
plt.bar(x - width, prec_top, width=width, label="Precision")
plt.bar(x, rec_top, width=width, label="Recall")
plt.bar(x + width, f1_top, width=width, label="F1")
plt.xticks(x, labels_top, rotation=90, fontsize=8)
plt.ylabel("Score")
plt.ylim(0, 1.02)
plt.title(f"Precision / Recall / F1 for top {top_k} classes by support")
plt.legend()
plt.tight_layout()
top_metrics_path = OUT_DIR / "top_classes_metrics.png"
plt.savefig(top_metrics_path, dpi=150)
plt.close()
print(f"✅ Saved top-classes metrics plot to: {top_metrics_path.resolve()}")

# Plot class support distribution (optional)
plt.figure(figsize=(10, 4))
plt.bar(range(len(class_counts)), class_counts.values)
plt.title("Class support (counts in original dataset)")
plt.xlabel("Class index")
plt.ylabel("Count")
plt.tight_layout()
support_path = OUT_DIR / "class_support_distribution.png"
plt.savefig(support_path, dpi=150)
plt.close()
print(f"✅ Saved class support distribution to: {support_path.resolve()}")

# Try to plot top feature importances if vectorizer exposes feature names
try:
    feature_names = vectorizer.get_feature_names_out()
    importances = clf.feature_importances_
    top_feat_idx = np.argsort(importances)[::-1][:25]
    top_feats = feature_names[top_feat_idx]
    top_imps = importances[top_feat_idx]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(top_feats))[::-1], top_imps[::-1])
    plt.yticks(range(len(top_feats)), top_feats[::-1], fontsize=8)
    plt.title("Top 25 feature importances (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    feats_path = OUT_DIR / "top_feature_importances.png"
    plt.savefig(feats_path, dpi=150)
    plt.close()
    print(f"✅ Saved top feature importances to: {feats_path.resolve()}")
except Exception as e:
    print(f"ℹ️ Could not create feature importance plot: {e}")

# Save trained artifacts
joblib.dump(clf, "antibiotic_resistance_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
print("\n✅ Model, vectorizer, and label encoder saved successfully.")
