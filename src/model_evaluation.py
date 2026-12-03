import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report,confusion_matrix

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned dataset
train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "Training_Cleaned.csv"
)

# Separate features and target
X = train.drop("prognosis", axis=1)
y = train["prognosis"]

# Load trained model
model_path = BASE_DIR / "models" / "healthtrack_model.pkl"
model_bundle = joblib.load(model_path)
model_name = model_bundle["model_name"]

print("MODEL EVALUATION")
print("----------------")
print("Model:", model_name)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train a fresh copy of the selected model
evaluation_model = clone(model_bundle["model"])
evaluation_model.fit(X_train, y_train)

# Predict testing data
y_pred = evaluation_model.predict(X_test)

# Calculate evaluation metrics
print("\nEVALUATION METRICS")
print("------------------")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

print("Precision:", round(
    precision_score(y_test, y_pred, average="macro", zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, y_pred, average="macro", zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, y_pred, average="macro", zero_division=0), 4
))
print("\nCLASSIFICATION REPORT")
print("---------------------")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# Generate confusion matrix
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(20, 16))
sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    annot=True,
    fmt="d"
)

plt.title(f"{model_name} - Confusion Matrix")
plt.xlabel("Predicted Disease")
plt.ylabel("Actual Disease")
plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()

# Save confusion matrix
report_dir = BASE_DIR / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    report_dir / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
print("\nCONFUSION MATRIX SAVED")
print("----------------------")
print("Location: reports/confusion_matrix.png")
