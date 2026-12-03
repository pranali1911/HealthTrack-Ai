
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, make_scorer, precision_score, recall_score, f1_score, classification_report

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned dataset
train_data = pd.read_csv(
    BASE_DIR / "data" / "processed" / "Training_Cleaned.csv"
)

# Separate features and target
X = train_data.drop(columns=["prognosis"])
y = train_data["prognosis"]

# Dataset information
print("DATASET INFORMATION")
print("-------------------")
print("Total records:", len(X))
print("Total symptoms:", X.shape[1])
print("Total diseases:", y.nunique())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("----------")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Define machine learning models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=3))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        ))
    ])
}

# Apply four-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

# Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score,
        average="macro",
        zero_division=0
    ),
    "recall": make_scorer(
        recall_score,
        average="macro",
        zero_division=0
    ),
    "f1": make_scorer(
        f1_score,
        average="macro",
        zero_division=0
    )
}

# Compare models using cross-validation
results = {}

print("\nCROSS VALIDATION RESULTS")
print("------------------------")

for name, model in models.items():
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    mean_f1 = scores["test_f1"].mean()
    results[name] = mean_f1

    print(f"\n{name}")
    print("Accuracy:", round(scores["test_accuracy"].mean(), 4))
    print("Precision:", round(scores["test_precision"].mean(), 4))
    print("Recall:", round(scores["test_recall"].mean(), 4))
    print("F1 Score:", round(mean_f1, 4))

# Select the best model based on F1 score
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("\nBEST MODEL")
print("----------")
print("Selected Model:", best_model_name)
print("Cross Validation F1:", round(results[best_model_name], 4))


# Evaluate the selected model
best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)

print("\nTESTING RESULTS")
print("---------------")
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

# Retrain the best model on the complete training dataset
best_model.fit(X, y)
# Save the trained model
model_dir = BASE_DIR / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_bundle = {
    "model": best_model,
    "symptom_columns": list(X.columns),
    "disease_classes": sorted(y.unique()),
    "model_name": best_model_name
}

joblib.dump(
    model_bundle,
    model_dir / "healthtrack_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY")
print("------------------------")
print("Model:", best_model_name)
print("Location: models/healthtrack_model.pkl")
