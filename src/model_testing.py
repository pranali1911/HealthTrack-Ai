import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model and datasets
bundle = joblib.load(BASE_DIR / "models" / "healthtrack_model.pkl")

model = bundle["model"]
symptoms = bundle["symptom_columns"]

train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "Training_Cleaned.csv"
)

test = pd.read_csv(
    BASE_DIR / "data" / "processed" / "Testing_Cleaned.csv"
)

print("Model:", bundle["model_name"])

# Test sample symptoms
def predict_symptoms(selected):
    invalid = [s for s in selected if s not in symptoms]

    if invalid:
        print("Invalid symptoms:", invalid)
        return

    data = pd.DataFrame(
        [[int(s in selected) for s in symptoms]],
        columns=symptoms
    )

    print("Selected Symptoms:", selected)
    print("Prediction:", model.predict(data)[0])

predict_symptoms(["headache"])
predict_symptoms(["headache", "nausea", "vomiting"])

# Test original testing dataset
X_test = test[symptoms]
y_actual = test["prognosis"]
y_predicted = model.predict(X_test)

results = pd.DataFrame({
    "Actual": y_actual,
    "Predicted": y_predicted
})

results["Correct"] = results["Actual"] == results["Predicted"]

print("\nTESTING RESULTS")
print(results.to_string(index=False))

print("\nAccuracy:", round(accuracy_score(y_actual, y_predicted) * 100, 2), "%")
print("Correct:", results["Correct"].sum())
print("Incorrect:", (~results["Correct"]).sum())


# Check overlapping and unseen records
overlap = train.merge(
    test,
    on=symptoms,
    suffixes=("_train", "_test")
)

unseen = test.merge(
    train[symptoms],
    on=symptoms,
    how="left",
    indicator=True
)

unseen = unseen[unseen["_merge"] == "left_only"]

print("\nDATASET OVERLAP")
print("Overlapping Records:", len(overlap))
print("Unseen Records:", len(unseen))

if not overlap.empty:
    print(
        "Matching Labels:",
        (overlap["prognosis_train"] == overlap["prognosis_test"]).all()
    )

# Check incorrect predictions
print("\nINCORRECT PREDICTIONS")
print(results[~results["Correct"]].to_string(index=False))

print("\nTESTING COMPLETED")
