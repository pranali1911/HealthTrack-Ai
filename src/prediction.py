
import pandas as pd

# Predict top three possible conditions
def predict_top_conditions(model, symptoms, selected_symptoms):

    # Validate symptom selection
    if not selected_symptoms:
        raise ValueError("Please enter at least one symptom")

    # Check for invalid symptoms
    invalid_symptoms = [
        symptom for symptom in selected_symptoms
        if symptom not in symptoms
    ]

    if invalid_symptoms:
        raise ValueError("Invalid symptom selected")

    # Create input data
    input_data = pd.DataFrame(
        [[0] * len(symptoms)],
        columns=symptoms
    )

    # Mark selected symptoms as present
    input_data.loc[0, selected_symptoms] = 1

    # Get prediction probabilities
    probabilities = model.predict_proba(input_data)[0]

    if len(probabilities) == 0:
        raise ValueError("No predictions available")

    # Select top three predictions
    top_indices = probabilities.argsort()[-3:][::-1]

    results = []

    for index in top_indices:
        results.append({
            "Disease": model.classes_[index],
            "Confidence": float(probabilities[index])
        })

    return results
