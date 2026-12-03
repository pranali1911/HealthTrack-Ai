
import numpy as np
import pytest

from src.prediction import predict_top_conditions

# Sample model for testing
class MockModel:

    classes_ = ["Disease A", "Disease B", "Disease C", "Disease D"]

    def predict_proba(self, data):
        return np.array([[0.60, 0.25, 0.10, 0.05]])


symptoms = ["headache", "nausea", "vomiting"]


# Test empty symptom selection
def test_empty_symptoms():
    with pytest.raises(ValueError, match="Please enter at least one symptom"):
        predict_top_conditions(MockModel(), symptoms, [])


# Test invalid symptom selection
def test_invalid_symptoms():
    with pytest.raises(ValueError, match="Invalid symptom selected"):
        predict_top_conditions(MockModel(), symptoms, ["fever"])


# Test valid symptom prediction
def test_valid_prediction():
    results = predict_top_conditions(
        MockModel(),
        symptoms,
        ["headache"]
    )

    assert len(results) == 3
    assert results[0]["Disease"] == "Disease A"


# Test top three predictions
def test_top_three_predictions():
    results = predict_top_conditions(
        MockModel(),
        symptoms,
        ["headache", "nausea"]
    )

    assert len(results) == 3
    assert results[0]["Confidence"] == 0.60
    assert results[1]["Confidence"] == 0.25
    assert results[2]["Confidence"] == 0.10


# Test confidence values
def test_confidence_values():
    results = predict_top_conditions(
        MockModel(),
        symptoms,
        ["vomiting"]
    )

    for result in results:
        assert 0 <= result["Confidence"] <= 1
        assert isinstance(result["Confidence"], float)
