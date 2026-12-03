# 🩺 HealthTrack AI – Patient Symptom Checker

**AI-Powered Symptom Checker using Machine Learning and Streamlit**

## 1. Project Overview

HealthTrack AI is a machine learning-based web application that helps users explore possible health conditions based on their selected symptoms.

Users can select symptoms through an interactive form. The application analyzes the input using a trained Machine Learning model and displays the top three predicted conditions with their model-generated confidence scores.

The application also provides prediction history and CSV download functionality.

**Disclaimer:** HealthTrack AI is an educational prototype. It does not provide medical diagnosis or replace professional medical advice.

## 2. Project Objectives

- Develop an interactive symptom input form.
- Validate user input before prediction.
- Train and compare machine learning algorithms.
- Predict potential health conditions from selected symptoms.
- Display the top three predictions with confidence scores.
- Provide prediction history and CSV download.
- Handle invalid inputs and prediction errors.
- Perform automated testing.

## 3. Assignment Requirements Coverage

| Requirement            | Implementation                                 |
| ---------------------- | ---------------------------------------------- |
| Symptom input form     | Streamlit multiselect                          |
| Input validation       | Requires at least one symptom                  |
| Machine Learning model | Random Forest Classifier                       |
| Condition predictions  | Top three predicted conditions                 |
| Confidence scores      | Model-generated scores using `predict_proba()` |
| Results display        | Prediction results in Streamlit                |
| Save results           | Session-based history and CSV download         |
| Error handling         | Input validation and prediction error handling |
| Automated testing      | Five Pytest test cases                         |
| Documentation          | README and code comments                       |

## 4. Technologies Used

| Technology   | Purpose                        |
| ------------ | ------------------------------ |
| Python       | Main programming language      |
| Pandas       | Data loading and preprocessing |
| NumPy        | Numerical operations           |
| Scikit-learn | Machine Learning               |
| Matplotlib   | Data visualization             |
| Seaborn      | Statistical visualization      |
| Streamlit    | Web application                |
| Pickle       | Saving the trained model       |
| Pytest       | Automated testing              |
| Git & GitHub | Version control                |

## 5. Dataset Information

**Dataset Source:** Kaggle – Symptom-Based Disease Prediction Dataset

The dataset contains symptoms and their corresponding disease labels.

### Dataset Details

| Dataset      | Records | Columns |
| ------------ | ------: | ------: |
| Training.csv |   4,920 |     134 |
| Testing.csv  |      42 |     133 |

Dataset information:

- 132 symptom features.
- One target column named `prognosis`.
- 41 disease classes.
- `1` represents a present symptom.
- `0` represents an absent symptom.

The `prognosis` column contains the corresponding disease label.

## 6. Project Structure

```text
healthtrack-Ai/
│
├── data/
│   ├── raw/
│   │   ├── Training.csv
│   │   └── Testing.csv
│   │
│   └── processed/
│       ├── Training_Cleaned.csv
│       └── Testing_Cleaned.csv
│
├── models/
│   └── healthtrack_model.pkl
│
├── reports/
│   ├── confusion_matrix.png
│   ├── original_testing_confusion_matrix.png
│   ├── RF_confusion_matrix.png
│   ├── No. of records per disease.png
│   ├── Symptom_correlation.png
│   ├── Symptom_value_distribution.png
│   └── common symptoms.png
│
├── src/
│   ├── __init__.py
│   ├── Data_cleaning.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── model_testing.py
│   └── prediction.py
│
├── tests/
│   └── test_prediction.py
│
├── app.py
└── README.md
```

## 7. Data Cleaning and EDA

The first step was understanding and preprocessing the dataset.

### Data Cleaning Steps

1. Loaded the training and testing datasets.
2. Checked dataset shape and missing values.
3. Identified and removed duplicate records.
4. Removed the completely empty column.
5. Reset dataset indexes.
6. Separated symptom features and target labels.
7. Checked feature consistency.
8. Saved the cleaned datasets.

### Cleaning Results

| Description               | Result |
| ------------------------- | -----: |
| Original training records |  4,920 |
| Duplicate records removed |  4,616 |
| Cleaned training records  |    304 |
| Symptom features          |    132 |
| Disease classes           |     41 |

Outlier removal was not applied because the symptom features contain binary values.

### Exploratory Data Analysis

EDA was performed to understand:

- Disease distribution.
- Most common symptoms.
- Symptom value distribution.
- Disease-wise symptom patterns.
- Symptom correlation.

Visualizations are available in the `reports/` folder.

## 8. Machine Learning Model Training

Five machine learning algorithms were compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

### Training Process

- Input features (`X`): 132 symptom columns.
- Target (`y`): `prognosis`.
- Train-validation split: 80:20.
- Stratified splitting to maintain class distribution.
- Four-fold Stratified Cross-Validation.
- Compared models using accuracy, precision, recall, and macro F1-score.

### Why Random Forest?

Random Forest achieved the best cross-validation macro F1-score among the five compared algorithms.

Macro F1-score gives equal importance to all disease classes by averaging their individual F1-scores.

Therefore, Random Forest was selected as the final model.

The trained model was saved in:

`models/healthtrack_model.pkl`

The saved model contains:

- Trained classifier.
- Symptom feature names.
- Disease class names.
- Selected model name.

## 9. Model Evaluation

The selected model was evaluated using the same 80:20 stratified validation split.

Evaluation metrics:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Classification Report
- Confusion Matrix

### Validation Results

| Metric    | Result |
| --------- | -----: |
| Accuracy  |   100% |
| Precision |   100% |
| Recall    |   100% |
| F1-score  |   100% |

The confusion matrix was saved in the `reports/` folder.

**Important:** These results are based on a small deduplicated dataset. They do not guarantee real-world prediction accuracy.

## 10. Model Testing

The model was tested using:

- Individual symptom combinations.
- Multiple symptom combinations.
- Original `Testing.csv` records.

### Original Testing Results

| Description           | Result |
| --------------------- | -----: |
| Total records         |     42 |
| Correct predictions   |     41 |
| Incorrect predictions |      1 |
| Accuracy              | 97.62% |

One unseen Fungal infection record was incorrectly predicted as Chicken pox.

**Testing limitation:** 41 out of 42 testing records overlapped with training patterns. Therefore, this accuracy is not an independent measure of model generalization.

## 11. Prediction Process

The `prediction.py` file handles the prediction functionality.

### Prediction Workflow

1. Checks whether at least one symptom is selected.
2. Validates the selected symptoms.
3. Creates an input DataFrame with all symptoms initially set to zero.
4. Marks selected symptoms as one.
5. Uses `predict_proba()` to obtain model scores.
6. Selects the top three predictions.
7. Returns disease names and their corresponding scores.

### Example Input

```text
Selected Symptoms:
- headache
- nausea
- vomiting
```

### Example Output

```text
Top Predicted Condition:
(vertigo) Paroymsal Positional Vertigo
```

The application displays up to three predicted conditions with their model-generated scores.

These scores are not medically validated probabilities.

## 12. Web Application Features

The application is developed using Streamlit.

### Symptom Checker

- Select symptoms using a multiselect form.
- Validate symptom selection.
- Generate predictions.
- Display the top three predicted conditions.
- Show model-generated scores.
- Clear selected symptoms and previous results.

### Prediction History

- View previous predictions during the current session.
- Download prediction history as a CSV file.
- Clear prediction history.

### About Project

- View project information.
- Understand the purpose and limitations.

### Error Handling

The application handles:

- Empty symptom selection.
- Invalid symptom selection.
- Prediction failures.
- Cases where predictions cannot be generated.

## 13. Automated Testing

Automated testing was performed using Pytest.

Test file:

`tests/test_prediction.py`

### Test Cases

1. Empty symptom selection.
2. Invalid symptom selection.
3. Valid prediction.
4. Top three predictions.
5. Confidence score validation.

### Test Results

**5 tests passed successfully.**

A mock model was used to test the prediction function independently without loading the actual trained model.

Run tests:

```bash
python -m pytest tests/test_prediction.py -v
```

## 14. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Visual Studio Code.
- Git.

### Step 1: Clone the Repository

```bash
git clone https://github.com/pranali1911/HealthTrack-Ai.git
```

### Step 2: Open the Project

```bash
cd HealthTrack-Ai
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit pytest
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 15. Running Individual Files

Run these commands from the project root directory.

**Data Cleaning and EDA**

```bash
python src/Data_cleaning.py
```

**Model Training**

```bash
python src/model_training.py
```

**Model Evaluation**

```bash
python src/model_evaluation.py
```

**Model Testing**

```bash
python src/model_testing.py
```

**Automated Testing**

```bash
python -m pytest tests/test_prediction.py -v
```

Run data cleaning and model training first if the processed datasets and trained model need to be generated.

## 16. Project Limitations

- Limited unique training records after duplicate removal.
- Most original testing records overlap with training patterns.
- One unseen testing record was predicted incorrectly.
- Model performance on real-world patient data is not established.
- Model-generated scores are not medically validated probabilities.
- Prediction history is temporary and session-based.
- The application is not intended for medical diagnosis or treatment.

## 17. Future Improvements

- Use larger and more diverse healthcare datasets.
- Evaluate using fully independent datasets.
- Improve model generalization.
- Add permanent prediction history storage.
- Improve prediction reliability and evaluation.
- Add more advanced application features.

## 18. AI Usage Disclosure

**AI Tool Used:** ChatGPT

AI assistance was used during project development for:

- Understanding machine learning concepts.
- Code explanations and debugging support.
- Reviewing and improving code structure.
- Preparing project documentation.
- Preparing the README and demo explanation.

### Verification and Changes

- Executed data cleaning and EDA scripts.
- Ran model training and evaluation.
- Tested individual and multiple symptom predictions.
- Executed automated tests using Pytest.
- Reviewed and adapted AI-generated suggestions.
- Verified the reported outputs against local execution results.

The final implementation and reported results were checked during project development.

## 19. Conclusion

HealthTrack AI demonstrates a complete machine learning workflow, from dataset preprocessing to building an interactive web application.

The project covers data cleaning, EDA, model comparison, evaluation, prediction, automated testing, and Streamlit development.

It helped me gain practical experience in developing and testing a machine learning-based application.

**Final Disclaimer:** HealthTrack AI is an educational prototype and should not be used for medical diagnosis, treatment decisions, or emergencies.

---

## GitHub Repository

[https://github.com/pranali1911/HealthTrack-Ai](https://github.com/pranali1911/HealthTrack-Ai)
