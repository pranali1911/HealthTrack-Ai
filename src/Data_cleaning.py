
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns 

BASE_DIR = Path(__file__).resolve().parent.parent


# Load datasets
train_data = pd.read_csv(
    BASE_DIR / "data/raw/Training.csv"
)

test_data = pd.read_csv(
    BASE_DIR / "data/raw/Testing.csv"
)


# STEP 1: DATASET UNDERSTANDING

def understand_dataset():

    print("\nDATASET UNDERSTANDING")
    print("---------------------")

    print("Training shape:", train_data.shape)
    print("Testing shape:", test_data.shape)

    print("\nFirst five records:")
    print(train_data.head())

    print("\nDataset information:")
    train_data.info()

    print("\nMissing values:")
    print(train_data.isnull().sum().sum())

    print("\nDuplicate records:")
    print(train_data.duplicated().sum())

    print("\nDisease distribution:")
    print(train_data["prognosis"].value_counts())

    symptoms = train_data.drop(
        columns=["prognosis", "Unnamed: 133"],
        errors="ignore"
    ).columns

    print("\nNumber of symptoms:", len(symptoms))

    print(
        "Number of diseases:",
        train_data["prognosis"].nunique()
    )


# STEP 2: DATA PREPROCESSING

def clean_dataset(data):

    # Remove completely empty columns
    data = data.dropna(axis=1, how="all")
    # Remove exact duplicate records
    data = data.drop_duplicates()
    # Reset index
    data = data.reset_index(drop=True)

    return data


def preprocess_dataset():

    train_cleaned = clean_dataset(train_data)
    test_cleaned = clean_dataset(test_data)

    # Separate features and target
    X_train = train_cleaned.drop(columns=["prognosis"])
    y_train = train_cleaned["prognosis"]

    X_test = test_cleaned.drop(columns=["prognosis"])
    y_test = test_cleaned["prognosis"]

    # Verify feature columns
    assert list(X_train.columns) == list(X_test.columns), (
        "Training and testing features do not match!"
    )

    print("\nDATA PREPROCESSING RESULTS")
    print("--------------------------")

    print("Original training shape:", train_data.shape)
    print("Cleaned training shape:", train_cleaned.shape)

    print("Original testing shape:", test_data.shape)
    print("Cleaned testing shape:", test_cleaned.shape)

    print("\nMissing values:", train_cleaned.isnull().sum().sum())

    print("\nTraining duplicates:", train_cleaned.duplicated().sum())
    print("Testing duplicates:", test_cleaned.duplicated().sum())

    print("\nNumber of symptoms:", X_train.shape[1])
    print("Number of diseases:", y_train.nunique())

    # Check unique records per disease
    print("\nUNIQUE RECORDS PER DISEASE")
    print("--------------------------")
    print(y_train.value_counts().sort_index())

    print("\nMinimum records per disease:", y_train.value_counts().min())
    print("Maximum records per disease:", y_train.value_counts().max())

    # Save cleaned datasets
    output_dir = BASE_DIR / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_cleaned.to_csv(
        output_dir / "Training_Cleaned.csv",
        index=False
    )

    test_cleaned.to_csv(
        output_dir / "Testing_Cleaned.csv",
        index=False
    )
    print("\nCleaned datasets saved successfully!")
    
    return X_train, y_train, X_test, y_test
    
# STEP 3: EXPLORATORY DATA ANALYSIS

def perform_eda(X_train, y_train):

    print("\nEXPLORATORY DATA ANALYSIS")
    print("-------------------------")

    # 1. Disease distribution
    print("\nDisease Distribution:")
    print(y_train.value_counts())

    plt.figure(figsize=(12, 6))
    y_train.value_counts().plot(kind="bar")
    plt.title("Number of Records per Disease")
    plt.xlabel("Disease")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()

    # 2. Most common symptoms
    symptom_frequency = X_train.sum().sort_values(ascending=False)

    print("\nTop 10 Common Symptoms:")
    print(symptom_frequency.head(10))

    plt.figure(figsize=(10, 5))
    symptom_frequency.head(10).plot(kind="bar")
    plt.title("Top 10 Common Symptoms")
    plt.xlabel("Symptoms")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # 3. Symptom value distribution
    symptom_values = X_train.values.flatten()

    print("\nSymptom Value Distribution:")
    print(pd.Series(symptom_values).value_counts())

    plt.figure(figsize=(6, 4))
    sns.countplot(x=symptom_values)
    plt.title("Symptom Values Distribution")
    plt.xlabel("Symptom Value (0 = Absent, 1 = Present)")
    plt.ylabel("Count")
    plt.show()
    
        # 4. Disease-wise symptom analysis

    disease_symptoms = pd.concat([X_train, y_train], axis=1)
    selected_diseases = y_train.value_counts().head(5).index

    print("\nDISEASE-WISE TOP SYMPTOMS")
    print("-------------------------")

    for disease in selected_diseases:

        disease_data = disease_symptoms[
            disease_symptoms["prognosis"] == disease
        ]

        top_symptoms = (
            disease_data.drop(columns=["prognosis"])
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )

        print(f"\n{disease}:")
        print(top_symptoms)
        
        # 5. Symptom correlation

    correlation = X_train.corr()

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        correlation.iloc[:15, :15],
        cmap="coolwarm",
        annot=False
    )

    plt.title("Symptom Correlation Heatmap")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    understand_dataset()

    X_train, y_train, X_test, y_test = preprocess_dataset()

    perform_eda(X_train, y_train)