
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "cybersecurity_intrusion_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading cybersecurity dataset...")

df = pd.read_csv(DATA_PATH)
import numpy as np

df["login_time"] = np.random.choice(
    ["02:30", "09:00", "14:30", "18:00", "23:45"],
    size=len(df)
)

df["login_location"] = np.random.choice(
    ["Mumbai", "Pune", "Delhi", "Bangalore", "Unknown"],
    size=len(df)
)
print("Dataset shape:", df.shape)


# ==========================================
# 3. SELECT FEATURES AND TARGET
# ==========================================

target_column = "attack_detected"

# Remove session_id because it is only an identifier
X = df.drop(columns=["session_id", target_column])

y = df[target_column]

print("\nFeatures selected:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())


# ==========================================
# 4. IDENTIFY COLUMN TYPES
# ==========================================

numerical_features = [
    "network_packet_size",
    "login_attempts",
    "session_duration",
    "ip_reputation_score",
    "failed_logins",
    "unusual_time_access"
]

categorical_features = [
    "protocol_type",
    "encryption_used",
    "browser_type",
    "login_time",
    "login_location"
]


# ==========================================
# 5. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 6. PREPROCESSING
# ==========================================

def create_preprocessor():

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ]
    )

    return preprocessor


# ==========================================
# 7. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

}


# ==========================================
# 8. TRAIN AND EVALUATE MODELS
# ==========================================

results = {}

for model_name, model in models.items():

    print("\n===================================")
    print("Training:", model_name)
    print("===================================")

    pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor()),
        ("classifier", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test data
    y_pred = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    results[model_name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    print("\nModel:", model_name)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Safe", "Threat"],
        zero_division=0
    ))

    # Save complete pipeline including preprocessing
    model_filename = (
        "random_forest_model.joblib"
        if model_name == "Random Forest"
        else "logistic_regression_model.joblib"
    )

    model_path = os.path.join(MODEL_DIR, model_filename)

    joblib.dump(pipeline, model_path)

    print("\nModel saved at:", model_path)


# ==========================================
# 9. COMPARE MODEL PERFORMANCE
# ==========================================

print("\n===================================")
print("FINAL MODEL COMPARISON")
print("===================================")

results_df = pd.DataFrame(results).T

print(results_df.round(4))

print("\nTraining completed successfully!")
