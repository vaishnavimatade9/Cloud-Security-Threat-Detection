
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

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
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "cybersecurity_intrusion_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

PLOT_DIR = os.path.join(BASE_DIR, "static", "plots")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading cybersecurity dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# 3. SELECT FEATURES AND TARGET
# ==========================================

target_column = "attack_detected"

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
    "browser_type"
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
confusion_matrices = {}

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

    confusion_matrices[model_name] = confusion_matrix(
        y_test, y_pred
    )

    print("\nModel:", model_name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrices[model_name])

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


# ==========================================
# 10. ACCURACY COMPARISON CHART
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    results_df.index,
    results_df["Accuracy"] * 100
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "accuracy_comparison.png")
)

plt.close()


# ==========================================
# 11. PERFORMANCE METRICS CHART
# ==========================================

metrics = ["Precision", "Recall", "F1 Score"]

results_df[metrics].plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Model Performance Metrics")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.ylim(0, 1.1)

plt.xticks(rotation=0)
plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "performance_metrics.png")
)

plt.close()


# ==========================================
# 12. CONFUSION MATRIX VISUALIZATION
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, model_name in zip(
    axes, ["Random Forest", "Logistic Regression"]
):

    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrices[model_name],
        display_labels=["Safe", "Threat"]
    )

    display.plot(
        ax=ax,
        colorbar=False
    )

    ax.set_title(model_name)

plt.suptitle("Confusion Matrix Comparison")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "confusion_matrices.png")
)

plt.close()


# ==========================================
# 13. SAFE VS THREAT DISTRIBUTION
# ==========================================

class_counts = y.value_counts().sort_index()

plt.figure(figsize=(7, 5))

plt.bar(
    ["Safe", "Threat"],
    [
        class_counts.get(0, 0),
        class_counts.get(1, 0)
    ]
)

plt.title("Safe vs Threat Distribution")
plt.xlabel("Activity Classification")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "class_distribution.png")
)

plt.close()


# ==========================================
# 14. FINAL OUTPUT
# ==========================================

print("\n===================================")
print("ANALYTICS CHARTS GENERATED")
print("===================================")

print("Charts saved in:", PLOT_DIR)

print("\nGenerated files:")
print("1. accuracy_comparison.png")
print("2. performance_metrics.png")
print("3. confusion_matrices.png")
print("4. class_distribution.png")

print("\nAll training and visualization tasks completed!")
