# Machine Learning-Based Cloud Security Threat Detection System

## 1. Project Overview

The **Machine Learning-Based Cloud Security Threat Detection System** is an academic project that uses machine learning algorithms to identify potentially suspicious network activity.

The system analyzes network session information and predicts whether an activity is **Safe** or a potential **Threat**.

It uses two machine learning algorithms:
- Random Forest Classifier
- Logistic Regression

A Flask-based web dashboard allows users to enter network and login details, view prediction results, and explore model performance through visualizations.

## 2. Project Objectives

- Detect potentially suspicious network activities using machine learning.
- Compare the performance of two classification algorithms.
- Analyze network and login-related features.
- Display threat predictions through a user-friendly web dashboard.
- Visualize model performance and dataset distribution.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Model Storage | Joblib |
| Frontend | HTML, CSS, JavaScript |
| Development Tools | VS Code, Git, GitHub |

## 4. Machine Learning Algorithms

### Random Forest Classifier
Uses multiple decision trees to classify network activity and predict potential threats.

### Logistic Regression
Uses a classification approach to predict whether network activity is safe or suspicious.

Both models are trained and evaluated using the same dataset and training/testing split.

## 5. Dataset Information

**Dataset:** Cybersecurity Intrusion Detection Dataset

**Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset)

Dataset details:
- Total records: 9,537
- Total columns: 11
- Target column: `attack_detected`
- 0: Safe
- 1: Threat

### Features Used

1. Network packet size
2. Protocol type
3. Login attempts
4. Session duration
5. Encryption used
6. IP reputation score
7. Failed logins
8. Browser type
9. Unusual time access

The `session_id` column is excluded from model training because it is an identifier.

## 6. Model Performance

The dataset was divided into:
- 80% training data
- 20% testing data

The models achieved the following results:

| Evaluation Metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Accuracy | 88.42% | 72.22% |
| Precision | 99.22% | 68.29% |
| Recall | 74.68% | 70.69% |
| F1 Score | 85.22% | 69.47% |

**Observation:** Random Forest achieved higher accuracy, precision, and F1-score on the held-out test data. Its recall was 74.68%, so it did not identify every threat in the test set. These results are experimental and do not establish production-level security performance.

## 7. System Features

- Machine learning-based threat prediction.
- Random Forest and Logistic Regression comparison.
- Manual network activity input.
- Login-time risk indicator.
- Login-location risk indicator.
- Analytics dashboard.
- Model accuracy comparison chart.
- Performance metrics visualization.
- Confusion matrix visualization.
- Dataset class distribution chart.

**Note:** Login-time and login-location indicators use separate rule-based checks. They are not features used by the trained machine learning models. The current project is a prototype and does not directly monitor live cloud infrastructure.

## 8. Project Structure

```text
CloudSecurityThreatDetection/
│
├── data/
│   └── cybersecurity_intrusion_data.csv
│
├── models/
│   ├── random_forest_model.joblib
│   └── logistic_regression_model.joblib
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── plots/
│       ├── accuracy_comparison.png
│       ├── class_distribution.png
│       ├── confusion_matrices.png
│       └── performance_metrics.png
│
├── app.py
├── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/vaishnavimatade9/Cloud-Security-Threat-Detection.git
```

### Step 2: Navigate to the project directory

```bash
cd Cloud-Security-Threat-Detection
```

### Step 3: Create a virtual environment

```bash
python3 -m venv venv
```

### Step 4: Activate the virtual environment

```bash
source venv/bin/activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Download the dataset

Download the Cybersecurity Intrusion Detection Dataset from Kaggle and place the CSV file inside the `data/` directory with this filename:

```text
cybersecurity_intrusion_data.csv
```

### Step 7: Train the machine learning models

```bash
python train_model.py
```

This generates the trained model files and analytics charts.

### Step 8: Run the Flask application

```bash
python app.py
```

### Step 9: Open the dashboard

Visit:

```text
http://127.0.0.1:5000/
```

## 10. Analytics and Visualization

The project generates four visualizations:

- Model Accuracy Comparison
- Performance Metrics
- Confusion Matrices
- Dataset Class Distribution

These charts help compare the algorithms and understand the dataset.

## 11. Future Enhancements

- Integration with live cloud monitoring services.
- Real-time network traffic analysis.
- Database integration for storing security events.
- Automated alert notifications.
- Improved threat detection using advanced machine learning techniques.
- User authentication and role-based access control.

## 12. Project Information

**Project Title:** Machine Learning-Based Cloud Security Threat Detection System

**Domain:** Machine Learning, Cybersecurity, Web Development

**Project Type:** Academic Project Prototype

**GitHub Repository:** [Cloud Security Threat Detection](https://github.com/vaishnavimatade9/Cloud-Security-Threat-Detection)

---

*Developed as an academic project to explore machine learning applications in cybersecurity.*