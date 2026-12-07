
import os
import joblib
import pandas as pd

from datetime import datetime, time
from flask import Flask, render_template, request

app = Flask(__name__)

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load trained machine learning models
random_forest_path = os.path.join(
    MODEL_DIR, "random_forest_model.joblib"
)

logistic_regression_path = os.path.join(
    MODEL_DIR, "logistic_regression_model.joblib"
)

random_forest_model = joblib.load(random_forest_path)
logistic_regression_model = joblib.load(
    logistic_regression_path
)

# Valid categorical values
PROTOCOL_TYPES = ["TCP", "UDP", "ICMP"]
ENCRYPTION_TYPES = ["AES", "DES"]
BROWSER_TYPES = [
    "Edge", "Firefox", "Chrome", "Safari", "Unknown"
]

LOGIN_LOCATIONS = [
    "Mumbai",
    "Pune",
    "Delhi",
    "Bangalore",
    "Unknown"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Read form values
        network_packet_size = float(
            request.form["network_packet_size"]
        )

        login_attempts = int(
            request.form["login_attempts"]
        )

        session_duration = float(
            request.form["session_duration"]
        )

        ip_reputation_score = float(
            request.form["ip_reputation_score"]
        )

        failed_logins = int(
            request.form["failed_logins"]
        )

        protocol_type = request.form["protocol_type"]
        encryption_used = request.form["encryption_used"]
        browser_type = request.form["browser_type"]

        unusual_time_access = int(
            request.form["unusual_time_access"]
        )

        login_time = request.form["login_time"]
        login_location = request.form["login_location"]

        # Validate login time and location
        if login_location not in LOGIN_LOCATIONS:
            raise ValueError("Invalid login location.")

        if not login_time:
            raise ValueError("Please enter login time.")

        # Parse login time
        try:
            login_time_value = datetime.strptime(
                login_time, "%H:%M"
            ).time()
        except ValueError:
            raise ValueError("Please enter a valid login time.")

        # Rule-based login time indicator
        if (
            login_time_value < time(6, 0)
            or login_time_value > time(22, 0)
        ):
            login_time_risk = "Unusual login time"
        else:
            login_time_risk = "Normal login time"

        # Rule-based location indicator
        if login_location == "Unknown":
            login_location_risk = "Unknown location detected"
        else:
            login_location_risk = "Recognized location selected"

        # Validate categorical inputs
        if protocol_type not in PROTOCOL_TYPES:
            raise ValueError("Invalid protocol type.")

        if encryption_used not in ENCRYPTION_TYPES + [""]:
            raise ValueError("Invalid encryption type.")

        if browser_type not in BROWSER_TYPES:
            raise ValueError("Invalid browser type.")

        # Validate numeric inputs
        numeric_values = [
            network_packet_size,
            session_duration,
            ip_reputation_score
        ]

        if not all(
            map(lambda x: pd.notna(x), numeric_values)
        ):
            raise ValueError(
                "Please enter valid numeric values."
            )

        if network_packet_size < 0 or session_duration < 0:
            raise ValueError(
                "Packet size and duration cannot be negative."
            )

        if login_attempts < 0 or failed_logins < 0:
            raise ValueError(
                "Login counts cannot be negative."
            )

        if not 0 <= ip_reputation_score <= 1:
            raise ValueError(
                "IP reputation score must be between 0 and 1."
            )

        if unusual_time_access not in [0, 1]:
            raise ValueError(
                "Unusual time access must be 0 or 1."
            )

        # Prepare input using original training features only
        input_data = pd.DataFrame([{
            "network_packet_size": network_packet_size,
            "protocol_type": protocol_type,
            "login_attempts": login_attempts,
            "session_duration": session_duration,
            "encryption_used": (
                encryption_used if encryption_used else None
            ),
            "ip_reputation_score": ip_reputation_score,
            "failed_logins": failed_logins,
            "browser_type": browser_type,
            "unusual_time_access": unusual_time_access
        }])

        # Random Forest prediction
        rf_prediction = int(
            random_forest_model.predict(input_data)[0]
        )

        # Logistic Regression prediction
        lr_prediction = int(
            logistic_regression_model.predict(input_data)[0]
        )

        # Convert numerical predictions into labels
        rf_result = (
            "Threat" if rf_prediction == 1 else "Safe"
        )

        lr_result = (
            "Threat" if lr_prediction == 1 else "Safe"
        )

        # Display results
        return render_template(
            "index.html",
            rf_result=rf_result,
            lr_result=lr_result,
            login_time_risk=login_time_risk,
            login_location_risk=login_location_risk
        )

    except (ValueError, TypeError) as error:

        return render_template(
            "index.html",
            error=str(error)
        )

    except Exception:

        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            error=(
                "Prediction could not be completed. "
                "Check the application logs."
            )
        )


if __name__ == "__main__":
    app.run(debug=True)
