
from flask import Flask, render_template, request, redirect, url_for, flash, session
import joblib
import pandas as pd
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

# -----------------------------
# LOAD EXISTING ML MODEL
# -----------------------------

MODEL_PATH = "sales_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

# Automatically identify model input features
if hasattr(model, "feature_names_in_"):
    FEATURES = list(model.feature_names_in_)
else:
    count = getattr(model, "n_features_in_", 3)

    default_features = [
        "TV", "Radio", "Newspaper",
        "Advertising"
    ]

    FEATURES = default_features[:count]

print("Model loaded successfully!")
print("Expected features:", FEATURES)


# HELPER: MAKE PREDICTION

def predict_sales(values):

    # Preserve original feature names if available
    if hasattr(model, "feature_names_in_"):
        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )
    else:
        input_data = np.array(
            [values],
            dtype=float
        )

    prediction = model.predict(input_data)[0]

    return float(prediction)


# -----------------------------
# DASHBOARD
# -----------------------------

@app.route("/")
def index():

    history = session.get("history", [])

    predictions = [
        item["prediction"] for item in history
    ]

    total_predictions = len(history)

    average_prediction = (
        round(np.mean(predictions), 2)
        if predictions else 0
    )

    highest_prediction = (
        round(max(predictions), 2)
        if predictions else 0
    )

    return render_template(
        "index.html",
        total_predictions=total_predictions,
        average_prediction=average_prediction,
        highest_prediction=highest_prediction,
        history=history[-5:],
        features=FEATURES
    )


# -----------------------------
# PREDICTOR
# -----------------------------

@app.route("/predictor", methods=["GET", "POST"])
def predictor():

    if request.method == "POST":

        try:
            values = []

            for feature in FEATURES:
                value = float(
                    request.form.get(feature, "")
                )

                if not np.isfinite(value) or value < 0:
                    raise ValueError(
                        "Enter valid non-negative values."
                    )

                values.append(value)

            prediction = predict_sales(values)

            history = session.get("history", [])

            history.append({
                "prediction": round(prediction, 2),
                "date": datetime.now().strftime(
                    "%d %b %Y, %I:%M %p"
                ),
                "inputs": dict(zip(FEATURES, values))
            })

            # Keep the latest 50 predictions
            session["history"] = history[-50:]

            return render_template(
                "predictor.html",
                features=FEATURES,
                prediction=round(prediction, 2),
                inputs=dict(zip(FEATURES, values))
            )

        except (ValueError, TypeError):
            flash(
                "Please enter valid non-negative numbers.",
                "error"
            )

    return render_template(
        "predictor.html",
        features=FEATURES,
        prediction=None,
        inputs={}
    )


# -----------------------------
# PREDICTION HISTORY
# -----------------------------

@app.route("/history")
def history():

    records = session.get("history", [])

    return render_template(
        "history.html",
        history=list(reversed(records))
    )


# -----------------------------
# CLEAR HISTORY
# -----------------------------

@app.route("/clear-history", methods=["POST"])
def clear_history():

    session.pop("history", None)

    flash("Prediction history cleared.", "success")

    return redirect(url_for("history"))


# -----------------------------
# RUN APPLICATION
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True)
