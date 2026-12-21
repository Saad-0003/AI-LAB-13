"""Local Flask app for the Iris classification model."""
from pathlib import Path
import math

import joblib
import pandas as pd
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "model.joblib"
if not MODEL_PATH.is_file():
    raise SystemExit("Model missing. Run python train_model.py first.")

# Load once at process startup; never fit or reload per request.
bundle = joblib.load(MODEL_PATH)
app = Flask(__name__)
features = bundle["features"]


@app.route("/", methods=["GET", "POST"])
def index():
    values, errors, result = {}, {}, None
    if request.method == "POST":
        values = {f["key"]: request.form.get(f["key"], "").strip() for f in features}
        numeric = {}
        for field in features:
            key, raw = field["key"], values[field["key"]]
            if not raw:
                errors[key] = "Enter a measurement."
                continue
            try:
                value = float(raw)
            except (ValueError, OverflowError):
                errors[key] = "Enter a valid number."
                continue
            if not math.isfinite(value):
                errors[key] = "Enter a finite number."
            elif not field["min"] <= value <= field["max"]:
                errors[key] = f"Enter a value from {field['min']:g} to {field['max']:g} cm."
            else:
                numeric[field["name"]] = value
        if not errors:
            row = pd.DataFrame([numeric], columns=bundle["feature_order"])
            code = int(bundle["model"].predict(row)[0])
            result = {
                "species": bundle["labels"][code],
                "measurements": [(f["label"], numeric[f["name"]]) for f in features],
            }
    return render_template(
        "index.html", features=features, values=values, errors=errors, result=result,
        report=bundle["report"], model_name=bundle["model_name"],
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
