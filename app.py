from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model and columns
model = pickle.load(open("model.pkl", "rb"))
feature_columns = pickle.load(open("feature_columns.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "ssc_p": float(request.form["ssc_p"]),
        "hsc_p": float(request.form["hsc_p"]),
        "degree_p": float(request.form["degree_p"]),
        "etest_p": float(request.form["etest_p"]),
        "mba_p": float(request.form["mba_p"]),

        "gender": request.form["gender"],
        "ssc_b": request.form["ssc_b"],
        "hsc_b": request.form["hsc_b"],
        "hsc_s": request.form["hsc_s"],
        "degree_t": request.form["degree_t"],
        "workex": request.form["workex"],
        "specialisation": request.form["specialisation"]
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([data])

    # Apply same one-hot encoding used during training
    input_df = pd.get_dummies(input_df)

    # Create dataframe with all training columns
    final_df = pd.DataFrame(columns=feature_columns)

    for col in input_df.columns:
        if col in final_df.columns:
            final_df[col] = input_df[col]

    final_df = final_df.fillna(0)

    # Prediction
    prediction = model.predict(final_df)[0]

    # Probability
    probabilities = model.predict_proba(final_df)[0]

    readiness_score = round(max(probabilities) * 100, 2)

    if prediction == 1:
        result = "Placement Likely"
    else:
        result = "Placement Unlikely"

    return render_template(
        "index.html",
        prediction=result,
        readiness_score=readiness_score
    )


if __name__ == "__main__":
    app.run(debug=True)