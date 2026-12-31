from flask import Flask, render_template, request, jsonify
from src.predict import predict_from_history, predict_from_price

app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict-history", methods=["POST"])
def handle_history():
    try:
        lags = [float(request.form[f"lag_{i}"]) for i in range(1, 5)]
        prediction = predict_from_history(*lags)
        return render_template(
            "index.html",
            history_result=f"Predicted Next-Week Demand: {prediction} units",
        )
    except (KeyError, ValueError) as e:
        return render_template("index.html", history_error=f"Invalid input: {e}"), 400


@app.route("/predict-price", methods=["POST"])
def handle_price():
    try:
        store_id = float(request.form["store_id"])
        total_price = float(request.form["total_price"])
        base_price = float(request.form["base_price"])
        prediction = predict_from_price(store_id, total_price, base_price)
        return render_template(
            "index.html",
            price_result=f"Predicted Demand (Price-Based): {prediction} units",
        )
    except (KeyError, ValueError) as e:
        return render_template("index.html", price_error=f"Invalid input: {e}"), 400


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
