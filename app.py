"""StockSense — stock price predictor using machine learning. Made by Mandeep Kunasani."""
import os

from flask import Flask, render_template, request, jsonify

from model import run, DataError

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "stock-dev-key")
POPULAR = ["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]


@app.context_processor
def brand():
    return {"APP_NAME": "StockSense ML", "APP_ICON": "↗"}


@app.route("/")
def index():
    ticker = request.args.get("t", "").strip()
    model = request.args.get("m", "rf")
    years = int(request.args.get("y", 3)) if request.args.get("y", "3").isdigit() else 3
    years = min(max(years, 2), 10)
    result, error = None, None
    if ticker:
        try:
            result = run(ticker, years, model)
        except DataError as e:
            error = str(e)
        except Exception:
            error = "Something went wrong while training the model. Try another symbol."
    return render_template("index.html", r=result, error=error, t=ticker, m=model, y=years, popular=POPULAR)


@app.get("/api/predict")
def api_predict():
    t = request.args.get("t", "")
    if not t:
        return jsonify(error="pass ?t=SYMBOL"), 400
    try:
        r = run(t, 3, request.args.get("m", "rf"))
        return jsonify({k: r[k] for k in ("ticker", "model", "last_date", "last_close", "pred_close", "pred_change_pct", "metrics")})
    except DataError as e:
        return jsonify(error=str(e)), 404


@app.get("/healthz")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", 5007)))
