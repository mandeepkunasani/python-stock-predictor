# StockSense ML

Downloads daily prices (Yahoo Finance, with a Stooq fallback), engineers features (returns, MA ratios, RSI, volatility), trains Random Forest or Ridge Regression on a time-ordered 80/20 split, and predicts the next close. Reports MAE, RMSE, R² and direction accuracy against a naive baseline, with charts. Works with US and NSE tickers (AAPL, TCS.NS). Educational, not financial advice.

**Tech stack:** Flask, pandas, NumPy, scikit-learn, Chart.js

## Run locally (Mac / Linux)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Deploy on Render
- **Runtime:** Python 3 · **Build:** `pip install -r requirements.txt`
- **Start:** `gunicorn app:app --timeout 120`
- Or just push this repo: `render.yaml` sets everything up.

| Environment variable | Purpose |
|---|---|
| — | No environment variables needed |

---
**Made by Mandeep Kunasani**, B.Tech CSE, SRM Institute of Science and Technology
Customer support: mandeepkunasani@gmail.com · +91 95734 62444 · [GitHub](https://github.com/mandeepkunasani)
