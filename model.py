"""
StockSense ML engine: fetches daily prices, engineers features, trains models and
predicts the next trading day's close.
Educational project, not financial advice.  Author: Mandeep Kunasani
"""
import io
import time

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"}
_CACHE = {}
FEATURES = ["ret_1", "ret_2", "ret_3", "ret_5", "ma5_ratio", "ma20_ratio", "ma50_ratio", "vol_10", "rsi_14", "vol_change", "hl_range"]


class DataError(Exception):
    pass


def _yahoo(ticker, years):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    r = requests.get(url, params={"range": f"{years}y", "interval": "1d", "includeAdjustedClose": "true"}, headers=UA, timeout=12)
    r.raise_for_status()
    res = r.json()["chart"]["result"]
    if not res:
        raise DataError("no data")
    res = res[0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"Date": pd.to_datetime(res["timestamp"], unit="s").normalize(), "Open": q["open"], "High": q["high"],
                       "Low": q["low"], "Close": q["close"], "Volume": q["volume"]}).dropna()
    meta = res.get("meta", {})
    return df, {"currency": meta.get("currency", ""), "name": meta.get("longName") or meta.get("shortName") or ticker,
                "exchange": meta.get("exchangeName", "")}


def _stooq(ticker, years):
    sym = ticker.lower()
    if sym.endswith(".ns"):
        raise DataError("stooq has no NSE data")
    if "." not in sym:
        sym += ".us"
    r = requests.get("https://stooq.com/q/d/l/", params={"s": sym, "i": "d"}, headers=UA, timeout=12)
    r.raise_for_status()
    if not r.text.startswith("Date"):
        raise DataError("no data")
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"])
    df = df[df["Date"] >= df["Date"].max() - pd.DateOffset(years=years)]
    return df, {"currency": "USD", "name": ticker.upper(), "exchange": "stooq"}


def load_prices(ticker: str, years: int = 3):
    ticker = ticker.strip().upper()
    key = (ticker, years)
    if key in _CACHE and time.time() - _CACHE[key][0] < 1800:
        return _CACHE[key][1]
    errors = []
    for source in (_yahoo, _stooq):
        try:
            df, meta = source(ticker, years)
            if len(df) < 120:
                raise DataError("not enough history")
            df = df.sort_values("Date").reset_index(drop=True)
            _CACHE[key] = (time.time(), (df, meta))
            return df, meta
        except Exception as e:
            errors.append(f"{source.__name__}: {e}")
    raise DataError(f"Couldn't download prices for '{ticker}'. Check the symbol (e.g. AAPL, TCS.NS, RELIANCE.NS).")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"]
    for n in (1, 2, 3, 5):
        d[f"ret_{n}"] = c.pct_change(n)
    for n in (5, 20, 50):
        d[f"ma{n}_ratio"] = c / c.rolling(n).mean() - 1
    d["vol_10"] = d["ret_1"].rolling(10).std()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    d["vol_change"] = d["Volume"].pct_change().replace([np.inf, -np.inf], np.nan).clip(-5, 5)
    d["hl_range"] = (d["High"] - d["Low"]) / c
    d["target_ret"] = c.shift(-1) / c - 1  # tomorrow's return (what we predict)
    return d


def run(ticker: str, years: int = 3, model_name: str = "rf"):
    df, meta = load_prices(ticker, years)
    d = add_features(df)
    latest = d.iloc[[-1]]  # today's row: features known, target unknown
    d = d.dropna(subset=FEATURES + ["target_ret"])
    split = int(len(d) * 0.8)
    train, test = d.iloc[:split], d.iloc[split:]
    if model_name == "linear":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    else:
        model = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train["target_ret"])
    pred_ret = model.predict(test[FEATURES])
    pred_close = test["Close"].values * (1 + pred_ret)
    actual_close = test["Close"].shift(-1).values
    mask = ~np.isnan(actual_close)
    actual_close, pred_close_m = actual_close[mask], pred_close[mask]
    naive = test["Close"].values[mask]  # baseline: tomorrow = today
    metrics = {
        "mae": float(mean_absolute_error(actual_close, pred_close_m)),
        "rmse": float(np.sqrt(mean_squared_error(actual_close, pred_close_m))),
        "r2": float(r2_score(actual_close, pred_close_m)),
        "naive_mae": float(mean_absolute_error(actual_close, naive)),
        "direction_acc": float(np.mean(np.sign(pred_ret[mask]) == np.sign(test["target_ret"].values[mask])) * 100),
        "train_rows": len(train), "test_rows": len(test),
    }
    next_ret = float(model.predict(latest[FEATURES].fillna(0))[0])
    last_close = float(df["Close"].iloc[-1])
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = sorted(zip(FEATURES, model.feature_importances_.round(3).tolist()), key=lambda x: -x[1])[:6]
    hist = df.tail(180)
    test_dates = test["Date"].dt.strftime("%Y-%m-%d").values[mask]
    return {
        "ticker": ticker.upper(), "meta": meta, "model": "Random Forest" if model_name != "linear" else "Ridge Regression",
        "last_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"), "last_close": last_close,
        "pred_close": last_close * (1 + next_ret), "pred_change_pct": next_ret * 100,
        "metrics": metrics, "importances": importances,
        "chart_hist": {"dates": hist["Date"].dt.strftime("%Y-%m-%d").tolist(), "close": hist["Close"].round(2).tolist()},
        "chart_test": {"dates": list(test_dates[-120:]), "actual": np.round(actual_close[-120:], 2).tolist(), "pred": np.round(pred_close_m[-120:], 2).tolist()},
        "high_52w": float(df.tail(252)["High"].max()), "low_52w": float(df.tail(252)["Low"].min()),
    }
