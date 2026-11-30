import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

try:
    from statsmodels.tsa.stattools import adfuller, acf, pacf
except Exception:
    adfuller = acf = pacf = None


def sma(series, window):
    s = pd.Series(series, dtype=float)
    return s.rolling(window=window, min_periods=1).mean().to_numpy()


def ols_trend(series):
    y = np.asarray(series, dtype=float)
    t = np.arange(len(y), dtype=float)
    if len(y) < 2:
        return {"slope": 0.0, "classification": "Stable", "r_squared": 0.0}
    A = np.column_stack([np.ones(len(y)), t])
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ beta
    ss_res = np.sum((y-pred)**2)
    ss_tot = np.sum((y-y.mean())**2)
    r2 = 1-ss_res/ss_tot if ss_tot else 1.0
    threshold = max(np.std(y)*0.01, 1e-8)
    cls = "Crescendo" if beta[1] > threshold else "Decrescendo" if beta[1] < -threshold else "Stable"
    return {"slope": float(beta[1]), "classification": cls, "r_squared": float(r2)}


def adf_report(series):
    y = np.asarray(series, dtype=float)
    if adfuller is None or len(y) < 20:
        return {"error":"ADF requires statsmodels and at least 20 observations", "statistic":None,
                "p_value":None, "critical_values":{}, "stationary":False,
                "lag_used":0,"nobs":len(y)}
    stat,pval,lag,used,crit,_ = adfuller(y, autolag="AIC")
    return {"statistic":float(stat), "p_value":float(pval), "lag_used":int(lag),
            "nobs":int(used), "critical_values":{str(k):float(v) for k,v in crit.items()},
            "stationary":bool(pval < 0.05)}


def differencing(series, order=1):
    y = np.asarray(series, dtype=float)
    for _ in range(order):
        y = np.diff(y)
    return y


def acf_pacf(series, nlags=None):
    y = np.asarray(series, dtype=float)
    if len(y) < 4:
        return {"acf":[],"pacf":[],"lags":[],"confidence_band":0.0,
                "suggested_p":0,"suggested_q":0}
    if nlags is None:
        nlags = min(20, len(y)//2)
    nlags = max(1, min(nlags, len(y)-2))
    if acf is None:
        return {"acf":[],"pacf":[],"lags":list(range(nlags+1)),
                "confidence_band":1.96/np.sqrt(len(y)),"suggested_p":0,"suggested_q":0}
    acf_vals = acf(y, nlags=nlags, fft=True)
    pacf_vals = pacf(y, nlags=nlags, method="ywm")
    band = 1.96/np.sqrt(len(y))
    def cutoff(vals):
        for lag in range(1,len(vals)):
            if abs(vals[lag]) > band:
                continue
            return max(0, lag-1)
        return min(3, len(vals)-1)
    return {"acf":acf_vals.tolist(), "pacf":pacf_vals.tolist(),
            "lags":list(range(nlags+1)), "confidence_band":float(band),
            "suggested_p":cutoff(pacf_vals), "suggested_q":cutoff(acf_vals)}
