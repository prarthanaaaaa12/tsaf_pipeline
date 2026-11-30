import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt
except Exception:
    ARIMA = SARIMAX = SimpleExpSmoothing = Holt = None


def _metrics(actual, predicted):
    actual = np.asarray(actual,float); predicted=np.asarray(predicted,float)
    n=min(len(actual),len(predicted)); actual=actual[-n:]; predicted=predicted[-n:]
    if n==0:
        return {"MAE":float("nan"),"MSE":float("nan"),"RMSE":float("nan")}
    mae=mean_absolute_error(actual,predicted)
    mse=mean_squared_error(actual,predicted)
    return {"MAE":float(mae),"MSE":float(mse),"RMSE":float(mse**0.5)}


def train_test_split(series, train_fraction=0.8):
    y=np.asarray(series,float)
    cut=max(2,int(len(y)*train_fraction))
    return y[:cut],y[cut:],cut


def fit_forecasts(series, train_fraction=0.8):
    y=np.asarray(series,float)
    train,test,cut=train_test_split(y,train_fraction)
    h=len(test)
    results={}; forecasts={}
    if ARIMA is None or len(train)<8:
        base=np.full(h,train[-1])
        results["ARIMA"]={**_metrics(test,base),"AIC":float("nan")}; forecasts["ARIMA"]=(base,None)
        results["SES"]={**_metrics(test,np.full(h,train[-1])),"AIC":float("nan")}; forecasts["SES"]=(np.full(h,train[-1]),None)
        results["Holt"]={**_metrics(test,np.full(h,train[-1])),"AIC":float("nan")}; forecasts["Holt"]=(np.full(h,train[-1]),None)
        return results, forecasts, cut

    best=None
    for p in range(0,4):
        for d in range(0,2):
            for q in range(0,4):
                try:
                    fit=ARIMA(train,order=(p,d,q),trend="t" if d==0 else "n").fit()
                    cand=(float(fit.aic),fit)
                    if np.isfinite(cand[0]) and (best is None or cand[0]<best[0]): best=cand
                except Exception:
                    pass
    if best:
        pred=np.asarray(best[1].forecast(h),float)
        results["ARIMA"]={**_metrics(test,pred),"AIC":best[0],"order":tuple(best[1].model_orders.values()) if hasattr(best[1],"model_orders") else None}
        forecasts["ARIMA"]=(pred,None)
    else:
        pred=np.full(h,train[-1]); results["ARIMA"]={**_metrics(test,pred),"AIC":float("nan")}; forecasts["ARIMA"]=(pred,None)

    try:
        ses=SimpleExpSmoothing(train).fit(optimized=True)
        pred=np.asarray(ses.forecast(h),float)
        results["SES"]={**_metrics(test,pred),"AIC":float(ses.aic)}; forecasts["SES"]=(pred,None)
    except Exception:
        pred=np.full(h,train[-1]); results["SES"]={**_metrics(test,pred),"AIC":float("nan")}; forecasts["SES"]=(pred,None)

    try:
        holt=Holt(train).fit(optimized=True)
        pred=np.asarray(holt.forecast(h),float)
        results["Holt"]={**_metrics(test,pred),"AIC":float(getattr(holt,"aic",float("nan")))}; forecasts["Holt"]=(pred,None)
    except Exception:
        pred=np.full(h,train[-1]); results["Holt"]={**_metrics(test,pred),"AIC":float("nan")}; forecasts["Holt"]=(pred,None)

    # Seasonal feasibility check: at least three complete cycles are needed.
    feasible=[]
    for s in (4,5,10):
        if len(train)>=3*s:
            feasible.append(s)
    forecasts["SARIMA_feasible_seasons"]=feasible
    return results, forecasts, cut
