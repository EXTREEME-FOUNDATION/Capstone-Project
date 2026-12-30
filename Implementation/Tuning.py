import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .Forecasting import Predictor
from .Predictors import (ARIMAPredictor, RidgePredictor, SeasonalNaivePredictor, XGBoostPredictor, prepare)


class SarimaPredictor(Predictor):
    """ARIMA with an optional weekly pattern (seasonal_order) and constant (trend='c')"""

    def __init__(self, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), trend=None):
        self.order, self.seasonal_order, self.trend = order, seasonal_order, trend

    def forecast(self, train, dates):
        train, horizon = prepare(train, dates)
        out = pd.DataFrame(index=horizon, columns=train.columns, dtype=float)
        for col in train.columns:
            fit = SARIMAX(train[col], order=self.order, seasonal_order=self.seasonal_order,
                          trend=self.trend).fit(disp=False)
            out[col] = fit.forecast(len(horizon)).to_numpy()
        return out.loc[dates].set_axis(dates)


class LogPredictor(Predictor):
    """Fits any model on log(values), so that big spikes weigh less"""

    def __init__(self, model):
        self.model = model

    def forecast(self, train, dates):
        return np.expm1(self.model.forecast(np.log1p(train.astype(float)), dates))


class MedianPredictor(Predictor):
    """Simple baseline: the median of the last `window` days, repeated"""

    def __init__(self, window=28):
        self.window = window

    def forecast(self, train, dates):
        median = train.tail(self.window).median()
        return pd.DataFrame([median] * len(dates), index=dates, columns=train.columns)


class EnsemblePredictor(Predictor):
    """Average of several models. Their individual errors often partly cancel out"""

    def __init__(self, *models):
        self.models = models

    def forecast(self, train, dates):
        return sum(m.forecast(train, dates) for m in self.models) / len(self.models)



def build_candidates():
    c = {
        # what we already have (reference points)
        "Naive 14": SeasonalNaivePredictor(period=14),
        "ARIMA 212 (current)": ARIMAPredictor((2, 1, 2)),
        "ARIMA 111 (current)": ARIMAPredictor((1, 1, 1)),
        "Ridge 28/100 (current)": RidgePredictor(28, 100),
    }
    for w in [7, 28, 56]:
        c[f"Median {w}"] = MedianPredictor(w)
    for lookback in [7, 14, 28, 56]:
        for alpha in [3, 10, 30, 100]:
            c[f"Ridge {lookback}/{alpha}"] = RidgePredictor(lookback, alpha)
    for order in [(0, 1, 1), (1, 0, 1), (2, 0, 2), (3, 1, 2)]:
        c[f"ARIMA {order}"] = ARIMAPredictor(order)
    c["ARIMA 101 + constant"] = SarimaPredictor((1, 0, 1), trend="c")
    c["ARIMA 202 + constant"] = SarimaPredictor((2, 0, 2), trend="c")
    c["SARIMA weekly"] = SarimaPredictor((1, 1, 1), (1, 0, 1, 7))
    c["Log ARIMA 212"] = LogPredictor(ARIMAPredictor((2, 1, 2)))
    c["Log Ridge 14/10"] = LogPredictor(RidgePredictor(14, 10))
    for depth in [2, 3]:
        c[f"XGBoost depth {depth}"] = XGBoostPredictor(lookback=14, max_depth=depth,
                                                       learning_rate=0.03)
    c["Ensemble ARIMA212 + Ridge14"] = EnsemblePredictor(
        ARIMAPredictor((2, 1, 2)), RidgePredictor(14, 10))
    c["Ensemble ARIMA212 + Ridge14 + Median28"] = EnsemblePredictor(
        ARIMAPredictor((2, 1, 2)), RidgePredictor(14, 10), MedianPredictor(28))
    return c


def backtest(series, model, cutoffs, gap=1, days=31):
    """MAE for each cutoff.
    gap  = days between the last known day and the first day we are scored on"""
    errors = []
    for cutoff in pd.to_datetime(cutoffs):
        dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=gap + days)
        train = series.loc[:cutoff].asfreq("D").ffill()      # only the past
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = model.forecast(train, dates)
        scored = dates[gap:].intersection(series.index)      # skip missing days
        assert len(scored) > 0, f"No actual data after {cutoff:%Y-%m-%d}"
        errors.append(float(np.abs(forecast.loc[scored].to_numpy()
                                   - series.loc[scored].to_numpy()).mean()))
    return pd.Series(errors, index=cutoffs)


def compare(series, candidates, cutoffs, gap=1):
    """One row per model, best first"""
    rows = {}
    for name, model in candidates.items():
        try:
            e = backtest(series, model, cutoffs, gap)
            rows[name] = {"mean MAE": e.mean(), "worst MAE": e.max()}
        except Exception as error:                           
            print(f"skipped {name}: {error}")
    return pd.DataFrame(rows).T.sort_values("mean MAE")
