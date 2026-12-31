import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from xgboost import XGBClassifier, XGBRegressor

from .Forecasting import Predictor, KPI, BinaryKPI, NumericKPI, Metric # type: ignore

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import logging 
from neuralforecast import NeuralForecast
from neuralforecast.models import KAN, MLP, NHITS

import torch
from joblib import Parallel, delayed, parallel_config

#hide log training messages
for _name in ["pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric", "neuralforecast"]:
    logging.getLogger(_name).setLevel(logging.ERROR)


class SeasonalNaivePredictor(Predictor):
    """This is a test predictor that will use seasonal naive """

    supports_binary = True

    def __init__(self, period:int = 7): # Initializing the SeasonalNaivePredictor
        assert isinstance(period, int) and period > 0, "Period must be a positive integer"
        self.period:int = period
        # If the Predictor needs to be fitted / trained before forecasting, a fit method should be implemented and called if necessary.

    def forecast(self, train:pd.DataFrame, dates:pd.DatetimeIndex) -> pd.DataFrame:
        """Forecast the next values using seasonal naive"""
        # The input data looks like this:
        # train: pd.DataFrame with every row being a date and every column being a KPI
        # | date | kpi1 | kpi2 | ... |
        # ...
        # The dates are the future dates we want to predict, e.g.: all values to fill in the forecast horizon.
        # [date1, date2, date3, ...]
        # This is already passed as a DatetimeIndex, so it can just be used directly on a new series or dataframe.


        # The asserts are just used to validate the input data; e.g.: They are optional!
        assert not train.empty and isinstance(train.index, pd.DatetimeIndex), "Train dataframe must be non-empty and have a DatetimeIndex"
        assert not train.index.hasnans and train.index.is_unique, "Train dataframe index must not have NaNs and must be unique"

        ctoff = train.index.max() # last date in the training data
        assert not dates.hasnans and dates.is_unique and (dates > ctoff).all(), "Dates must not have NaNs, must be unique and must be after the last date in train"

        season_dates = pd.date_range(end=ctoff, periods=self.period, freq="D") # dates for the last season to use for forecasting (e.g.: the last 7 days if period=7 until the cutoff date)
        last_season = train.reindex(season_dates) # reindex makes sure that the last season has the same index as the season_dates
        assert not last_season.isna().any().any(), "Train dataframe does not have enough data for the requested period"
        days_next = (dates - ctoff).days # number of days to forecast ahead for each date in the dates index
        positions = (days_next - 1) % self.period # positions in the last season to use for each date in the dates index
        res = last_season.iloc[positions].copy() # copy the values from the last season based on the calculated positions
        res.index = dates # set the index of the result to the dates we want to forecast

        return res # return the forecasted values as a dataframe with the same structure as the train dataframe (ideally, we can chain this forever (e.g.: predict on the forecasted values again and again.))


class XGBoostPredictor(Predictor):
    """Fit one pooled next-day model per KPI and recursively forecast ahead."""

    supports_binary = True

    def __init__(
        self,
        lookback: int = 7,
        *,
        binary: bool = False,
        n_estimators: int = 100,
        max_depth: int = 5,
        learning_rate: float = 0.1,
    ):
        if not isinstance(lookback, int) or lookback < 1:
            raise ValueError("lookback must be a positive number of days")
        self.lookback = lookback
        self.binary = binary
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth,
                           learning_rate=learning_rate, random_state=42, n_jobs=1)
        if torch.cuda.is_available():
            self.params.update(device="cuda", tree_method="hist")

    def forecast(self, train: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        if train.empty or not isinstance(train.index, pd.DatetimeIndex):
            raise ValueError("Expected daily training data with a DatetimeIndex")
        if train.index.hasnans or not train.index.is_unique or not train.columns.is_unique:
            raise ValueError("Training dates and target labels must be unique and dates present")
        if not train.index.equals(train.index.normalize()):
            raise ValueError("Expected training dates at midnight")
        train = train.sort_index().asfreq("D")
        if (dates.empty or dates.hasnans or not dates.is_unique
                or not dates.equals(dates.normalize()) or (dates <= train.index[-1]).any()):
            raise ValueError("Expected unique future dates at midnight")


        values = train.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError("Training data contains infinite values")
        if self.binary and not np.isin(values[~np.isnan(values)], [0, 1]).all():
            raise ValueError("Binary mode requires 0/1 observations")
        if len(train) <= self.lookback:
            raise ValueError(f"Need at least {self.lookback + 1} days to form a training example")

        # Each example belongs to one target: its last L days, then its next day.
        width = self.lookback + 1
        windows = sliding_window_view(values.T, width, axis=1).reshape(-1, width)
        # Each window ends on the day whose value we want to predict.
        target_dates = train.index[self.lookback:]

        # windows is ordered by target column, then by date within that column.
        weekdays = np.tile(target_dates.dayofweek.to_numpy(), train.shape[1])

        valid = ~np.isnan(windows).any(axis=1)
        if not valid.any():
            raise ValueError("No complete lag windows available for training")

        X = np.column_stack((windows[valid, :-1], weekdays[valid]))
        y = windows[valid, -1]
        history = values[-self.lookback:].T.copy()
        if np.isnan(history).any():
            raise ValueError("Every target needs a complete final lag window")

        horizon = pd.date_range(train.index[-1] + pd.DateOffset(days=1), dates.max(), freq="D")
        predictions = np.empty((len(horizon), train.shape[1]))
        if np.all(y == y[0]):
            predictions.fill(y[0])
        else:
            if self.binary:
                model = XGBClassifier(objective="binary:logistic", **self.params)
            else:
                model = XGBRegressor(objective="reg:squarederror", **self.params)
            model.fit(X, y)

            for step, day in enumerate(horizon):
                weekdays = np.full(history.shape[0], day.dayofweek)
                X_next = np.column_stack((history, weekdays))

                if self.binary:
                    next_day = model.predict_proba(X_next)[:, 1]
                else:
                    next_day = model.predict(X_next)

                predictions[step] = next_day
                history = np.column_stack((history[:, 1:], next_day))
        result = pd.DataFrame(predictions, index=horizon, columns=train.columns)
        return result.loc[dates].set_axis(dates)

def prepare(train, dates):
    """Fill missing days and list every future day up to the last requested date"""
    train = train.sort_index().asfreq("D").astype(float).ffill()
    horizon = pd.date_range(train.index[-1] + pd.Timedelta(days=1), dates.max(), freq="D")
    return train, horizon

class ARIMAPredictor(Predictor):
    """Fits one ARIMA model per KPI column"""

    def __init__(self, order=(1, 1, 1)):
        self.order = order      #(p, d, q)

    @staticmethod
    def _forecast_arima_column(series, order, horizon):
        """This is a helper function to speed up ARIMA by utilizing paralellization.
        -> It is static, so the entire class does not need to be pickled for joblib to conduct its magic."""
        fit = SARIMAX(series, order=order).fit(disp=False)
        return fit.forecast(horizon).to_numpy()

    def forecast(self, train, dates):
        train, horizon = prepare(train, dates)
        #empty table: one row per future day, one column per KPI
        out = pd.DataFrame(index=horizon, columns=train.columns, dtype=float)

        if train.shape[1] == 1:
            col = train.columns[0]
            out[col] = self._forecast_arima_column(train[col], self.order, len(horizon))
        else:
            #parallelize the ARIMA fitting and forecasting for each column
            with parallel_config(n_jobs = -2,inner_max_num_threads=1, backend="loky"): #lowkey good.
                forecasts = Parallel()(
                    delayed(self._forecast_arima_column)(train[col], self.order, len(horizon))
                    for col in train.columns
                )# First time using joblib and I have to say that it's pretty nice!

            for col, forecast in zip(train.columns, forecasts):
                out[col] = forecast # Now we have the SPEEED


        """for col in train.columns:
            fit = SARIMAX(train[col], order=self.order).fit(disp=False)     #learn from past
            out[col] = fit.forecast(len(horizon)).to_numpy()            #predict the future
        """
        return out.loc[dates].set_axis(dates)           #keep only the requested days


class RidgePredictor(Predictor):
    """Ridge regression on the last days plus weekday, one model per KPI column"""

    def __init__(self, lookback=28, alpha=100.0):
        self.lookback = lookback    #how many past days the model sees
        self.alpha = alpha          

    def _features(self, history, day):
        """Last 'lookback' values + the weekday as seven 0/1 columns"""
        weekday = np.eye(7)[day.dayofweek]
        return np.concatenate([history[-self.lookback:], weekday])

    def forecast(self, train, dates):
        train, horizon = prepare(train, dates)
        out = pd.DataFrame(index=horizon, columns=train.columns, dtype=float)

        for col in train.columns:
            values = train[col].to_numpy()

            #building the training table (past day -> next day)
            X, y = [], []
            for t in range(self.lookback, len(values)):
                X.append(self._features(values[:t], train.index[t]))
                y.append(values[t])

            #scale the features, then fit the ridge
            model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
            model.fit(X, y)

            #predict one day at a time and reuse each prediction as history
            history = list(values)
            for day in horizon:
                prediction = model.predict([self._features(history, day)])[0]
                history.append(prediction)

            out[col] = history[len(values):]    #keep only the predicted days

        return out.loc[dates].set_axis(dates)



class NeuralPredictor(Predictor):
    """Shared code for all neuralforecast models. Subclasses only set model_class."""

    model_class = None
    model_defaults = {
        "input_size": 56,
        "max_steps": 300,
        "num_lr_decays": 3,
        "scaler_type": 'robust',
        "random_seed": 42,
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "enable_checkpointing": False,
        "logger": False,
    }

    def __init__(self, **model_args):
        if model_args.get("accelerator") is None:
            model_args["accelerator"] = "gpu" if torch.cuda.is_available() else "cpu"

        if model_args.get("devices") is None:
            model_args["devices"] = 1

        self.model_args = model_args

    def forecast(self, train, dates):
        train, horizon = prepare(train, dates)

        #wide table -> long table with the columns ds, unique_id, y
        long = train.rename_axis(index="ds", columns="unique_id").reset_index()
        long = long.melt(id_vars="ds", var_name="unique_id", value_name="y")

        model = self.model_class(h=len(horizon), **{**self.model_defaults, **self.model_args})
        nf = NeuralForecast(models=[model], freq="D")
        nf.fit(long)

        #long table -> wide table again same columns as train
        wide = nf.predict().pivot(index="ds", columns="unique_id", values=self.model_class.__name__)
        out = wide.loc[dates, train.columns].astype(float)
        out.columns = train.columns
        return out.set_axis(dates)

class NHITSPredictor(NeuralPredictor):
    model_class = NHITS

class MLPPredictor(NeuralPredictor):
    model_class = MLP

class KANPredictor(NeuralPredictor):
    model_class = KAN

"""

# No longer needed, I used a different approach

# Adapters for the binary KPI. (This is a bit of a hack to make the written predictors work with the binary KPI.)
class BinaryScoreAdapter(Predictor):
    "Use a numeric predictor to score binary availability. (e.g.: of emotes)" # Single quotes, because I this is not active
    supports_binary = True

    def __init__(self, model: Predictor):
        self.model = model

    def forecast(self, train, dates):
        scores = self.model.forecast(train, dates)
        if not np.isfinite(scores.to_numpy(dtype=float)).all():
            raise ValueError("non-finite emote scores!")
        return scores.clip(lower=0.0, upper=1.0)
        
"""