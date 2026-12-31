from abc import ABC, abstractmethod
from dataclasses import dataclass
import pandas as pd
from typing import Any, Callable, Optional
from enum import Enum, auto
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from pathlib import Path


class Metric(Enum):
    """Just used for keeping track of the available metrics"""
    Accuracy = auto()
    Recall = auto()
    F1 = auto()
    Precision = auto()

    RMSE = auto()
    MAE = auto()


class KPI(ABC):
    """This class will represent a KPI (Key Peepee Indicator) that we want to forecast (e.g.: It asks a question about the future and interprets the answer.)
    -> Average Wholesale price of the shop tomorrow
    The KPI will define the Data (e.g.: Input features) and Interpret the output of the predictor"""
    name: str
    unit: str
    description: str

    @abstractmethod
    def extract(self, prices: pd.DataFrame, info: pd.DataFrame, days:pd.DatetimeIndex) -> pd.DataFrame:
        """This method will extract the KPI from the given dataframes (e.g.: daily average price of the items in the shop)
        The return will be a Dataframe consisting of row for each day in the given days and one column per target (e.g.: in case of One-hot encoding, there will be one binary column per item)
        days is a DatetimeIndex. (This is to ensure that only valid, non-absent days are used)"""

    def __call__(self, prices: pd.DataFrame, info: pd.DataFrame, days:pd.DatetimeIndex) -> pd.DataFrame:
        return self.extract(prices, info, days)

    @abstractmethod
    def score(self, forecast: pd.DataFrame, actual: pd.DataFrame) -> dict[Metric, float]:
        """This method will score the forecast against the actual values (e.g.: RMSE; Accuracy)"""


class BinaryKPI(KPI):
    """Another abstract class that represents a KPI that is binary"""

    threshold:float = 0.5

    def decision(self, forecast: pd.DataFrame) -> pd.DataFrame:
        """This is external from the score method, so It can be overridden later"""
        return forecast >= self.threshold

    def score(self, forecast, actual):
        """This method will score the forecast against the actual values (e.g.: RMSE; Accuracy)"""
        assert forecast.index.equals(actual.index), "Forecast and actual must have the same index"
        assert forecast.shape == actual.shape, "Forecast and actual must have the same shape"
        assert not forecast.empty, "Forecast is empty"
        #Removed for compatibility with numeric predictors.
        # assert (forecast.ge(0) & forecast.le(1)).fillna(False).to_numpy().all(), "Forecast must be between 0 and 1"
        
        assert actual.isin([0, 1]).to_numpy().all(), "Actual must be binary (0 or 1)"

        if not np.isfinite(forecast.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError("Binary forecast contains NaN or infinite scores")
        assert forecast.columns.equals(actual.columns), "Forecast and actual must have the same columns"

        observed = actual.to_numpy(dtype=bool).ravel()
        predicted = self.decision(forecast).to_numpy(dtype=bool).ravel()

        precision, recall, f1, _ = precision_recall_fscore_support(
            observed, predicted, average="binary", zero_division=0
        )

        return {
            Metric.Accuracy: float((observed == predicted).mean()),
            Metric.Precision: float(precision),
            Metric.Recall: float(recall),
            Metric.F1: float(f1),
        }

class NumericKPI(KPI):
    """Another abstract class that represents a KPI that is numeric"""

    def score(self, forecast, actual):
        """This method will score the forecast against the actual values (e.g.: RMSE; Accuracy)"""
        assert forecast.index.equals(actual.index), "Forecast and actual must have the same index"
        assert forecast.shape == actual.shape, "Forecast and actual must have the same shape"
        assert not forecast.empty, "Forecast is empty"
        assert forecast.columns.equals(actual.columns), "Forecast and actual must have the same columns"


        forecast = forecast.to_numpy(dtype=np.float64,na_value=np.nan)
        actual = actual.to_numpy(dtype=np.float64,na_value=np.nan)

        assert np.isfinite(forecast).all(), "Forecast must be finite"
        assert np.isfinite(actual).all(), "Actual must be finite"

        return {
            Metric.RMSE: float(np.sqrt(np.square(forecast - actual).mean())),
            Metric.MAE: float(np.abs(forecast - actual).mean()),
        }


class EmoteKPI(BinaryKPI):
    """This KPI is the daily emote availability in the shop."""
    name: str = "Emote Availability"
    unit: str = ""
    description: str = "Is the emote available in the shop today?"

    def __init__(self, item_keys: list[str]|tuple[str]):
        self.item_keys:pd.Index = pd.Index(item_keys, name = "ItemKey")
        assert self.item_keys.is_unique, "Item keys cannot occur multiple times"
        assert not self.item_keys.empty, "Item keys are empty!"

    def extract(self, prices: pd.DataFrame, info: pd.DataFrame, days:pd.DatetimeIndex) -> pd.DataFrame:
        available = prices.reset_index()
        occurrences = available.loc[
            available["ItemKey"].isin(self.item_keys),
            ["Date", "ItemKey"]
        ]

        counts = pd.crosstab(
            occurrences["Date"],
            occurrences["ItemKey"]
        )
        counts = counts.reindex(index=days, columns=self.item_keys, fill_value=0).gt(0).astype(int)

        return counts


def daily_prices(prices: pd.DataFrame) -> pd.Series:
    """This is a helper function that will extract daily prices from the prices dataframe"""
    offerings = prices.reset_index()

    #assert not offerings[["Date", "ItemKey", "Price"]].isna().any().any(), "Prices dataframe contains NaN values in Date, ItemKey or Price columns"
    #assert not (offerings["Price"] < 0).any(), "Prices dataframe contains negative prices"

    return offerings.groupby(["Date","ItemKey"])["Price"].min()

class TotalShopPrice(NumericKPI):
    """This KPI is the total price of all items in the shop."""
    name: str = "Total Shop Price"
    unit: str = "V-Bucks"
    description: str = "The total price of all items in the shop per day."

    def extract(self, prices, info, days):
        offerings = daily_prices(prices)
        totals = offerings.groupby(level="Date").sum(min_count=1) # min_count=1 ensures that if all values are NaN, the sum is NaN instead of 0
        return totals.reindex(days, fill_value=0).to_frame("Total VBucks")

class MaxItemsForBudget(NumericKPI):
    """This KPI is the maximum number of items that can be bought with a given budget.
    (This will go bottom-up to avoid having to solve the knapsack problem here for this test KPI)"""
    name: str = "Max Items For Budget"
    unit: str = "Items"
    description: str = "The maximum number of items that can be bought with a given budget."

    def __init__(self, budget:int):
        self.budget:int = budget

    def extract(self, prices, info, days):
        offerings = daily_prices(prices)

        counts = offerings.groupby(level="Date").agg(lambda x: int(x.sort_values().cumsum().le(self.budget).sum())) # probably should have split the lambda into its own function
        return counts.reindex(days, fill_value=0).to_frame(f"item count")


class Predictor(ABC):
    """This class represents a predictor, aka a model that will produce a forecast for a set of future dates. (This is an abstract class)"""

    supports_binary = True # This will indicate if the predictor supports binary KPIs. (default false.) # Nvm, I change how the Binary KPI works.

    @abstractmethod
    def forecast(self, train:pd.DataFrame, dates:pd.DatetimeIndex) -> pd.DataFrame:
        """Return one row per requested date, with the same columns as train."""


@dataclass
class SeerResult:
    """This class will represent the result of a Seer forecast"""
    forecast: pd.DataFrame
    actual: pd.DataFrame
    scores: dict[Metric, float]
    KPI: Optional[KPI] = None

    def plot(self, ax=None, title:str|None = None, **kwargs):
        """This method will plot the forecast and actual values"""

        if isinstance(self.KPI, BinaryKPI):
            return

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 5))

        for x in self.forecast.columns:
            self.forecast[x].rename("Forecast").plot(ax=ax, color="orange", legend=True)
            self.actual[x].rename("Actual").plot(ax=ax, color="blue", legend=True)

        ax.set_title(title or "Forecast vs Actual")
        ax.set_xlabel("Date")
        ax.set_ylabel("Value")
        ax.legend()
        return ax

class Seer:
    """This class will prepare the data / handle splitting and use the predictor to make a forecast.
    e.g.: It represents one forecasting window."""

    def __init__(self, prices:pd.DataFrame, info:pd.DataFrame, cutoff:str|pd.Timestamp, horizon:int=31):
        assert isinstance(horizon, int) and horizon > 0, "Horizon must be a positive integer"
        self.cutoff:pd.Timestamp = pd.Timestamp(cutoff)
        dates = prices.index.get_level_values("Date")
        assert self.cutoff in dates, "Cutoff must be a date in the prices dataframe"

        self.dates = pd.date_range(self.cutoff + pd.Timedelta(days=1), periods=horizon, name="Date")

        self.train_prices = prices.loc[dates <= self.cutoff]

        self.train_days: pd.DatetimeIndex = self.train_prices.index.get_level_values("Date").unique().sort_values() # type: ignore

        self.train_info = info.loc[info.index.isin(self.train_prices.index.get_level_values("ItemKey").unique())]

        self.test_prices = prices.loc[dates.isin(self.dates)]
        self.info = info

    def forecast(self, kpi:KPI, model:Predictor, filename:str|None = None, folder:Path|None = None) -> pd.DataFrame:
        """This method will forecast the KPI using the given model and return the forecasted values as a df."""
        train = kpi.extract(self.train_prices, self.train_info, self.train_days)
        train = train.asfreq("D")
        prediction = model.forecast(train, self.dates)

        assert prediction.index.equals(self.dates), "Prediction index must match the requested dates"
        assert prediction.columns.equals(train.columns), "Prediction columns must match the train columns"

        if filename is not None and filename != "": 
            if folder is None:
                folder = Path("out")
            assert isinstance(folder, Path), "Folder must be a pathlib.Path object"
            assert isinstance(filename, str), "Filename must be a string"

            folder.mkdir(parents=True, exist_ok=True)

            prediction.to_parquet(folder / (filename + ".parquet" if not filename.endswith(".parquet") else ""))

        return prediction

    def fullforecast(self, kpi:KPI, model:Predictor) -> SeerResult:
        """The fullforecast method is for forecasting a range of dates that are already available (e.g.: for scoring the model)"""
        obs: pd.DatetimeIndex = self.test_prices.index.get_level_values("Date").unique() # type: ignore
        missing = self.dates.difference(obs)

        assert missing.empty, f"Missing dates in test prices: {missing.strftime('%Y-%m-%d').tolist()}"

        prediction = self.forecast(kpi, model)
        actual = kpi.extract(self.test_prices, self.info, self.dates)
        scores = kpi.score(prediction, actual)
        return SeerResult(forecast=prediction, actual=actual, scores=scores, KPI=kpi)