from abc import ABC, abstractmethod
from dataclasses import dataclass
import pandas as pd
from typing import Any, Callable, Optional
from enum import Enum, auto

class Metric(Enum):
    """Just used for keeping track of the available metrics"""
    Accuracy = auto()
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


    @abstractmethod
    def score(self, forecast: pd.Series, actual: pd.Series) -> dict[Metric, float]:
        """This method will score the forecast against the actual values (e.g.: RMSE; Accuracy)"""

    @abstractmethod
    def interpret(self, forecast: pd.Series) -> pd.Series:
        """This method will interpret the forecast (e.g.: for regression, output might be scaled; for classification, output might be cutoff at 0.5 etc...)"""

class BinaryKPI(KPI):
    """Another abstract class that represents a KPI that is binary"""

    threshold:float = 0.5

    def decision(self, forecast: pd.Series) -> pd.Series:
        """This is external from the score method, so It can be overridden later"""
        return (forecast >= self.threshold).astype(int)

    def score(self, forecast, actual):
        """This method will score the forecast against the actual values (e.g.: RMSE; Accuracy)"""
        assert forecast.index.equals(actual.index), "Forecast and actual must have the same index"
        assert forecast.shape == actual.shape, "Forecast and actual must have the same shape"
        return {
            Metric.Accuracy: (self.decision(forecast)).mean()
        }

    def interpret(self, forecast):
        """This method will interpret the forecast (e.g.: for regression, output might be scaled; for classification, output might be cutoff at 0.5 etc...)"""
        return forecast

class NumericKPI(KPI):
    """Another abstract class that represents a KPI that is numeric"""

    def score(self, forecast, actual):
        """This method will score the forecast against the actual values (e.g.: RMSE; Accuracy)"""
        assert forecast.index.equals(actual.index), "Forecast and actual must have the same index"
        assert forecast.shape == actual.shape, "Forecast and actual must have the same shape"

        return {
            Metric.RMSE: ((forecast - actual) ** 2).mean() ** 0.5,
            Metric.MAE: (forecast - actual).abs().mean(),
        }

    def interpret(self, forecast):
        """This method will interpret the forecast (e.g.: for regression, output might be scaled; for classification, output might be cutoff at 0.5 etc...)"""
        return forecast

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

    assert not offerings[["Date", "ItemKey", "Price"]].isna().any().any(), "Prices dataframe contains NaN values in Date, ItemKey or Price columns"
    assert not (offerings["Price"] < 0).any(), "Prices dataframe contains negative prices"

    return offerings.groupby(["Date","ItemKey"])["Price"].min()

class TotalShopPrice(NumericKPI):
    """This KPI is the total price of all items in the shop."""
    name: str = "Total Shop Price"
    unit: str = "V-Bucks"
    description: str = "The total price of all items in the shop per day."

    def extract(self, prices, info, days):
        offerings = daily_prices(prices)
        totals = offerings.groupby(level="Date").sum()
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

class Seer:
    """This class will prepare the data / handle splitting and use the predictor to make a forecast."""
