"""Small, dataset-independent helpers shared by the notebooks.

Functions take plain pandas objects (a DataFrame or Series with a DatetimeIndex) and column names, so they work for
any turbine or dataset.
"""

import numpy as np
import pandas as pd


def daily_mean(series: pd.Series, min_rows: int = 1) -> pd.Series:
    """Mean per calendar day of a series with a DatetimeIndex, keeping days with at least `min_rows` values."""
    s = series.dropna()
    by_day = s.groupby(s.index.normalize())
    return by_day.mean()[by_day.size() >= min_rows]


def normalise(data: pd.DataFrame, signal: str, inputs: list, min_rows_per_day: int = 18):
    """Remove the operating-condition effect from `signal` and return its daily mean.

    Fits signal ~ inputs + intercept by ordinary least squares on the rows of `data` where the signal and all inputs
    are present, takes the residual (measured − predicted) and averages it per calendar day, keeping days with at
    least `min_rows_per_day` rows (18 = 3 h of 10-minute data).

    `data` must have a DatetimeIndex and should already be restricted to the rows the fit should describe (e.g.
    operating rows with power >= 10% of rated).

    Returns (daily residual Series, coefficients array: one per input in order, then the intercept).
    """
    d = data[list(inputs) + [signal]].dropna()
    X = np.column_stack([d[inputs], np.ones(len(d))])
    coef, *_ = np.linalg.lstsq(X, d[signal].to_numpy(), rcond=None)
    resid = d[signal] - X @ coef
    return daily_mean(resid, min_rows_per_day), coef
