from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, Cloneable

class Pipeline(BaseEstimator):
    def __init__(self, steps: Sequence[tuple[str, Cloneable]]) -> None: ...
    @property
    def named_steps(self) -> Mapping[str, BaseEstimator]: ...
    def fit(self, X: pd.DataFrame | pd.Series[str], y: pd.Series[int]) -> Self: ...
    def predict_proba(
        self, X: pd.DataFrame | pd.Series[str] | list[str]
    ) -> NDArray[np.float64]: ...
