from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

class DummyClassifier(BaseEstimator):
    def __init__(self, *, strategy: str) -> None: ...
    def fit(self, X: pd.DataFrame, y: pd.Series[int]) -> Self: ...
    def predict_proba(self, X: pd.DataFrame) -> NDArray[np.float64]: ...
