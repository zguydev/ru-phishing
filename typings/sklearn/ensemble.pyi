from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

class IsolationForest(BaseEstimator):
    def __init__(
        self,
        *,
        n_estimators: int,
        max_samples: int,
        contamination: float | str,
        random_state: int,
        n_jobs: int,
    ) -> None: ...
    def fit(self, X: pd.DataFrame) -> Self: ...
    def score_samples(self, X: pd.DataFrame) -> NDArray[np.float64]: ...

class RandomForestClassifier(BaseEstimator):
    def __init__(
        self,
        *,
        n_estimators: int,
        max_depth: int,
        min_samples_leaf: int,
        max_features: float,
        random_state: int,
        n_jobs: int,
    ) -> None: ...
