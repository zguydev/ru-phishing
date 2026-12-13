from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray

class Pool:
    def __init__(self, data: pd.DataFrame, *, cat_features: list[str]) -> None: ...

class CatBoostClassifier:
    def __init__(
        self,
        *,
        depth: int,
        learning_rate: float,
        iterations: int,
        l2_leaf_reg: float,
        cat_features: list[str],
        random_seed: int,
        thread_count: int,
        allow_writing_files: bool,
        verbose: bool,
    ) -> None: ...
    def fit(self, X: pd.DataFrame, y: pd.Series[int]) -> Self: ...
    def predict_proba(self, X: pd.DataFrame) -> NDArray[np.float64]: ...
    def get_feature_importance(
        self, data: Pool, *, type: Literal["ShapValues"], thread_count: int
    ) -> NDArray[np.float64]: ...
    def get_params(self, deep: bool = ...) -> dict[str, object]: ...
