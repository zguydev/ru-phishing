import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

class LogisticRegression(BaseEstimator):
    coef_: NDArray[np.float64]
    def __init__(
        self, *, C: float, max_iter: int, random_state: int, solver: str = ...
    ) -> None: ...
