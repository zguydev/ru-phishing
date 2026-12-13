from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

def average_precision_score(
    y_true: pd.Series[int] | NDArray[np.int64],
    y_score: NDArray[np.float64],
    *,
    sample_weight: NDArray[np.int64] | None = ...,
) -> float: ...
def precision_recall_curve(
    y_true: pd.Series[int], y_score: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def confusion_matrix(
    y_true: pd.Series[int], y_pred: NDArray[np.bool_], *, labels: Sequence[int]
) -> NDArray[np.int64]: ...
def roc_auc_score(y_true: pd.Series[int], y_score: NDArray[np.float64]) -> float: ...
def precision_score(
    y_true: pd.Series[int], y_pred: NDArray[np.bool_], *, zero_division: int
) -> float: ...
def recall_score(
    y_true: pd.Series[int], y_pred: NDArray[np.bool_], *, zero_division: int
) -> float: ...
def f1_score(
    y_true: pd.Series[int], y_pred: NDArray[np.bool_], *, zero_division: int
) -> float: ...
