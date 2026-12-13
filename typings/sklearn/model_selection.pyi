from collections.abc import Iterator

import numpy as np
import pandas as pd
from numpy.typing import NDArray

class StratifiedGroupKFold:
    def __init__(self, n_splits: int, *, shuffle: bool, random_state: int) -> None: ...
    def split(
        self, X: pd.DataFrame, y: pd.Series[int], *, groups: pd.Series[str]
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]: ...
