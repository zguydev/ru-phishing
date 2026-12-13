from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

class _TextExplanation:
    local_pred: NDArray[np.float64]
    score: float
    def as_list(self, label: int, *, positions: bool) -> list[tuple[str, float]]: ...

class LimeTextExplainer:
    def __init__(
        self,
        *,
        split_expression: str,
        bow: bool,
        mask_string: str,
        random_state: int,
        feature_selection: str,
    ) -> None: ...
    def explain_instance(
        self,
        text_instance: str,
        classifier_fn: Callable[[list[str]], NDArray[np.float64]],
        *,
        labels: Sequence[int],
        num_samples: int,
    ) -> _TextExplanation: ...
