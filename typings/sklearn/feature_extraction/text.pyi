from collections.abc import Iterable
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator

class TfidfVectorizer(BaseEstimator):
    def __init__(
        self,
        *,
        analyzer: Literal["char"],
        ngram_range: tuple[int, int],
        min_df: int,
        max_features: int,
        sublinear_tf: bool,
        dtype: type[np.float32],
    ) -> None: ...
    def transform(self, raw_documents: Iterable[str]) -> csr_matrix[np.float32]: ...
    def get_feature_names_out(self) -> NDArray[np.object_]: ...
