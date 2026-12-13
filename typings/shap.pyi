import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

class LinearExplainer:
    expected_value: float
    def __init__(
        self, model: LogisticRegression, masker: NDArray[np.float32]
    ) -> None: ...
    def shap_values(self, X: csr_matrix[np.float32]) -> NDArray[np.float64]: ...
