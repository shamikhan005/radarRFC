"""A shared linear UCB policy over the ranker's serving features."""

from typing import Self, TypedDict

import numpy as np


class BanditState(TypedDict):
    feature_dim: int
    alpha: float
    A: list[list[float]]
    b: list[float]
    update_count: int


class LinUCBBandit:
    def __init__(self, feature_dim: int = 10, alpha: float = 0.25):
        if feature_dim < 1 or not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Expected positive feature_dim and finite, nonnegative alpha")
        self.feature_dim = feature_dim
        self.alpha = alpha
        self.A = np.eye(feature_dim)
        self.b = np.zeros(feature_dim)
        self.update_count = 0

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.feature_dim or not np.isfinite(X).all():
            raise ValueError(f"Expected finite candidate rows of width {self.feature_dim}")
        # Solve for theta and all uncertainty terms with a single factorization.
        solution = np.linalg.solve(self.A, np.column_stack((self.b, X.T)))
        variance = np.einsum("ij,ji->i", X, solution[:, 1:])
        return X @ solution[:, 0] + self.alpha * np.sqrt(np.maximum(variance, 0))

    def update(self, x: np.ndarray, reward: float) -> None:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.feature_dim,) or not np.isfinite(x).all():
            raise ValueError(f"Expected a finite vector of length {self.feature_dim}")
        if not -1.0 <= reward <= 1.0:
            raise ValueError("reward must be in [-1, 1]")
        self.A += np.outer(x, x)
        self.b += reward * x
        self.update_count += 1

    def to_state(self) -> BanditState:
        return {
            "feature_dim": self.feature_dim,
            "alpha": self.alpha,
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "update_count": self.update_count,
        }

    @classmethod
    def from_state(cls, state: BanditState) -> Self:
        policy = cls(state["feature_dim"], state["alpha"])
        matrix = np.array(state["A"], dtype=float)
        vector = np.array(state["b"], dtype=float)
        if (
            matrix.shape != policy.A.shape
            or vector.shape != policy.b.shape
            or not np.isfinite(matrix).all()
            or not np.isfinite(vector).all()
            or state["update_count"] < 0
        ):
            raise ValueError("Invalid persisted LinUCB state")
        policy.A, policy.b = matrix, vector
        policy.update_count = state["update_count"]
        return policy
