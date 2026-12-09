"""CPU two-tower retrieval with Bayesian personalized ranking on observed users."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


class TwoTowerModel(nn.Module):
    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.users: dict[str, int] = {}
        self.repos: dict[str, int] = {}
        self.repo_names: list[str] = []

    def _initialize(self) -> None:
        dim = self.embedding_dim
        self.user_embedding = nn.Embedding(len(self.users), dim)
        self.repo_embedding = nn.Embedding(len(self.repos), dim)
        self.user_projection = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.repo_projection = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(
        self, users: torch.Tensor, repos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            F.normalize(self.user_projection(self.user_embedding(users)), dim=-1),
            F.normalize(self.repo_projection(self.repo_embedding(repos)), dim=-1),
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        epochs: int = 4,
        batch_size: int = 512,
        lr: float = 0.005,
        seed: int = 42,
    ) -> list[float]:
        if train_df.empty or train_df[["user_id", "repo_full_name"]].isna().any().any():
            raise ValueError("Two-tower training requires nonempty user and repository identifiers")
        if epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("epochs, batch_size and lr must be positive")
        u, user_names = pd.factorize(train_df.user_id, sort=True)
        r, repo_names = pd.factorize(train_df.repo_full_name, sort=True)
        self.repo_names = repo_names.tolist()
        self.repos = {name: i for i, name in enumerate(self.repo_names)}
        self.users = {name: i for i, name in enumerate(user_names)}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self._initialize()
        rng = np.random.default_rng(seed)
        # Map uniform ranks in each user's complement to unseen training-catalog IDs.
        # Subtracting each positive's ordinal gives the ranks at which to skip it.
        catalog = len(self.repos)
        edges = np.unique(u * catalog + r)
        owners, positives = np.divmod(edges, catalog)
        counts = np.bincount(owners, minlength=len(self.users))
        starts = np.cumsum(counts) - counts
        stride = catalog + 1
        skips = owners * stride + positives - (np.arange(len(edges)) - starts[owners])
        eligible = np.flatnonzero(counts[u] < catalog)
        if not len(eligible):
            raise ValueError("BPR needs at least one user with an unseen training repository")
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()
        losses = []
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            for _ in range(epochs):
                order = rng.permutation(eligible)
                total = 0.0
                for start in range(0, len(order), batch_size):
                    batch = order[start : start + batch_size]
                    users = u[batch]
                    ranks = rng.integers(catalog - counts[users])
                    shifts = (
                        np.searchsorted(skips, users * stride + ranks, side="right") - starts[users]
                    )
                    user, pos = self(torch.from_numpy(users), torch.from_numpy(r[batch]))
                    neg = F.normalize(
                        self.repo_projection(self.repo_embedding(torch.from_numpy(ranks + shifts))),
                        dim=-1,
                    )
                    loss = F.softplus(-((pos - neg) * user).sum(dim=1)).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(batch)
                losses.append(total / len(order))
            self._cache_vectors()
        finally:
            torch.set_num_threads(previous_threads)
        return losses

    @torch.no_grad()
    def _cache_vectors(self) -> None:
        self.eval()
        self.user_vectors = F.normalize(self.user_projection(self.user_embedding.weight)).numpy()
        self.repo_vectors = F.normalize(self.repo_projection(self.repo_embedding.weight)).numpy()

    def score_candidates(self, user_id: str, repo_ids: list[str]) -> np.ndarray:
        scores = np.zeros(len(repo_ids), dtype=np.float32)
        if user_id in self.users and repo_ids:
            ids = np.array([self.repos.get(repo, -1) for repo in repo_ids])
            valid = ids >= 0
            scores[valid] = np.einsum(
                "ij,j->i", self.repo_vectors[ids[valid]], self.user_vectors[self.users[user_id]]
            )
        return scores

    def retrieve_top_k(self, user_id: str, k: int, exclude: set[str]) -> list[tuple[str, float]]:
        if k <= 0 or user_id not in self.users:
            return []
        scores = np.einsum("ij,j->i", self.repo_vectors, self.user_vectors[self.users[user_id]])
        for repo in exclude:
            if repo in self.repos:
                scores[self.repos[repo]] = -np.inf
        # Keep all ties at the boundary before the stable catalog-order tie break.
        threshold = np.partition(scores, -min(k, len(scores)))[-min(k, len(scores))]
        ids = np.flatnonzero((scores >= threshold) & np.isfinite(scores))
        ids = ids[np.argsort(-scores[ids], kind="stable")[:k]]
        return [(self.repo_names[i], float(scores[i])) for i in ids]

    def save(self, path: Path) -> None:
        torch.save(
            {
                "users": list(self.users),
                "repos": self.repo_names,
                "embedding_dim": self.embedding_dim,
                "weights": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "TwoTowerModel":
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(state["embedding_dim"])
        model.repo_names = state["repos"]
        model.users = {name: i for i, name in enumerate(state["users"])}
        model.repos = {name: i for i, name in enumerate(model.repo_names)}
        with torch.random.fork_rng(devices=[]):
            model._initialize()
        model.load_state_dict(state["weights"])
        model._cache_vectors()
        return model
