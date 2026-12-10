"""One fitted feature transform for training, evaluation and online ranking."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from services.recsys.baselines import ItemCooccurrenceRecommender
from services.recsys.two_tower import TwoTowerModel

FEATURE_NAMES = (
    "two_tower_score",
    "cooccurrence_score",
    "repo_popularity_log",
    "repo_recent_velocity",
    "repo_fork_ratio",
    "repo_recency_hours",
    "user_activity_log",
    "metadata_stars_log",
    "has_permissive_license",
    "text_tfidf_sim",
)
LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}


@dataclass
class FeatureBuilder:
    train_end_ts: pd.Timestamp
    tower: TwoTowerModel
    cooccurrence: ItemCooccurrenceRecommender
    repo_stats: np.ndarray
    user_activity: dict[str, float]
    catalog: pd.DataFrame
    vectorizer: TfidfVectorizer
    item_text: sparse.csr_matrix
    history_text: sparse.csr_matrix

    def __post_init__(self) -> None:
        # Keep tower row IDs stable and index catalog-only repos with the fitted vocabulary.
        # On loading older artifacts, item_text contains just the tower rows.
        tower_names = self.tower.repo_names
        extra = self.catalog.index.difference(tower_names)
        self.catalog = self.catalog.loc[[*tower_names, *extra]]
        if "stars_count" not in self.catalog:
            self.catalog["stars_count"] = 0
        if len(extra) and self.item_text.shape[0] == len(tower_names):
            self.item_text = sparse.vstack(
                (self.item_text, self.vectorizer.transform(self.catalog.loc[extra, "text"])),
                format="csr",
            )

    @classmethod
    def fit(
        cls,
        interactions: pd.DataFrame,
        repos: pd.DataFrame,
        train_end_ts: pd.Timestamp,
        seed: int = 42,
    ) -> "FeatureBuilder":
        end = pd.to_datetime(train_end_ts, utc=True)
        times = pd.to_datetime(interactions.timestamp, utc=True, format="mixed")
        if times.isna().any():
            raise ValueError("Missing interaction timestamp")
        train = interactions.assign(timestamp=times).loc[times <= end]
        tower = TwoTowerModel()
        tower.fit(train, seed=seed)
        cooc = ItemCooccurrenceRecommender()
        cooc.fit(train)
        recent_start = end - (end - train.timestamp.min()) / 4
        grouped = train.assign(
            recent=train.timestamp >= recent_start, fork=train.event_type == "ForkEvent"
        ).groupby("repo_full_name")
        counts = grouped.size()
        stats = pd.DataFrame(
            {
                "popularity": np.log1p(counts),
                "velocity": grouped.recent.mean(),
                "fork": grouped.fork.mean(),
                "recency": (end - grouped.timestamp.max()).dt.total_seconds() / 3600,
            }
        )
        # An undated file is supplied as a single catalog snapshot. If observation
        # times are available, take each repo's last snapshot at or before the cutoff.
        if "timestamp" in repos:
            observed = pd.to_datetime(repos.timestamp, utc=True, format="mixed")
            repos = (
                repos.assign(timestamp=observed)
                .loc[observed <= end]
                .sort_values("timestamp", kind="stable")
                .drop_duplicates("repo_full_name", keep="last")
            )
        meta = repos.set_index("repo_full_name", verify_integrity=True).reindex(
            columns=["description", "language", "stars_count", "license"]
        )
        meta = meta.reindex(meta.index.union(tower.repo_names))
        catalog = pd.DataFrame(index=meta.index)
        catalog["text"] = (
            meta.index + " " + meta.description.fillna("") + " " + meta.language.fillna("")
        )
        catalog["stars_count"] = meta.stars_count.fillna(0)
        catalog["stars"] = np.log1p(catalog.stars_count)
        catalog["license"] = meta.license.isin(LICENSES).astype(float)
        catalog["license_name"] = meta.license.fillna("")
        catalog["description"] = meta.description.fillna("")
        catalog["language"] = meta.language.fillna("")
        docs = catalog.text.to_dict()
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
        item_text = vectorizer.fit_transform([docs[r] for r in tower.repo_names])
        history_text = vectorizer.transform(
            [" ".join(docs[r] for r in sorted(cooc.history[u])) for u in tower.users]
        )
        stats = stats.join(catalog[["stars", "license"]]).loc[tower.repo_names]
        return cls(
            end,
            tower,
            cooc,
            stats.to_numpy(dtype=np.float32),
            np.log1p(train.groupby("user_id").size()).to_dict(),
            catalog,
            vectorizer,
            item_text,
            history_text,
        )

    def retrieve_by_query(
        self, query_text: str, k: int = 80, allowed_repos: set[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return positive cosine matches, breaking ties by repository name."""
        if k <= 0 or not query_text.strip():
            return []
        query = self.vectorizer.transform([query_text])
        matches = (self.item_text @ query.T).tocoo()
        names = self.catalog.index.take(matches.row)
        hits = [
            (name, float(score))
            for name, score in zip(names, matches.data, strict=True)
            if score > 0 and (allowed_repos is None or name in allowed_repos)
        ]
        hits.sort(key=lambda hit: (-hit[1], hit[0]))
        return hits[:k]

    def transform(
        self, user_id: str, candidates: list[str], query_text: str | None = None
    ) -> np.ndarray:
        features = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float32)
        if not candidates:
            return features
        scores = self.cooccurrence.scores(user_id)
        features[:, 0] = self.tower.score_candidates(user_id, candidates)
        features[:, 1] = [scores.get(repo, 0) for repo in candidates]
        features[:, 6] = self.user_activity.get(user_id, 0)
        ids = np.array([self.tower.repos.get(r, -1) for r in candidates])
        known = ids >= 0
        stats = self.repo_stats[ids[known]]
        features[known, 2:6] = stats[:, :4]
        features[known, 7:9] = stats[:, 4:6]
        profile = None
        if query_text:
            profile = self.vectorizer.transform([query_text])
        elif user_id in self.tower.users:
            profile = self.history_text[self.tower.users[user_id]]
        if profile is not None and known.any():
            features[known, 9] = (self.item_text[ids[known]] @ profile.T).toarray().ravel()
        if not known.all():
            names = [candidates[i] for i in np.flatnonzero(~known)]
            extra = self.catalog.reindex(names)
            features[~known, 7:9] = extra[["stars", "license"]].fillna(0)
            if profile is not None:
                docs = extra.text.fillna(pd.Series(names, index=names))
                features[~known, 9] = (
                    (self.vectorizer.transform(docs) @ profile.T).toarray().ravel()
                )
        return features

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.tower.save(directory / "tower.pt")
        joblib.dump(
            {k: v for k, v in vars(self).items() if k != "tower"}, directory / "features.joblib"
        )

    @classmethod
    def load(cls, directory: Path) -> "FeatureBuilder":
        return cls(
            tower=TwoTowerModel.load(directory / "tower.pt"),
            **joblib.load(directory / "features.joblib"),
        )
