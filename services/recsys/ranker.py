"""Hybrid retrieval followed by a temporally trained LambdaRank model."""

import json
import shutil
from itertools import chain
from pathlib import Path
from uuid import uuid4

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from services.recsys.baselines import PopularityRecommender
from services.recsys.features import FEATURE_NAMES, FeatureBuilder
from shared.schemas import CandidateItem, FeatureAttribution, RecommendRequest


class TwoStageRecommender:
    def __init__(self, retrieval_k: int = 100, seed: int = 42, stage2_pool_size: int = 150):
        if retrieval_k <= 0:
            raise ValueError("retrieval_k must be positive")
        if stage2_pool_size < retrieval_k:
            raise ValueError("stage2_pool_size must accommodate all co-occurrence candidates")
        self.retrieval_k = retrieval_k
        self.stage2_pool_size = stage2_pool_size
        self.seed = seed
        self.offline_metrics: dict[str, float] = {}
        self.split_cutoffs: dict[str, str] = {}
        self.model_version: str
        self.history: dict[str, set[str]] = {}
        self.popularity = PopularityRecommender()

    def retrieve(self, user_id: str) -> list[str]:
        """Return an RRF-ordered pool with guaranteed co-occurrence coverage."""
        seen = self.history.get(user_id, set())
        base_seen = self.popularity.history.get(user_id, set())
        # Validation groups exclude the full training history while retrieving from base.
        extra_seen = len(seen - base_seen)
        auxiliary_k = min(60, self.retrieval_k)
        cooccurrence = [
            repo
            for repo in self.features.cooccurrence.recommend(user_id, self.retrieval_k + extra_seen)
            if repo not in seen
        ][: self.retrieval_k]
        popular = [
            repo
            for repo in self.popularity.recommend(user_id, auxiliary_k + extra_seen)
            if repo not in seen
        ][:auxiliary_k]
        tower = [repo for repo, _ in self.features.tower.retrieve_top_k(user_id, auxiliary_k, seen)]
        scores: dict[str, float] = {}
        for source in (cooccurrence, popular, tower):
            for rank, repo in enumerate(source, start=1):
                scores[repo] = scores.get(repo, 0.0) + 1 / (60 + rank)
        ordered = sorted(scores, key=lambda repo: (-scores[repo], repo))
        selected = set(cooccurrence)
        for repo in ordered:
            if len(selected) == self.stage2_pool_size:
                break
            selected.add(repo)
        return [repo for repo in ordered if repo in selected]

    def _groups(
        self, window: pd.DataFrame, training: bool
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        matrices = []
        labels: list[int] = []
        sizes = []
        rng = np.random.default_rng(self.seed)
        cold = self.popularity.popularity[: self.retrieval_k]
        for user, truth in window.groupby("user_id")["repo_full_name"].agg(set).items():
            candidates = self.retrieve(user) if user in self.history else cold
            positives = [r for r in candidates if r in truth]
            negatives = [r for r in candidates if r not in truth]
            if not positives or not negatives:
                continue  # No pairwise preference to learn or validate in this query.
            if training and len(negatives) > 20:
                negatives = rng.choice(negatives, 20, replace=False).tolist()
            # Preserve retrieval order for fair validation of tied ranker predictions.
            selected = set(positives + negatives)
            group = [r for r in candidates if r in selected]
            matrices.append(self.features.transform(user, group))
            labels.extend(int(r in truth) for r in group)
            sizes.append(len(group))
        if not sizes:
            raise ValueError("No retrieved positive/negative ranking groups in the temporal window")
        return np.vstack(matrices), np.asarray(labels), sizes

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, repos: pd.DataFrame) -> None:
        train = train.assign(
            timestamp=pd.to_datetime(train.timestamp, utc=True, format="mixed")
        ).sort_values("timestamp", kind="stable")
        val = val.assign(timestamp=pd.to_datetime(val.timestamp, utc=True, format="mixed"))
        if (
            train.empty
            or val.empty
            or train.timestamp.hasnans
            or val.timestamp.hasnans
            or train.timestamp.max() >= val.timestamp.min()
        ):
            raise ValueError(
                "Training must strictly precede nonempty validation at whole timestamps"
            )
        times = train.timestamp.drop_duplicates()
        if len(times) < 2:
            raise ValueError("Two distinct training timestamps required for ranking")
        cutoff = max(times.iloc[1], train.timestamp.iloc[int(0.75 * len(train))])
        base, rank = train[train.timestamp < cutoff], train[train.timestamp >= cutoff]
        self.features = FeatureBuilder.fit(base, repos, base.timestamp.max(), self.seed)
        self.popularity.fit(base)
        self.history = self.popularity.history
        x, y, groups = self._groups(rank, training=True)
        self.history = train.groupby("user_id")["repo_full_name"].agg(set).to_dict()
        vx, vy, vgroups = self._groups(val, training=False)
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=80,
            learning_rate=0.07,
            num_leaves=15,
            min_child_samples=8,
            random_state=self.seed,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            verbosity=-1,
        )
        ranker.fit(
            x,
            y,
            group=groups,
            eval_X=vx,
            eval_y=vy,
            eval_group=[vgroups],
            eval_at=[10],
            feature_name=list(FEATURE_NAMES),
            callbacks=[lgb.early_stopping(6, verbose=False)],
        )
        self.booster = ranker.booster_
        # Freeze the learned ranker, then rebuild its serving inputs through train_end.
        self.features = FeatureBuilder.fit(train, repos, train.timestamp.max(), self.seed)
        self.popularity.fit(train)
        self.history = self.popularity.history
        self.model_version = uuid4().hex
        self.offline_metrics = {}
        self.split_cutoffs = {
            "train_start": base.timestamp.min().isoformat(),
            "train_base_end": base.timestamp.max().isoformat(),
            "train_rank_start": cutoff.isoformat(),
            "train_end": train.timestamp.max().isoformat(),
            "val_start": val.timestamp.min().isoformat(),
            "val_end": val.timestamp.max().isoformat(),
        }

    def rank_with_attributions(
        self, user_id: str, candidates: list[str], query_text: str | None = None, top_k: int = 10
    ) -> list[tuple[str, float, list[FeatureAttribution]]]:
        seen = self.history.get(user_id, set())
        candidates = list(dict.fromkeys(repo for repo in candidates if repo not in seen))
        if not candidates or top_k <= 0:
            return []
        x = self.features.transform(user_id, candidates, query_text)
        ranked, _ = self._rank_features(candidates, x, top_k)
        return ranked

    def _rank_features(
        self,
        candidates: list[str],
        x: np.ndarray,
        top_k: int,
        *,
        prompt_bonus: np.ndarray | None = None,
    ) -> tuple[list[tuple[str, float, list[FeatureAttribution]]], np.ndarray]:
        if not candidates:
            return [], x
        scores = np.asarray(self.booster.predict(x, raw_score=True, num_threads=1))
        if prompt_bonus is not None:
            scores = scores + prompt_bonus
        order = np.argsort(-scores, kind="stable")[:top_k]
        contributions = np.asarray(self.booster.predict(x[order], pred_contrib=True, num_threads=1))
        result = []
        for i, row in zip(order, contributions, strict=True):
            # The final column is LightGBM's expected value (bias).
            attrs = [
                FeatureAttribution(feature=FEATURE_NAMES[j], contribution=float(row[j]))
                for j in np.argsort(-abs(row[:-1]), kind="stable")[:5]
            ]
            if prompt_bonus is not None and prompt_bonus[i] > 0:
                attrs.append(
                    FeatureAttribution(
                        feature="prompt_relevance_boost", contribution=float(prompt_bonus[i])
                    )
                )
            result.append((candidates[i], float(scores[i]), attrs))
        return result, x[order]

    def rank_candidates_for_request(
        self, request: RecommendRequest
    ) -> tuple[list[CandidateItem], np.ndarray]:
        profile = request.repo_profile
        catalog = self.features.catalog.reindex(
            columns=["language", "license_name", "description", "stars_count"]
        )
        eligible = set(catalog.index)
        if profile.python_version.strip():
            python_repos = set(catalog.index[catalog.language == "Python"])
            if len(python_repos) >= request.top_k:
                eligible = python_repos
        seen = self.history.get(request.user_id, set())
        eligible.difference_update(seen)
        allowed = {name.strip().casefold() for name in profile.allowed_licenses if name.strip()}
        licenses = catalog.license_name.fillna("").str.strip().str.casefold()
        licensed = eligible.intersection(catalog.index[licenses.isin(allowed)])
        if len(licensed) >= request.top_k:
            eligible = licensed
        else:
            # Prefer unknown licenses to known mismatches when relaxing the license filter.
            with_unknown = licensed.union(eligible.intersection(catalog.index[licenses == ""]))
            if len(with_unknown) >= request.top_k:
                eligible = with_unknown

        starred = eligible.intersection(catalog.index[catalog.stars_count >= 5])
        if len(starred) >= request.top_k:
            eligible = starred

        pool = [repo for repo in self.retrieve(request.user_id) if repo in eligible]
        prompt = request.prompt.strip()
        if prompt:
            matches = self.features.retrieve_by_query(prompt, allowed_repos=eligible)
            pool = list(dict.fromkeys(chain(pool, (repo for repo, _ in matches))))
        # A narrow filter can exclude every collaborative hit. Fill from eligible
        # popularity ranks first, then catalog-only repos which have no interactions.
        if len(pool) < request.top_k:
            selected = set(pool)
            for repo in chain(self.popularity.popularity, catalog.index):
                if repo in eligible and repo not in selected:
                    pool.append(repo)
                    selected.add(repo)
                    if len(pool) == request.top_k:
                        break
        metadata = catalog.loc[pool].fillna("").to_dict("index")
        query_text = f"{prompt} {' '.join(profile.dependencies)}".strip()
        x = self.features.transform(request.user_id, pool, query_text)
        prompt_bonus = None
        if prompt:
            similarity = np.clip(x[:, FEATURE_NAMES.index("text_tfidf_sim")], 0.0, 1.0)
            stars_log = x[:, FEATURE_NAMES.index("metadata_stars_log")]
            prompt_bonus = 2.0 * similarity + np.where(similarity > 0, 0.05 * stars_log, 0.0)
        ranked, vectors = self._rank_features(pool, x, len(pool), prompt_bonus=prompt_bonus)
        items = [
            CandidateItem(
                repo_full_name=repo,
                package_name=repo.rsplit("/", 1)[-1],
                license=metadata[repo]["license_name"] or None,
                description=metadata[repo]["description"],
                source_url=f"https://github.com/{repo}",
                recsys_score=score,
                final_score=score,
                attributions=attrs,
            )
            for repo, score, attrs in ranked
        ]
        return items, vectors

    def save(self, artifact_dir: Path) -> Path:
        """Publish immutable files with a single atomic manifest replacement."""
        version = uuid4().hex
        generation = artifact_dir / version
        generation.mkdir(parents=True)
        pending = artifact_dir / f".{version}.json"
        try:
            self.features.save(generation)
            self.booster.save_model(str(generation / "ranker.txt"))
            joblib.dump((self.history, self.popularity), generation / "retrieval.joblib")
            manifest = {
                "model_version": self.model_version,
                "generation": version,
                "retrieval_k": self.retrieval_k,
                "stage2_pool_size": self.stage2_pool_size,
                "seed": self.seed,
                "feature_names": list(FEATURE_NAMES),
                "split_cutoffs": self.split_cutoffs,
                "offline_metrics": self.offline_metrics,
            }
            # The tracking run can reopen this exact generation after later publications.
            (generation / "manifest.json").write_text(
                json.dumps({**manifest, "generation": "."}, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            pending.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(artifact_dir / "manifest.json")
        except BaseException:
            pending.unlink(missing_ok=True)
            shutil.rmtree(generation)
            raise
        return generation

    @classmethod
    def load(cls, artifact_dir: Path) -> "TwoStageRecommender":
        manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["feature_names"] != list(FEATURE_NAMES):
            raise ValueError("Incompatible feature schema in manifest")
        generation = artifact_dir / manifest["generation"]
        model = cls(
            manifest["retrieval_k"],
            manifest["seed"],
            manifest.get("stage2_pool_size", max(150, manifest["retrieval_k"])),
        )
        model.features = FeatureBuilder.load(generation)
        model.booster = lgb.Booster(model_file=str(generation / "ranker.txt"))
        model.history, model.popularity = joblib.load(generation / "retrieval.joblib")
        model.offline_metrics = manifest["offline_metrics"]
        model.model_version = manifest["model_version"]
        model.split_cutoffs = manifest["split_cutoffs"]
        return model
