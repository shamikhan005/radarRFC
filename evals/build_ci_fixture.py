"""Keep the least restrictive activity core (k >= 4) that fits the CI byte budget."""

from pathlib import Path

import pandas as pd

from services.ingestion.gh_archive import filter_active_graph
from services.ingestion.schemas import InteractionSchema, RepoMetadataSchema


def build_fixture(source: Path, destination: Path) -> None:
    events = pd.read_parquet(source / "interactions.parquet")
    repos = pd.read_parquet(source / "repos.parquet")
    sample = events.sort_values(["timestamp", "user_id", "repo_full_name", "event_type"])
    k = 4
    while True:
        sample = filter_active_graph(sample, min_user_interactions=k, min_repo_interactions=k)
        if sample.empty:
            raise ValueError("No nonempty activity core fits the fixture budget")
        catalog = repos[repos.repo_full_name.isin(sample.repo_full_name)].sort_values(
            "repo_full_name"
        )
        if catalog.empty:
            raise ValueError("No repository metadata matches the sampled events")
        files = {
            "real_gh_sample.parquet": sample.to_parquet(index=False, compression="zstd"),
            "real_repos_sample.parquet": catalog.to_parquet(index=False, compression="zstd"),
        }
        size = sum(map(len, files.values()))
        if size < 300_000:
            break
        k += 1
    InteractionSchema.validate(sample)
    RepoMetadataSchema.validate(catalog)
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (destination / name).write_bytes(content)
    print(f"k={k} events={len(sample)} repos={len(catalog)} bytes={size}")
    print(f"{sample.timestamp.min()} through {sample.timestamp.max()}")


if __name__ == "__main__":
    build_fixture(Path("data/processed"), Path("evals/fixtures"))
