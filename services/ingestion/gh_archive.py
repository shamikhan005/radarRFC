"""Ingest public GH Archive hours into interactions and observed repository metadata."""

import argparse
import gzip
import json
import zlib
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import pandas as pd

from services.ingestion.schemas import InteractionSchema, RepoMetadataSchema


def _read_hour(
    path: Path,
    interactions: dict[tuple[str, str, str], datetime],
    metadata: dict[str, dict[str, Any]],
) -> int:
    """Merge one hour and return the number of malformed candidate events skipped."""
    total_candidate_events = 0
    skipped_malformed = 0
    try:
        with gzip.open(path, "rb") as stream:
            if not stream.peek(1):
                raise ValueError("empty hourly archive")
            for line in stream:
                event = json.loads(line)
                kind = event["type"]
                if kind in ("WatchEvent", "ForkEvent"):
                    total_candidate_events += 1
                    created_at = event.get("created_at")
                    if created_at is None or created_at == "":
                        skipped_malformed += 1
                        continue
                    timestamp = datetime.fromisoformat(created_at)
                    if timestamp.tzinfo is None:
                        raise ValueError("expected a timezone-aware created_at")
                    actor = event.get("actor")
                    repo = event.get("repo")
                    actor_id = actor.get("id") if isinstance(actor, dict) else None
                    name = repo.get("name") if isinstance(repo, dict) else None
                    if actor_id in (None, "") or not isinstance(name, str) or "/" not in name:
                        skipped_malformed += 1
                        continue
                    key = (str(actor_id), name, kind)
                    timestamp = timestamp.astimezone(UTC)
                    if key not in interactions or timestamp < interactions[key]:
                        interactions[key] = timestamp

                if kind == "ForkEvent":
                    repos = [event["payload"].get("forkee")]
                elif kind == "PullRequestEvent":
                    pr = event["payload"].get("pull_request") or {}
                    repos = [(pr.get(side) or {}).get("repo") for side in ("base", "head")]
                else:
                    continue
                for repo in repos:
                    if not repo or not repo.get("full_name"):
                        continue
                    row = metadata.setdefault(
                        repo["full_name"], {"repo_full_name": repo["full_name"]}
                    )
                    for field in ("language", "description"):
                        if field in repo:
                            row[field] = repo[field]
                    if "license" in repo:
                        row["license"] = (repo["license"] or {}).get("spdx_id")
                    if repo.get("stargazers_count") is not None:
                        row["stars_count"] = repo["stargazers_count"]
    except (EOFError, OSError, zlib.error, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Invalid GH Archive file {path.name}: {exc}") from exc
    if total_candidate_events and skipped_malformed / total_candidate_events > 0.05:
        raise RuntimeError(
            f"Malformed event rate exceeds 5% in {path.name}: "
            f"total_candidate_events={total_candidate_events}, "
            f"valid_events={total_candidate_events - skipped_malformed}, "
            f"skipped_malformed={skipped_malformed}"
        )
    return skipped_malformed


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        frame.to_parquet(temp, index=False)
        temp.replace(path)


def fetch_gh_archive_hours(
    start_utc: datetime,
    num_hours: int,
    cache_dir: Path,
    client: httpx.Client | None = None,
    *,
    metadata_path: Path | None = None,
) -> pd.DataFrame:
    """Return deduplicated interactions and save repos.parquet (in cache_dir by default)."""
    if start_utc.utcoffset() is None or num_hours < 1:
        raise ValueError("Supply a timezone-aware start and a positive number of hours")
    start = start_utc.astimezone(UTC)
    if start.minute or start.second or start.microsecond:
        raise ValueError("The start must fall on a UTC hour boundary")

    cache_dir.mkdir(parents=True, exist_ok=True)
    interactions: dict[tuple[str, str, str], datetime] = {}
    metadata: dict[str, dict[str, Any]] = {}
    skipped_malformed = 0
    session = nullcontext(client) if client is not None else httpx.Client(timeout=60)
    with session as http:
        for offset in range(num_hours):
            hour = start + timedelta(hours=offset)
            name = f"{hour:%Y-%m-%d}-{hour.hour}.json.gz"
            cached = cache_dir / name
            if cached.is_file():
                skipped_malformed += _read_hour(cached, interactions, metadata)
                continue
            url = f"https://data.gharchive.org/{name}"
            with TemporaryDirectory(dir=cache_dir) as staging:
                temp = Path(staging) / name
                try:
                    with http.stream("GET", url, follow_redirects=True) as response:
                        response.raise_for_status()
                        with temp.open("wb") as dest:
                            for chunk in response.iter_bytes(chunk_size=256 * 1024):
                                dest.write(chunk)
                except httpx.HTTPError as exc:
                    raise RuntimeError(f"Failed to download {url}: {exc}") from exc
                skipped_malformed += _read_hour(temp, interactions, metadata)
                temp.replace(cached)

    if not interactions:
        raise RuntimeError(
            "No WatchEvent or ForkEvent interactions in the requested GH Archive hours: "
            f"total_candidate_events={skipped_malformed}, valid_events=0, "
            f"skipped_malformed={skipped_malformed}"
        )
    frame = pd.DataFrame.from_records(
        [(*key, timestamp) for key, timestamp in interactions.items()],
        columns=["user_id", "repo_full_name", "event_type", "timestamp"],
    ).sort_values("timestamp", kind="stable", ignore_index=True)
    frame["timestamp"] = frame["timestamp"].astype("datetime64[ns, UTC]")
    InteractionSchema.validate(frame)

    # Some event versions contain only repo identifiers. Only publish measured star counts.
    repos = pd.DataFrame.from_records(
        [row for row in metadata.values() if "stars_count" in row],
        columns=["repo_full_name", "description", "language", "license", "stars_count"],
    )
    if repos.empty:
        repos["stars_count"] = pd.Series(dtype="int64")
    RepoMetadataSchema.validate(repos)
    _write_parquet(repos, metadata_path or cache_dir / "repos.parquet")
    frame.attrs["skipped_malformed"] = skipped_malformed
    return frame


def filter_active_graph(
    df: pd.DataFrame, min_user_interactions: int = 1, min_repo_interactions: int = 1
) -> pd.DataFrame:
    """Peel low-activity users and repos until both row-count minima hold."""
    if min_user_interactions < 1 or min_repo_interactions < 1:
        raise ValueError("Minimum interaction counts must be positive")
    while not df.empty:
        users = df.groupby("user_id")["user_id"].transform("size")
        repos = df.groupby("repo_full_name")["repo_full_name"].transform("size")
        keep = (users >= min_user_interactions) & (repos >= min_repo_interactions)
        if keep.all():
            break
        df = df.loc[keep]
    return df.copy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=datetime.fromisoformat)
    parser.add_argument("--hours", required=True, type=int)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--min-user-interactions", default=1, type=int)
    parser.add_argument("--min-repo-interactions", default=1, type=int)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as staging:
        metadata_path = Path(staging) / "repos.parquet"
        frame = fetch_gh_archive_hours(
            args.start,
            args.hours,
            args.cache_dir or args.out_dir / "cache",
            metadata_path=metadata_path,
        )
        active = filter_active_graph(frame, args.min_user_interactions, args.min_repo_interactions)
        if active.empty:
            raise RuntimeError("No interactions meet the minimum user and repo activity thresholds")
        _write_parquet(active, args.out_dir / "interactions.parquet")
        metadata_path.replace(args.out_dir / "repos.parquet")
    print(
        f"Wrote {len(active)} interactions to {args.out_dir} "
        f"(skipped_malformed={frame.attrs['skipped_malformed']})"
    )


if __name__ == "__main__":
    main()
