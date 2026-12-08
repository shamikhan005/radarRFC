import gzip
import json
from datetime import UTC, datetime

import httpx
import pandas as pd
import pytest
from pandera.errors import SchemaError

from services.ingestion.gh_archive import fetch_gh_archive_hours, filter_active_graph, main
from services.ingestion.schemas import InteractionSchema, RepoMetadataSchema

START = datetime(2026, 12, 7, tzinfo=UTC)


def event(kind, minute, payload=None):
    return {
        "type": kind,
        "created_at": f"2026-12-07T00:{minute:02}:00Z",
        "actor": {"id": 123, "login": "alice"},
        "repo": {"name": "org/source"},
        "payload": payload or {},
    }


def archive(*events):
    return gzip.compress("\n".join(json.dumps(row) for row in events).encode())


def test_cli_keeps_100_interactions_with_one_redacted_repo(tmp_path, capsys):
    valid = [event("WatchEvent", 1) | {"actor": {"id": i}} for i in range(100)]
    redacted = event("ForkEvent", 1) | {"repo": {"id": 17}}
    (tmp_path / "2026-12-07-0.json.gz").write_bytes(archive(redacted, *valid))
    output = tmp_path / "processed"
    main(
        [
            "--start",
            START.isoformat(),
            "--hours",
            "1",
            "--cache-dir",
            str(tmp_path),
            "--out-dir",
            str(output),
        ]
    )
    frame = pd.read_parquet(output / "interactions.parquet")
    assert len(frame) == 100
    assert set(frame.user_id) == {str(i) for i in range(100)}
    summary = capsys.readouterr().out
    assert "100 interactions" in summary
    assert "skipped_malformed=1" in summary


def test_drop_rate_is_per_hour_and_only_counts_candidate_events(tmp_path):
    valid = event("WatchEvent", 0)
    redacted = valid | {"repo": {"id": 17}}
    (tmp_path / "2026-12-07-0.json.gz").write_bytes(archive(*[valid] * 100))
    body = archive(*[event("PushEvent", 0)] * 100, *[valid] * 18, redacted)
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
        ) as client,
        pytest.raises(RuntimeError) as error,
    ):
        fetch_gh_archive_hours(START, 2, tmp_path, client)
    message = str(error.value)
    for detail in (
        "2026-12-07-1.json.gz",
        "total_candidate_events=19",
        "valid_events=18",
        "skipped_malformed=1",
    ):
        assert detail in message
    assert not (tmp_path / "2026-12-07-1.json.gz").exists()


@pytest.mark.parametrize(
    "fields",
    [
        {"actor": {}},
        {"actor": None},
        {"repo": None},
        {"repo": {"name": ""}},
        {"repo": {"name": "redacted"}},
        {"created_at": None},
    ],
)
def test_exactly_five_percent_malformed_is_allowed_before_dedup(tmp_path, fields):
    valid = event("ForkEvent", 1)
    body = archive(valid | fields, *[valid] * 19)
    (tmp_path / "2026-12-07-0.json.gz").write_bytes(body)
    result = fetch_gh_archive_hours(START, 1, tmp_path)
    assert len(result) == 1


@pytest.mark.parametrize(
    "body,reason",
    [
        (gzip.compress(b"{"), "Invalid GH Archive file"),
        (archive(event("WatchEvent", 1) | {"created_at": "2026-12-07T00:00:00"}), "timezone-aware"),
        (
            archive(event("PushEvent", 0)),
            "total_candidate_events=0, valid_events=0, skipped_malformed=0",
        ),
    ],
)
def test_invalid_json_naive_time_and_zero_valid_window_still_raise(tmp_path, body, reason):
    (tmp_path / "2026-12-07-0.json.gz").write_bytes(body)
    with pytest.raises(RuntimeError, match=reason):
        fetch_gh_archive_hours(START, 1, tmp_path)


def test_fetch_deduplicates_validates_metadata_and_reuses_hourly_cache(tmp_path):
    source = {
        "full_name": "org/source",
        "description": "main",
        "stargazers_count": 11,
        "language": "Rust",
        "license": {"spdx_id": "MIT"},
    }
    fork = {"full_name": "alice/fork", "description": None, "language": None, "stargazers_count": 0}
    hours = [
        archive(
            event("ForkEvent", 4, {"forkee": fork}), event("WatchEvent", 3), event("PushEvent", 1)
        ),
        archive(
            event("WatchEvent", 2),
            event(
                "PullRequestEvent",
                5,
                {"pull_request": {"base": {"repo": source}, "head": {"repo": None}}},
            ),
        ),
    ]
    paths = []

    def serve(request):
        paths.append(str(request.url))
        return httpx.Response(200, content=hours[len(paths) - 1])

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        first = fetch_gh_archive_hours(START, 2, tmp_path, client)
        second = fetch_gh_archive_hours(START, 2, tmp_path, client)
    pd.testing.assert_frame_equal(first, second)
    assert paths == [f"https://data.gharchive.org/2026-12-07-{h}.json.gz" for h in (0, 1)]
    assert set(first.user_id) == {"123"}
    assert set(first.repo_full_name) == {"org/source"}
    assert first.set_index("event_type").timestamp.to_dict() == {
        "WatchEvent": pd.Timestamp("2026-12-07T00:02Z"),
        "ForkEvent": pd.Timestamp("2026-12-07T00:04Z"),
    }
    repos = pd.read_parquet(tmp_path / "repos.parquet").set_index("repo_full_name")
    assert set(repos.index) == {"org/source", "alice/fork"}
    assert repos.loc["org/source"].to_dict() == {
        "description": "main",
        "language": "Rust",
        "license": "MIT",
        "stars_count": 11,
    }
    assert repos.loc["alice/fork", "stars_count"] == 0

    output = tmp_path / "processed"
    main(
        [
            "--start",
            START.isoformat(),
            "--hours",
            "2",
            "--cache-dir",
            str(tmp_path),
            "--out-dir",
            str(output),
        ]
    )
    pd.testing.assert_frame_equal(pd.read_parquet(output / "interactions.parquet"), first)
    assert len(pd.read_parquet(output / "repos.parquet")) == 2


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("user_id", None),
        ("user_id", ""),
        ("repo_full_name", "no-slash"),
        ("event_type", "PushEvent"),
        ("timestamp", pd.Timestamp("2026-12-07")),
        ("timestamp", pd.Timestamp("2026-12-07T00:00:00+05:30")),
    ],
)
def test_interaction_schema_rejects_invalid_rows(column, value):
    row = {
        "user_id": "1",
        "repo_full_name": "org/r",
        "event_type": "WatchEvent",
        "timestamp": pd.Timestamp(START),
    }
    row[column] = value
    with pytest.raises(SchemaError):
        InteractionSchema.validate(pd.DataFrame([row]))


def test_schema_accepts_utc_timestamps_at_microsecond_precision():
    frame = pd.DataFrame(
        {
            "user_id": ["1"],
            "repo_full_name": ["org/r"],
            "event_type": ["WatchEvent"],
            "timestamp": pd.Series([START], dtype="datetime64[us, UTC]"),
        }
    )
    InteractionSchema.validate(frame)


def test_partial_fork_metadata_preserves_unknown_fields(tmp_path):
    body = archive(
        event("ForkEvent", 1, {"forkee": {"full_name": "alice/r", "stargazers_count": 3}})
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    ) as client:
        fetch_gh_archive_hours(START, 1, tmp_path, client)
    repos = pd.read_parquet(tmp_path / "repos.parquet")
    assert repos["stars_count"].tolist() == [3]
    assert repos[["language", "description", "license"]].isna().all().all()


@pytest.mark.parametrize("stars,repeat", [(-1, 1), (0, 2)])
def test_metadata_schema_rejects_invalid_rows(stars, repeat):
    row = {
        "repo_full_name": "org/r",
        "description": None,
        "language": None,
        "license": None,
        "stars_count": stars,
    }
    with pytest.raises(SchemaError):
        RepoMetadataSchema.validate(pd.DataFrame([row] * repeat))


@pytest.mark.parametrize(
    "status,body,match,cacheable",
    [
        (503, b"", "503", False),
        (200, b"", "empty", False),
        (200, archive(event("PushEvent", 1)), "interactions", True),
        (200, archive(event("WatchEvent", 1))[:-5], "2026-12-07-0", False),
    ],
)
def test_unavailable_empty_or_incomplete_archive_raises(tmp_path, status, body, match, cacheable):
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(status, content=body))
        ) as client,
        pytest.raises(RuntimeError, match=match),
    ):
        fetch_gh_archive_hours(START, 1, tmp_path, client)
    assert (tmp_path / "2026-12-07-0.json.gz").exists() == cacheable


def test_filter_prunes_until_both_activity_thresholds_hold():
    frame = pd.DataFrame(
        [("a", "x"), ("a", "y"), ("b", "x"), ("b", "y"), ("c", "x"), ("c", "z")],
        columns=["user_id", "repo_full_name"],
    )
    result = filter_active_graph(frame, min_user_interactions=2, min_repo_interactions=2)
    pd.testing.assert_frame_equal(result, frame.iloc[:4])
    assert len(frame) == 6
