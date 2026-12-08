import pandas as pd

try:
    import pandera.pandas as pa
except ModuleNotFoundError as exc:  # Pandera < 0.24 exposes this API at the package root.
    if exc.name != "pandera.pandas":
        raise
    import pandera as pa  # type: ignore[no-redef]


InteractionSchema = pa.DataFrameSchema(
    {
        "user_id": pa.Column(str, pa.Check.str_matches(r".*\S")),
        "repo_full_name": pa.Column(str, pa.Check.str_matches(r"^[^/\s]+/[^/\s]+$")),
        "event_type": pa.Column(str, pa.Check.isin(["WatchEvent", "ForkEvent"])),
        "timestamp": pa.Column(
            checks=pa.Check(
                lambda column: (
                    isinstance(column.dtype, pd.DatetimeTZDtype) and str(column.dtype.tz) == "UTC"
                ),
                name="utc_datetime",
            )
        ),
    },
    name="InteractionSchema",
)

RepoMetadataSchema = pa.DataFrameSchema(
    {
        "repo_full_name": pa.Column(str, pa.Check.str_matches(r".*\S"), unique=True),
        "description": pa.Column(str, nullable=True),
        "language": pa.Column(str, nullable=True),
        "license": pa.Column(str, nullable=True),
        "stars_count": pa.Column(int, pa.Check.ge(0)),
    },
    name="RepoMetadataSchema",
)
