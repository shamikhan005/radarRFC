import pandas as pd


def temporal_train_val_test_split(
    df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split at whole timestamps, reserving at least one timestamp per window."""
    if not (train_frac > 0 and val_frac > 0 and train_frac + val_frac < 1):
        raise ValueError("Train, validation and test fractions must all be positive")
    timestamps = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    if timestamps.isna().any():
        raise ValueError("Missing timestamp in interaction data")
    ordered = df.assign(timestamp=timestamps).sort_values("timestamp", kind="stable")
    times = ordered["timestamp"]
    unique = pd.Index(times.drop_duplicates())
    if len(unique) < 3:
        raise ValueError("Three nonempty windows require at least three distinct timestamps")

    # A tie at a target row belongs to the later window. Clamp only to keep windows nonempty.
    val_index = int(unique.get_loc(times.iloc[int(len(df) * train_frac)]))
    val_index = min(max(1, val_index), len(unique) - 2)
    test_index = int(unique.get_loc(times.iloc[int(len(df) * (train_frac + val_frac))]))
    test_index = min(max(val_index + 1, test_index), len(unique) - 1)
    val_start, test_start = unique[val_index], unique[test_index]
    train = ordered.loc[times < val_start]
    val = ordered.loc[(times >= val_start) & (times < test_start)]
    test = ordered.loc[times >= test_start]
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()
    return train, val, test
