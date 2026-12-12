from pathlib import Path
from unittest.mock import Mock, call

import pandas as pd
import pytest

from evals import recsys_uncertainty
from services.recsys.metrics import paired_bootstrap
from services.recsys.splits import temporal_train_val_test_split
from services.recsys.train import BASELINES, FULL, evaluation_truth


def test_paired_bootstrap_reproducible_by_user_id():
    scores = {"b": 1.0, "a": 0.0}
    baseline = {"a": 0.25, "b": 0.25}
    result = paired_bootstrap(scores, baseline, n_resamples=10)
    assert result == paired_bootstrap({"a": 0.0, "b": 1.0}, baseline, n_resamples=10, seed=42)
    # The ten draws have one -0.25, six 0.25 and three 0.75 means.
    # Four are at least 0.25 from the observed mean in either direction.
    assert result == pytest.approx((0.25, -0.1375, 0.75, 5 / 11))


def test_paired_bootstrap_identical_scores_include_ties():
    assert paired_bootstrap({"a": 1.0, "b": 0.0}, {"b": 0.0, "a": 1.0}) == (0, 0, 0, 1)


def test_paired_bootstrap_separated_scores_and_reversal():
    scores = {"a": 0.625, "b": 0.75, "c": 1.0}
    baseline = {"c": 0.25, "b": 0.125, "a": 0.0}
    result = paired_bootstrap(scores, baseline)
    assert 0 < result.ci_low < result.delta < result.ci_high
    assert result.p_value == 1 / 1001
    assert paired_bootstrap(baseline, scores) == pytest.approx(
        (-result.delta, -result.ci_high, -result.ci_low, result.p_value)
    )


def test_paired_bootstrap_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="same nonempty"):
        paired_bootstrap({"a": 0.0}, {"b": 0.0})
    with pytest.raises(ValueError, match="same nonempty"):
        paired_bootstrap({}, {})
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap({"a": float("nan")}, {"a": 1.0})
    with pytest.raises(ValueError, match="positive"):
        paired_bootstrap({"a": 0.0}, {"a": 1.0}, n_resamples=0)


def test_uncertainty_cli_pairs_only_test_users_and_refits_each_seed(monkeypatch, capsys):
    fixtures = Path("evals/fixtures")
    events = fixtures / "real_gh_sample.parquet"
    repos = fixtures / "real_repos_sample.parquet"
    train, val, test = temporal_train_val_test_split(pd.read_parquet(events))
    truth = evaluation_truth(test)
    users = set(truth) | set(val.user_id)
    misses = {u: [] for u in users}
    hits = {u: sorted(truth.get(u, set())) for u in users}
    models = [Mock() for _ in range(3)]
    factory = Mock(side_effect=models)
    rankings = Mock(
        side_effect=[
            {FULL: hits, **{b.__name__: misses for b in BASELINES}},
            {FULL: misses},
            {FULL: misses},
        ]
    )
    monkeypatch.setattr(recsys_uncertainty, "TwoStageRecommender", factory)
    monkeypatch.setattr(recsys_uncertainty, "evaluation_rankings", rankings)
    recsys_uncertainty.main(["--interactions", str(events), "--repos", str(repos)])

    assert factory.call_args_list == [call(seed=42), call(seed=43), call(seed=44)]
    for model in models:
        model.fit.assert_called_once()
        fitted, validated, metadata = model.fit.call_args.args
        pd.testing.assert_frame_equal(fitted, train)
        pd.testing.assert_frame_equal(validated, val)
        pd.testing.assert_frame_equal(metadata, pd.read_parquet(repos))
    output = capsys.readouterr().out
    assert f"{len(truth)} test users" in output
    for baseline in BASELINES:
        assert output.count(baseline.__name__) == 2
    assert output.count("95% CI") == 4
    assert output.count("Test NDCG@10 | delta +1.000000") == 2
    assert "Test NDCG@10 | 1.000000, 0.000000, 0.000000 | 0.333333 ± 0.577350" in output


def test_uncertainty_cli_requires_real_data(tmp_path):
    missing = str(tmp_path / "missing.parquet")
    with pytest.raises(FileNotFoundError):
        recsys_uncertainty.main(["--interactions", missing, "--repos", missing])
