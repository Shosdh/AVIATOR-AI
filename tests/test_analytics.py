import pytest
from aviator_ai.analytics import clean_multipliers,distribution_summary,runs_test,monte_carlo_resample

def test_clean_and_summary():
    x=clean_multipliers([1.2,float("nan"),.8,2.0])
    assert x.tolist()==[1.2,2.0]
    assert distribution_summary(x)["count"]==2

def test_invalid_only_raises():
    with pytest.raises(ValueError): clean_multipliers([.2,float("nan")])

def test_runs_single_class():
    assert runs_test([1.1,1.2,1.3])["z_score"] is None

def test_resampling_reproducible():
    assert monte_carlo_resample([1.1,2,3],1000,seed=4)==monte_carlo_resample([1.1,2,3],1000,seed=4)

def test_wilson_interval_contains_observed_rate():
    from aviator_ai.analytics import wilson_interval
    result=wilson_interval([1.2,2.1,1.4,3.0],2.0)
    assert result["hits"]==2
    assert result["lower"] <= result["rate"] <= result["upper"]

def test_wilson_all_zero_and_all_one_are_finite():
    from aviator_ai.analytics import wilson_interval
    low=wilson_interval([1.1,1.2],2.0)
    high=wilson_interval([2.1,3.0],2.0)
    assert 0 <= low["lower"] <= low["upper"] <= 1
    assert 0 <= high["lower"] <= high["upper"] <= 1

def test_manual_parser_accepts_x_suffix_and_newlines():
    from aviator_ai.data import parse_values
    assert parse_values("1.2x\n2.5X, 3.0").tolist()==[1.2,2.5,3.0]

def test_csv_multiplier_header_is_case_and_space_insensitive():
    from io import StringIO
    from aviator_ai.data import load_csv
    result=load_csv(StringIO(" Multiplier ,round\n1.2,1\n2.4,2\n"))
    assert result.multiplier.tolist()==[1.2,2.4]

def test_csv_accepts_x_suffix_and_preserves_source_rows():
    from io import StringIO
    from aviator_ai.data import load_csv
    result=load_csv(StringIO("multiplier\n1.2x\n0.8x\n2.5X\n"))
    assert result.multiplier.tolist()==[1.2,2.5]
    assert result.source_row.tolist()==[2,4]

def test_csv_sorts_valid_timestamps_chronologically():
    from io import StringIO
    from aviator_ai.data import load_csv
    result=load_csv(StringIO("timestamp,multiplier\n2026-01-02T00:00:00Z,2.0\n2026-01-01T00:00:00Z,1.5\n"))
    assert result.multiplier.tolist()==[1.5,2.0]
    assert result.timestamp.is_monotonic_increasing

def test_csv_without_valid_multipliers_has_clear_error():
    from io import StringIO
    from aviator_ai.data import load_csv
    with pytest.raises(ValueError,match="no valid multipliers"):
        load_csv(StringIO("multiplier\n0.5\ninvalid\n"))

def test_walk_forward_validation_is_chronological_and_reproducible():
    from aviator_ai.analytics import walk_forward_model_test
    rng=__import__("numpy").random.default_rng(42)
    values=1.0+rng.lognormal(mean=0.1,sigma=0.8,size=600)
    result=walk_forward_model_test(values,threshold=2.0,min_rows=150,folds=4)
    assert result["available"]
    assert result["folds_evaluated"]>=1
    assert all(row["train_rows"] < 600 for row in result["fold_results"])
    assert 0 <= result["mean_brier"] <= 1

def test_walk_forward_returns_clear_message_for_short_history():
    from aviator_ai.analytics import walk_forward_model_test
    result=walk_forward_model_test([1.1,2.2,1.3],min_rows=150)
    assert result["available"] is False
