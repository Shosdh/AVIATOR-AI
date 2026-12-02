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
