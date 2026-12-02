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
