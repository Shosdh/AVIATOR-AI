"""Descriptive statistics and cautious diagnostics for multiplier histories."""
from __future__ import annotations
import math
from typing import Iterable
import numpy as np
import pandas as pd

def clean_multipliers(values: Iterable[float]) -> np.ndarray:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    x = x[x >= 1.0]
    if not len(x):
        raise ValueError("At least one finite multiplier >= 1.0 is required.")
    return x

def distribution_summary(values: Iterable[float]) -> dict:
    x = clean_multipliers(values)
    return {
        "count": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
        "std": float(x.std(ddof=1)) if len(x)>1 else 0.0,
        "minimum": float(x.min()), "maximum": float(x.max()),
        "q25": float(np.quantile(x,.25)), "q75": float(np.quantile(x,.75)),
        "q90": float(np.quantile(x,.90)), "q95": float(np.quantile(x,.95)),
        "p_ge_2x": float(np.mean(x>=2)), "p_ge_5x": float(np.mean(x>=5)),
        "p_ge_10x": float(np.mean(x>=10)),
    }

def lag_autocorrelations(values: Iterable[float], max_lag: int=10) -> pd.DataFrame:
    x=clean_multipliers(values); rows=[]
    for lag in range(1,min(max_lag,len(x)-1)+1):
        a,b=x[:-lag],x[lag:]
        corr=float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else 0.0
        rows.append({"lag":lag,"correlation":corr})
    return pd.DataFrame(rows,columns=["lag","correlation"])

def runs_test(values: Iterable[float], threshold: float=2.0) -> dict:
    labels=clean_multipliers(values)>=threshold
    n1=int(labels.sum()); n0=len(labels)-n1
    if n0==0 or n1==0 or len(labels)<2:
        return {"runs":None,"z_score":None,"p_value_approx":None,"note":"Both threshold classes are required."}
    runs=1+int(np.count_nonzero(labels[1:]!=labels[:-1])); n=n0+n1
    expected=1+2*n0*n1/n
    variance=2*n0*n1*(2*n0*n1-n)/(n*n*(n-1))
    if variance<=0: return {"runs":runs,"z_score":None,"p_value_approx":None,"note":"Insufficient variation."}
    z=(runs-expected)/math.sqrt(variance)
    return {"runs":runs,"z_score":float(z),"p_value_approx":float(math.erfc(abs(z)/math.sqrt(2))),"note":"Exploratory only; repeated tests inflate false positives."}

def monte_carlo_resample(values: Iterable[float], simulations:int=10000, horizon:int=10, seed:int=7) -> dict:
    x=clean_multipliers(values)
    if simulations<100 or horizon<1: raise ValueError("simulations >=100 and horizon >=1 required")
    draws=np.random.default_rng(seed).choice(x,size=(simulations,horizon),replace=True)
    maxima=draws.max(axis=1)
    return {"simulations":simulations,"horizon":horizon,"max_median":float(np.median(maxima)),
            "max_q90":float(np.quantile(maxima,.9)),
            "any_ge_2x":float(np.mean((draws>=2).any(axis=1))),
            "warning":"Historical bootstrap resampling, not a forecast of independent future rounds."}

def chronological_model_test(values: Iterable[float], threshold:float=2.0, min_rows:int=100) -> dict:
    """Compare lag-based logistic regression with prevalence baseline on final 30%."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score,brier_score_loss,roc_auc_score
    x=clean_multipliers(values)
    if len(x)<min_rows: return {"available":False,"reason":f"Need {min_rows} valid rounds; got {len(x)}."}
    frame=pd.DataFrame({"target":(x>=threshold).astype(int)})
    for lag in range(1,6): frame[f"lag_{lag}"]=pd.Series(x).shift(lag)
    frame=frame.dropna().reset_index(drop=True); split=int(len(frame)*.7)
    train,test=frame.iloc[:split],frame.iloc[split:]
    if len(test)<10 or train.target.nunique()<2:
        return {"available":False,"reason":"Insufficient class variation for chronological testing."}
    model=LogisticRegression(max_iter=1000).fit(train.drop(columns="target"),train.target)
    p=model.predict_proba(test.drop(columns="target"))[:,1]
    baseline=np.full(len(test),float(train.target.mean()))
    return {"available":True,"train_rows":len(train),"test_rows":len(test),
      "accuracy":float(accuracy_score(test.target,p>=.5)),
      "baseline_accuracy":float(accuracy_score(test.target,baseline>=.5)),
      "brier":float(brier_score_loss(test.target,p)),
      "baseline_brier":float(brier_score_loss(test.target,baseline)),
      "roc_auc":float(roc_auc_score(test.target,p)) if test.target.nunique()==2 else None,
      "note":"One holdout is preliminary; validate on later unseen data. Not a betting signal."}


def wilson_interval(values: Iterable[float], threshold: float=2.0, z: float=1.959963984540054) -> dict:
    """Wilson score interval for an observed threshold-hit rate (iid approximation)."""
    x=clean_multipliers(values)
    if threshold<=0 or z<=0:
        raise ValueError("threshold and z must be positive")
    n=len(x); hits=int(np.count_nonzero(x>=threshold)); p=hits/n
    denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    margin=(z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/denom
    return {"threshold":float(threshold),"hits":hits,"count":n,"rate":float(p),
            "lower":float(max(0.0,center-margin)),"upper":float(min(1.0,center+margin)),
            "note":"Approximate Wilson interval; assumes independent, identically distributed rounds."}


def walk_forward_model_test(values: Iterable[float], threshold: float=2.0,
                            min_rows: int=150, folds: int=5) -> dict:
    """Expanding-window evaluation; every test fold occurs after its training data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, brier_score_loss
    from sklearn.model_selection import TimeSeriesSplit

    x=clean_multipliers(values)
    if folds<2:
        raise ValueError("folds must be >= 2")
    if len(x)<min_rows:
        return {"available":False,"reason":f"Need {min_rows} valid rounds; got {len(x)}."}
    frame=pd.DataFrame({"target":(x>=threshold).astype(int)})
    for lag in range(1,6):
        frame[f"lag_{lag}"]=pd.Series(x).shift(lag)
    frame=frame.dropna().reset_index(drop=True)
    splitter=TimeSeriesSplit(n_splits=folds)
    scores=[]
    for fold,(train_idx,test_idx) in enumerate(splitter.split(frame),start=1):
        train,test=frame.iloc[train_idx],frame.iloc[test_idx]
        if train.target.nunique()<2:
            continue
        features=[f"lag_{i}" for i in range(1,6)]
        model=LogisticRegression(max_iter=1000).fit(train[features],train.target)
        probabilities=model.predict_proba(test[features])[:,1]
        baseline=np.full(len(test),float(train.target.mean()))
        scores.append({
            "fold":fold,"train_rows":len(train),"test_rows":len(test),
            "accuracy":float(accuracy_score(test.target,probabilities>=.5)),
            "baseline_accuracy":float(accuracy_score(test.target,baseline>=.5)),
            "brier":float(brier_score_loss(test.target,probabilities)),
            "baseline_brier":float(brier_score_loss(test.target,baseline)),
        })
    if not scores:
        return {"available":False,"reason":"No fold had both classes in its training data."}
    return {
        "available":True,"folds_evaluated":len(scores),"fold_results":scores,
        "mean_accuracy":float(np.mean([v["accuracy"] for v in scores])),
        "mean_baseline_accuracy":float(np.mean([v["baseline_accuracy"] for v in scores])),
        "mean_brier":float(np.mean([v["brier"] for v in scores])),
        "mean_baseline_brier":float(np.mean([v["baseline_brier"] for v in scores])),
        "note":"Expanding-window historical evaluation only. Better scores do not guarantee future performance or a betting edge."
    }
