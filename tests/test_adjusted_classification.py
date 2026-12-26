"""Tests for run_covariate_adjusted_classification."""

import numpy as np
import pandas as pd
import pytest

from proteomics_toolkit.classification import run_covariate_adjusted_classification


def _data(seed, n=60, p=200, age_gap=0.0, age_effect=0.0, group_effect=0.0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    age = rng.normal(size=n) + age_gap * y
    X = rng.normal(size=(n, p)) + age_effect * age[:, None]
    X[:, :10] += group_effect * y[:, None]
    names = [f"S{i}" for i in range(n)]
    features = pd.DataFrame(X, index=names, columns=[f"F{i}" for i in range(p)])
    return features, pd.Series(np.where(y, "pos", "neg"), index=names), pd.DataFrame({"age": age}, index=names)


def test_noise_averages_one_half():
    """No label flip: over null data sets the AUC centers on 0.5 instead of above it."""
    aucs = [
        run_covariate_adjusted_classification(*_data(s)[:2], n_repeats=1, n_permutations=0)["auc"] for s in range(30)
    ]
    assert np.mean(aucs) == pytest.approx(0.5, abs=0.04)
    assert min(aucs) < 0.45


def test_real_signal_is_found():
    features, labels, cov = _data(0, group_effect=1.2)
    res = run_covariate_adjusted_classification(
        features, labels, cov, n_top_features=10, n_repeats=2, n_permutations=39
    )
    assert res["auc"] > 0.85
    assert res["p_value"] == 1 / 40
    assert set(res["selection_frequency"].index[:5]) <= {f"F{i}" for i in range(10)}
    assert res["predictions"][labels == "pos"].mean() > res["predictions"][labels == "neg"].mean()


def test_covariate_effect_is_not_credited_to_features():
    features, labels, cov = _data(1, n=100, age_gap=1.5, age_effect=1.0)
    assert run_covariate_adjusted_classification(features, labels, n_repeats=2, n_permutations=0)["auc"] > 0.75
    res = run_covariate_adjusted_classification(features, labels, cov, n_repeats=2, n_permutations=39)
    assert res["covariate_auc"] > 0.75
    assert res["auc"] < 0.65
    assert res["p_value"] > 0.05


def test_reproducible_and_drops_missing_covariates():
    features, labels, cov = _data(2)
    cov.iloc[0, 0] = np.nan
    runs = [
        run_covariate_adjusted_classification(features, labels, cov, n_repeats=1, n_permutations=5) for _ in range(2)
    ]
    assert runs[0]["n_samples"] == 59
    assert runs[0]["auc"] == runs[1]["auc"]
    np.testing.assert_array_equal(runs[0]["null_aucs"], runs[1]["null_aucs"])


def test_numeric_covariate_is_not_split_into_levels():
    """A Series or object column of ages became one category per age, with an AUC near 0.5."""
    features, labels, cov = _data(4, n=80, age_gap=1.0, age_effect=0.5, group_effect=1.5)
    options = {"n_top_features": 10, "n_repeats": 1, "n_permutations": 0}
    expected = run_covariate_adjusted_classification(features, labels, cov, **options)
    assert expected["auc"] > 0.85
    for same in (cov["age"], cov.astype(object)):
        res = run_covariate_adjusted_classification(features, labels, same, **options)
        assert (res["auc"], res["covariate_auc"]) == (expected["auc"], expected["covariate_auc"])


def test_categories_and_numbers_stored_as_text():
    features, labels, cov = _data(5)
    cov["sex"] = np.tile(["F", "M"], 30)
    cov["batch"] = np.tile(["1", "2", "3"], 20)
    options = {"n_repeats": 1, "n_permutations": 0}
    coded = cov.assign(sex=cov["sex"].eq("M") * 1.0, b2=cov["batch"].eq("2") * 1.0, b3=cov["batch"].eq("3") * 1.0)
    text = run_covariate_adjusted_classification(features, labels, cov, **options)
    dummies = run_covariate_adjusted_classification(features, labels, coded.drop(columns="batch"), **options)
    assert text["auc"] == pytest.approx(dummies["auc"])
    with pytest.raises(ValueError, match="stored as text"):
        run_covariate_adjusted_classification(features, labels, cov[["age"]].astype(str), **options)


def test_refuses_wrong_groups():
    features, labels, _ = _data(3)
    with pytest.raises(ValueError, match="exactly two"):
        run_covariate_adjusted_classification(features, pd.Series("a", index=labels.index))
