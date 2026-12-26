"""Tests for proteomics_toolkit.cross_matrix."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from proteomics_toolkit.cross_matrix import (
    cross_matrix_correlation,
    marker_set_enrichment,
    match_samples_across_matrices,
)


def _paired(n_subjects=40, n_features=300, n_shared=60, noise=0.3, seed=0):
    """Two matrices; the first ``n_shared`` features carry the same between-subject signal."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(n_shared, n_subjects))
    a, b = rng.normal(size=(2, n_features, n_subjects))
    a[:n_shared] = signal + noise * a[:n_shared]
    b[:n_shared] = 5 + 3 * (signal + noise * b[:n_shared])  # another scale: must not matter
    index = [f"F{i:03d}" for i in range(n_features)]
    columns = [f"S{i:02d}" for i in range(n_subjects)]
    return pd.DataFrame(a, index, columns), pd.DataFrame(b, index, columns)


def test_matching_accepts_correct_labels():
    a, b = _paired()
    assert match_samples_across_matrices(a, b, n_markers=30)["matched"].all()


def test_matching_finds_a_swap_and_names_the_partner():
    a, b = _paired()
    b = b.rename(columns={"S03": "S07", "S07": "S03"})
    res = match_samples_across_matrices(a, b, n_markers=30)
    assert set(res.index[~res["matched"]]) == {"S03", "S07"}
    assert res.loc["S03", "best_b_for_a"] == "S07"


def test_matching_is_not_misled_by_a_donor_close_to_average():
    """Seen in real data: a true pair was flagged because its fingerprint was weak, not wrong."""
    a, b = _paired()
    for x in (a, b):
        middle = x.drop(columns="S05").mean(axis=1)
        x["S05"] = middle + 0.2 * (x["S05"] - middle)
    res = match_samples_across_matrices(a, b, n_markers=30)
    assert res.loc["S05", "best_b_for_a"] == res.loc["S05", "best_a_for_b"] == "S05"


def test_matching_does_not_match_noise():
    """Markers come from the other half, so unrelated matrices must not look matched."""
    rng = np.random.default_rng(1)
    names = [f"S{i}" for i in range(40)]
    a, b = (pd.DataFrame(rng.normal(size=(2000, 40)), columns=names) for _ in range(2))
    assert match_samples_across_matrices(a, b)["matched"].mean() < 0.25


def test_matching_refuses_duplicates_and_tiny_input():
    a, b = _paired()
    with pytest.raises(ValueError, match="duplicate feature"):
        match_samples_across_matrices(pd.concat([a, a]), b)
    with pytest.raises(ValueError, match="at least 10"):
        match_samples_across_matrices(a.iloc[:, :5], b)


@pytest.mark.parametrize("method,reference", [("spearman", stats.spearmanr), ("pearson", stats.pearsonr)])
def test_correlation_matches_scipy(method, reference):
    a, b = _paired()
    res = cross_matrix_correlation(a, b[b.columns[::-1]], method=method, n_permutations=0)  # order must not matter
    for f in ("F000", "F150"):
        r, p = reference(a.loc[f], b.loc[f])
        assert res.loc[f, "r"] == pytest.approx(r, abs=1e-10)
        assert res.loc[f, "P.Value"] == pytest.approx(p, rel=1e-6)


def test_correlation_removes_a_shared_covariate():
    rng = np.random.default_rng(2)
    names = [f"S{i}" for i in range(80)]
    age = rng.normal(size=80)
    a, b = (pd.DataFrame(2 * age + rng.normal(size=(200, 80)), columns=names) for _ in range(2))
    cov = pd.DataFrame({"age": age, "sex": rng.choice(["F", "M"], 80)}, index=names)
    assert cross_matrix_correlation(a, b, n_permutations=0)["r"].median() > 0.6
    adjusted = cross_matrix_correlation(a, b, covariates=cov, method="pearson", n_permutations=0)
    assert abs(adjusted["r"].median()) < 0.05
    assert (adjusted["P.Value"] < 0.05).mean() == pytest.approx(0.05, abs=0.05)


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_correlation_removes_a_strong_skewed_covariate(method):
    """Regressing ranks instead of values left a median r of 0.2 to 0.4 here."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        names = [f"S{i}" for i in range(80)]
        age = rng.exponential(size=80)
        a, b = (pd.DataFrame(2 * age + rng.normal(size=(500, 80)), columns=names) for _ in range(2))
        res = cross_matrix_correlation(a, b, pd.Series(age, index=names), method=method, n_permutations=0)
        assert abs(res["r"].median()) < 0.03
        assert (res["P.Value"] < 0.05).mean() < 0.1


def test_adjusted_spearman_handles_constant_rows_and_keeps_shared_signal():
    a, b = _paired()
    cov = pd.DataFrame({"age": np.random.default_rng(4).normal(60, 8, 40)}, index=a.columns)
    a.loc["F000"] = b.loc["F000"] = 23.3  # rounding error in the residuals must not be ranked
    res = cross_matrix_correlation(a, b, covariates=cov, n_permutations=0)
    assert np.isnan(res.loc["F000", "r"])
    assert res.loc[[f"F{i:03d}" for i in range(1, 60)], "r"].min() > 0.6


def test_missing_values_are_reported(caplog):
    a, b = _paired()
    a.iloc[:5, 0] = np.nan
    with caplog.at_level("WARNING"):
        assert len(cross_matrix_correlation(a, b, n_permutations=0)) == len(a) - 5
    assert "Dropping 5 of 300" in caplog.text
    a["S03"] = np.nan
    for function in (cross_matrix_correlation, match_samples_across_matrices):
        with pytest.raises(ValueError, match="S03"):
            function(a, b)
    with pytest.raises(ValueError, match="no feature names"):
        cross_matrix_correlation(a, b.rename(index=lambda f: f"other_{f}"))


def test_correlation_permutation_null():
    a, b = _paired(n_shared=250)
    assert cross_matrix_correlation(a, b, n_permutations=99).attrs["median_r_p_value"] == 0.01
    a, b = _paired(n_shared=0)
    assert cross_matrix_correlation(a, b, n_permutations=99).attrs["median_r_p_value"] > 0.01


def test_correlation_constant_feature_is_nan_and_not_counted():
    a, b = _paired()
    a.loc["F000"] = 1.0
    res = cross_matrix_correlation(a, b, n_permutations=5)
    assert np.isnan(res.loc["F000", "r"]) and np.isnan(res.loc["F000", "adj.P.Val"])
    assert res["r"].notna().sum() == len(a) - 1


def test_correlation_refuses_incomplete_covariates():
    a, b = _paired()
    with pytest.raises(ValueError, match="no row"):
        cross_matrix_correlation(a, b, covariates=pd.DataFrame({"age": [1.0]}, index=["S00"]))


def test_marker_sets_direction_and_background():
    rng = np.random.default_rng(3)
    values = pd.Series(rng.normal(size=500), index=[f"G{i}" for i in range(500)])
    values.iloc[:10] += 3
    res = marker_set_enrichment(
        values,
        {"up": [f"G{i}" for i in range(10)] + ["ABSENT"], "none": [f"G{i}" for i in range(100, 130)], "tiny": ["G1"]},
    ).set_index("marker_set")
    assert res.loc["up", "n_measured"] == 10 and res.loc["up", "n_defined"] == 11
    assert res.loc["up", "auc"] > 0.9 and res.loc["up", "adj.P.Val"] < 0.001
    assert res.loc["none", "P.Value"] > 0.01
    assert np.isnan(res.loc["tiny", "P.Value"])


def test_marker_sets_refuse_duplicate_names():
    with pytest.raises(ValueError, match="duplicate"):
        marker_set_enrichment(pd.Series([1.0, 2.0], index=["A", "A"]), {"s": ["A"]})
