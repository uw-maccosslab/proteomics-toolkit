"""
Compare two sample matrices measured on the same subjects.

For designs where each subject gave two biofluids or fractions that were acquired and
processed separately - plasma and CSF extracellular vesicles from the same donor, for
example. Absolute abundances from two such runs are not on one scale, so these functions
work on what is comparable across them: how subjects rank within each matrix.

Provides:
    - ``match_samples_across_matrices``: do the two samples labeled as one subject come
      from one person? Checked from the data, with held-out marker selection.
    - ``cross_matrix_correlation``: per-feature correlation across subjects, optionally
      with covariates removed, and a subject-permutation null.
    - ``marker_set_enrichment``: competitive rank test of marker sets against all other
      measured features.
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ._covariates import covariate_columns

logger = logging.getLogger(__name__)


def _aligned(matrix_a: pd.DataFrame, matrix_b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict two features x subjects frames to their shared, complete features and shared subjects.

    Logs how many shared features are dropped for a missing value, and raises if none is left.
    """
    for name, m in (("matrix_a", matrix_a), ("matrix_b", matrix_b)):
        if not m.index.is_unique:
            raise ValueError(f"{name} has duplicate feature names; collapse them before comparing matrices.")
        if not m.columns.is_unique:
            raise ValueError(f"{name} has duplicate subjects; keep one sample per subject.")
    subjects = [s for s in matrix_a.columns if s in set(matrix_b.columns)]
    features = matrix_a.index.intersection(matrix_b.index, sort=False)
    a = matrix_a.loc[features, subjects].astype(float)
    b = matrix_b.loc[features, subjects].astype(float)
    if not len(features):
        raise ValueError("The matrices share no feature names.")
    finite = np.isfinite(a.to_numpy()) & np.isfinite(b.to_numpy())
    keep = finite.all(axis=1)
    if not keep.any():
        empty = [s for s, any_value in zip(subjects, finite.any(axis=0)) if not any_value]
        hint = f" Subjects with no usable value: {empty[:5]}." if empty else ""
        raise ValueError(f"None of the {len(features)} shared features is measured in every subject.{hint}")
    if not keep.all():
        logger.warning(
            "Dropping %d of %d shared features with a missing value in at least one subject",
            int((~keep).sum()),
            len(features),
        )
    return a.loc[keep], b.loc[keep]


def _standardize_rows(x: np.ndarray) -> np.ndarray:
    """Center rows and scale them to unit length; a constant row becomes zeros."""
    x = x - x.mean(axis=1, keepdims=True)
    norm = np.sqrt((x**2).sum(axis=1, keepdims=True))
    # Relative to the row's size, so a row that is constant up to rounding is not blown up to unit length.
    floor = 1e-10
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > floor)


def _covariate_basis(covariates: pd.DataFrame | pd.Series | None, subjects: list) -> np.ndarray:
    """Orthonormal basis of intercept + covariates (categorical ones dummy-coded)."""
    n = len(subjects)
    if covariates is None:
        return np.full((n, 1), 1.0 / np.sqrt(n))
    if isinstance(covariates, pd.Series):
        covariates = covariates.to_frame()
    missing = [s for s in subjects if s not in covariates.index]
    if missing:
        raise ValueError(f"covariates has no row for {len(missing)} subject(s), e.g. {missing[:3]}")
    cov = covariates.loc[subjects]
    if cov.isna().any().any():
        raise ValueError("covariates has missing values; drop those subjects or fill them first.")
    design = covariate_columns(cov, n)
    design = np.column_stack([np.ones(n), design - design.mean(axis=0)])
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    return u[:, s > s[0] * 1e-10]


def _rank_residuals(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Rank each row after removing the covariates from its values.

    In this order because an effect that is linear in the values is not linear in their
    ranks: regressing the ranks would leave part of it behind in every feature.
    """
    if basis.shape[1] == 1:  # intercept only: nothing to remove
        return stats.rankdata(x, axis=1)
    residuals = x - (x @ basis) @ basis.T
    # Rounded relative to the row, so that rounding error does not order tied values or a constant row.
    scale = np.abs(x).max(axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    return stats.rankdata(np.round(residuals / scale, 10), axis=1)


def match_samples_across_matrices(
    matrix_a: pd.DataFrame,
    matrix_b: pd.DataFrame,
    n_markers: int = 100,
    n_repeats: int = 20,
    random_state: int = 0,
) -> pd.DataFrame:
    """Check that samples labeled as one subject in two matrices come from one person.

    Some features differ between people in a way both fluids share (coding variants,
    protein quantitative trait loci), so they act as a fingerprint. Subjects are split in
    half; the ``n_markers`` features most correlated between the matrices are chosen on
    one half and used to score every pairing in the other half, so a pair never helps
    choose the features that judge it. A mislabeled sample scores higher against someone
    else than against its own label.

    Only features measured in every subject of both matrices are used; the number dropped is
    logged. If a peptide that a variant removes is stored as missing, fill it with a low value
    first, or the most telling features are lost.

    Args:
        matrix_a: Features x subjects, log scale. Peptide level works best, because a
            coding variant removes a peptide outright.
        matrix_b: Same, for the second fluid. Subject IDs must match ``matrix_a``'s.
        n_markers: Fingerprint features chosen in each split.
        n_repeats: Random half splits, averaged.
        random_state: Seed for the splits.

    Returns:
        DataFrame indexed by subject: ``self_score`` (correlation of its two fingerprint
        profiles), ``best_b_for_a`` / ``best_b_score``, ``best_a_for_b`` / ``best_a_score``,
        and ``matched``: False only when the subject loses in BOTH directions, since one
        direction alone can fail by chance for a donor without distinctive variants.
    """
    a, b = _aligned(matrix_a, matrix_b)
    n = a.shape[1]
    if n < 10:
        raise ValueError(f"Need at least 10 subjects present in both matrices; got {n}.")
    if len(a) < 2:
        raise ValueError("The matrices share fewer than 2 complete features.")
    xa, xb = a.to_numpy(), b.to_numpy()
    za = _standardize_rows(xa) * np.sqrt(n - 1)
    zb = _standardize_rows(xb) * np.sqrt(n - 1)
    k = min(n_markers, len(a))

    rng = np.random.default_rng(random_state)
    total, count = np.zeros((n, n)), np.zeros((n, n))
    for _ in range(n_repeats):
        order = rng.permutation(n)
        halves = order[: n // 2], order[n // 2 :]
        for train, test in (halves, halves[::-1]):
            r = (_standardize_rows(xa[:, train]) * _standardize_rows(xb[:, train])).sum(axis=1)
            top = np.argsort(-r, kind="stable")[:k]
            # Correlate the profiles, so that size does not count: with plain products, a
            # donor close to the average loses to any donor with an extreme profile.
            pa = _standardize_rows(za[np.ix_(top, test)].T)
            pb = _standardize_rows(zb[np.ix_(top, test)].T)
            total[np.ix_(test, test)] += pa @ pb.T
            count[np.ix_(test, test)] += 1
    # Two subjects that never fell in the same half were never compared.
    score = np.where(count > 0, total / np.maximum(count, 1), -np.inf)

    subjects = np.asarray(a.columns)
    best_b, best_a = score.argmax(axis=1), score.argmax(axis=0)
    own = np.arange(n)
    result = pd.DataFrame(
        {
            "self_score": np.diag(score),
            "best_b_for_a": subjects[best_b],
            "best_b_score": score.max(axis=1),
            "best_a_for_b": subjects[best_a],
            "best_a_score": score.max(axis=0),
            "matched": (best_b == own) | (best_a == own),
        },
        index=a.columns,
    )
    logger.info("Sample matching: %d of %d subjects matched", int(result["matched"].sum()), n)
    return result


def cross_matrix_correlation(
    matrix_a: pd.DataFrame,
    matrix_b: pd.DataFrame,
    covariates: pd.DataFrame | pd.Series | None = None,
    method: str = "spearman",
    n_permutations: int = 200,
    random_state: int = 0,
) -> pd.DataFrame:
    """Correlate each feature between two matrices, across the subjects they share.

    Asks which features carry the same between-person differences in both fluids. A high
    correlation can come from genetics as well as from exchange between the fluids; it does
    not say which.

    Only features measured in every subject of both matrices are used; the number dropped is
    logged.

    Args:
        matrix_a: Features x subjects, log scale.
        matrix_b: Same, for the second fluid.
        covariates: Optional subjects x covariates frame (numeric or categorical). Their
            linear effect is removed from the values on both sides first, before any
            ranking, so shared age or sex effects do not count as agreement between the
            fluids. Numbers stored as text are categories: convert them.
        method: ``"spearman"`` (rank, default) or ``"pearson"``.
        n_permutations: Subject permutations for the null. One permutation re-pairs all
            features at once, so correlation between features is kept. 0 skips it.
        random_state: Seed for the permutations.

    Returns:
        DataFrame indexed by feature, sorted by ``r``: ``r``, ``P.Value`` (t approximation
        on n - 1 - rank(covariates) df), ``adj.P.Val`` (Benjamini-Hochberg) and ``n``.
        Constant features have NaN. ``attrs`` holds ``median_r``, ``null_median_r`` (one
        value per permutation) and ``median_r_p_value`` (one-sided), a test of whether the
        proteome as a whole agrees between the fluids.
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f"method must be 'spearman' or 'pearson'; got {method!r}")
    a, b = _aligned(matrix_a, matrix_b)
    subjects = list(a.columns)
    n = len(subjects)
    basis = _covariate_basis(covariates, subjects)
    df = n - 1 - basis.shape[1]
    if df < 3:
        raise ValueError(f"Too few shared subjects ({n}) for this many covariates.")

    xa, xb = a.to_numpy(), b.to_numpy()
    if method == "spearman":
        ra, rb = _standardize_rows(_rank_residuals(xa, basis)), _standardize_rows(_rank_residuals(xb, basis))
    else:
        ra = _standardize_rows(xa - (xa @ basis) @ basis.T)
        rb = _standardize_rows(xb - (xb @ basis) @ basis.T)
    usable = (np.abs(ra).sum(axis=1) > 0) & (np.abs(rb).sum(axis=1) > 0)

    r = np.where(usable, np.clip((ra * rb).sum(axis=1), -1, 1), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt(df / (1 - r**2))
    p = 2 * stats.t.sf(np.abs(t), df)
    q = np.full_like(p, np.nan)
    if usable.any():
        q[usable] = multipletests(p[usable], method="fdr_bh")[1]
    result = pd.DataFrame({"r": r, "P.Value": p, "adj.P.Val": q, "n": n}, index=a.index)
    result = result.sort_values("r", ascending=False, kind="stable")

    median_r = float(np.nanmedian(r)) if usable.any() else float("nan")
    rng = np.random.default_rng(random_state)
    null = np.array(
        [np.median((ra[usable] * rb[usable][:, rng.permutation(n)]).sum(axis=1)) for _ in range(n_permutations)]
        if usable.any()
        else []
    )
    result.attrs["median_r"] = median_r
    result.attrs["null_median_r"] = null.tolist()
    result.attrs["median_r_p_value"] = float((1 + (null >= median_r).sum()) / (1 + len(null))) if len(null) else None
    return result


def marker_set_enrichment(
    values: pd.Series,
    marker_sets: dict[str, list[str]],
    min_size: int = 3,
) -> pd.DataFrame:
    """Test whether marker sets sit higher or lower than everything else measured.

    A competitive test: each set's values (a fold change, a t-statistic, a correlation)
    are compared by Mann-Whitney U with all other measured features, so the background is
    the measured proteome rather than the genome.

    The test treats features as independent. Members of one set usually vary together, so
    P-values are optimistic for co-regulated sets: read ``auc`` and ``median_difference``
    first and use the P-value to rank.

    Args:
        values: One value per feature, indexed by the names used in ``marker_sets``
            (usually gene symbols). NaN is dropped; duplicate names are refused.
        marker_sets: Set name -> member names. Members not measured are ignored.
        min_size: Sets with fewer measured members are reported but not tested.

    Returns:
        DataFrame, one row per set: ``marker_set``, ``n_measured``, ``n_defined``,
        ``median_set``, ``median_difference`` (set minus background), ``auc`` (chance that
        a random member exceeds a random non-member; 0.5 is no shift), ``P.Value``,
        ``adj.P.Val`` and ``members`` (measured ones, highest value first).
    """
    values = values.dropna()
    if not values.index.is_unique:
        raise ValueError("values has duplicate feature names; keep one value per name.")
    rows = []
    for name, members in marker_sets.items():
        members = set(members)
        inside = values.index.isin(members)
        x, rest = values[inside], values[~inside]
        row = {
            "marker_set": name,
            "n_measured": len(x),
            "n_defined": len(members),
            "median_set": x.median() if len(x) else np.nan,
            "median_difference": x.median() - rest.median() if len(x) and len(rest) else np.nan,
            "auc": np.nan,
            "P.Value": np.nan,
            "members": list(x.sort_values(ascending=False).index),
        }
        if len(x) >= min_size and len(rest):
            u, row["P.Value"] = stats.mannwhitneyu(x, rest, alternative="two-sided")
            row["auc"] = u / (len(x) * len(rest))
        rows.append(row)
    result = pd.DataFrame(rows)
    result["adj.P.Val"] = np.nan
    tested = result["P.Value"].notna()
    if tested.any():
        result.loc[tested, "adj.P.Val"] = multipletests(result.loc[tested, "P.Value"], method="fdr_bh")[1]
    columns = ["marker_set", "n_measured", "n_defined", "median_set", "median_difference", "auc"]
    return result[columns + ["P.Value", "adj.P.Val", "members"]]
