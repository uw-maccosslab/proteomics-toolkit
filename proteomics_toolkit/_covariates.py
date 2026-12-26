"""Turn a covariate table into numeric columns, for the functions that remove covariates themselves."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_MANY_LEVELS = 10


def covariate_columns(covariates: pd.DataFrame, n_fit: int) -> np.ndarray:
    """Code covariates as numbers: numeric columns as they are, the rest as dummy variables.

    A number stored in an object column counts as a number. Text stays a category even when
    it looks like a number, because writing codes as text is how a category is marked.

    Args:
        covariates: Samples x covariates, without missing values.
        n_fit: Samples the covariate regression is fitted on.

    Returns:
        Samples x columns array, without an intercept.

    Raises:
        ValueError: If there are more columns than half of ``n_fit``. Such a regression
            removes most of any signal, and usually means a number was read as text.
    """
    covariates = covariates.infer_objects()
    levels = {c: covariates[c].nunique() for c in covariates if not pd.api.types.is_numeric_dtype(covariates[c])}
    design = pd.get_dummies(covariates, columns=list(levels), drop_first=True, dtype=float).to_numpy(dtype=float)
    if design.shape[1] > n_fit / 2:
        raise ValueError(
            f"The covariates need {design.shape[1]} columns, too many for {n_fit} samples. "
            f"Levels of the covariates read as categories: {levels}. Convert numbers stored as text to numbers."
        )
    for name, n in levels.items():
        if n > _MANY_LEVELS:
            logger.warning("Covariate %r is used as a category with %d levels; convert it if it is a number", name, n)
    return design
