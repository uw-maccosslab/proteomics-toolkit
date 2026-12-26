# Release Notes (Next Release)

## Overview

Adds tools for studies that measured two biofluids from the same people, a loader for
PRISM's peptide residuals, and a classifier for groups that also differ in age or another
covariate. Fixes logistic-regression classification under scikit-learn 1.10.

## New Features

- **New `cross_matrix` module, for two matrices measured on the same subjects** (plasma and
  CSF from one donor, for example) that were acquired and normalized separately, so their
  absolute abundances are not on one scale.
  - `match_samples_across_matrices()` checks from the data that two samples labeled as one
    subject come from one person.
  - `cross_matrix_correlation()` correlates each feature between the matrices across
    subjects, optionally with covariates removed, with a null that re-pairs subjects.
  - `marker_set_enrichment()` tests whether marker sets sit higher or lower than every
    other measured feature.
- **`load_prism_residuals()`** loads `corrected_proteins_residuals.parquet`: how far each
  peptide sits from what its protein's rollup predicts. The values are already log2, so
  test them with `log_transform_before_stats = False`. Peptides shared by several protein
  groups are marked (`n_groups`, `is_shared`).
- **`run_covariate_adjusted_classification()`** is for groups that also differ in age, sex
  or another known variable, where a classifier can score well by predicting the
  covariate. It removes the covariates inside each training fold, reports what the
  covariates achieve alone, and gives a permutation P-value that keeps the link between
  groups and covariates. AUCs below 0.5 are reported as they are.

## Bug Fixes

- **Logistic-regression classification failed with scikit-learn 1.10.** That release
  removed the `penalty` argument, so `run_binary_classification` with the
  `logistic_regression` method raised `TypeError`. It now builds the same L1 model through
  the helper `run_rfecv_stability` uses, which supports both old and new versions.

## Performance

<!-- Performance improvements with context, e.g.
"Reduced memory from 35 GB to 5 GB for 240-file experiments". -->

## Breaking Changes

<!-- Any changes that require user action (config format changes, removed
options, renamed APIs, etc). Omit this section if there are no breaking
changes. -->

## Testing

- New `tests/test_cross_matrix.py`, `tests/test_prism_residuals.py` and
  `tests/test_adjusted_classification.py` cover the new functions on simulated data with
  known answers, including swapped samples, pure noise and a group difference that is only
  a covariate difference.

- **New `tests/test_public_api.py` checks that a change keeps working what code outside
  this repository calls.** The lab's notebooks, Skyline-PRISM's parity fixtures and
  PyPI users call the toolkit, and until now no test noticed a renamed keyword, a
  reordered parameter or a removed name. Its tables, in `tests/downstream_contract.py`,
  pin:
  - every public name as of 26.10.1, and that the package's `__all__` still lists its
    names, since `from proteomics_toolkit import *` binds only those;
  - from a scan of the lab's notebooks and scripts, the 138 calls they make into the
    package, private functions included: for each, the parameters callers fill by
    position, in order, the keywords they pass, and the parameters it required, so that
    one some callers leave out can never become required;
  - the attributes callers set on `StatisticalConfig`, `EnrichmentConfig` and
    `TemporalClusteringConfig`, since setting one that does not exist is silently
    ignored.

  Smoke tests make the most-used calls on the bundled example data, chained as the
  PRISM notebooks chain them, and check the result columns callers read. They include
  the run behind Skyline-PRISM's end-to-end fixture, and its call to
  `_fit_intensity_trend_prior` with a bare config that has only the nine attributes PRISM
  sets. Each of these fails the test: renaming a keyword, swapping two parameters,
  removing a name, dropping a name from `__all__`, making an optional parameter required,
  renaming a config attribute, or making the intensity-trend prior read one more config
  attribute.
- **New `tests/scan_downstream_usage.py` finds usage the tables do not pin yet.** Run it
  over the folders that hold the lab's repositories. It prints new calls as entries ready
  to paste, and lists calls to names that no longer exist and config settings that do
  nothing. It reads code in source order, a scope at a time, as Python runs it. A star
  import binds the names it really binds. A variable reused for a second config counts
  toward the second from then on, and a function's parameter hides a variable of the
  same name. `tests/test_scan_downstream_usage.py` tests it.

## Documentation

- **American spelling throughout.** Docstrings, comments, the user guide, the tutorial
  notebook and the notes of seven earlier releases used British spellings in places
  (`colour`, `behaviour`, `visualise`, `centred`). They now use American ones. The
  GitHub release pages for 26.2.0, 26.4.1, 26.4.3, 26.7.0, 26.7.1, 26.10.0 and 26.10.1
  were corrected to match their files. No function, parameter or result column changed
  name. `CLAUDE.md` now asks for American spelling.
