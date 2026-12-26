# Binary Classification

[← Back to overview](01-overview.md)

Classify subjects into two groups (e.g., responder vs non-responder)
using protein fold-changes as features, with cross-validated performance
metrics.

Sections:

- [Feature selection and leakage](#feature-selection-and-leakage)
- [Computing per-subject fold-changes](#computing-per-subject-fold-changes)
- [PCA of fold-changes](#pca-of-fold-changes)
- [Running classification](#running-classification)
- [Nested differential-abundance selection](#nested-differential-abundance-selection)
- [Comparing multiple methods](#comparing-multiple-methods)
- [Gene-name labels for plots and importance tables](#gene-name-labels-for-plots-and-importance-tables)
- [SHAP interpretability for tree models](#shap-interpretability-for-tree-models)

## Feature selection and leakage

`run_binary_classification` takes a `feature_selection` argument that
controls how the top `n_top_features` are chosen. The default is the
leakage-free MAD ranking.

| Strategy | Uses outcome labels? | Recommended for |
|---|---|---|
| `"mad"` *(default)* | no (unsupervised MAD across subjects) | small datasets; the safe default |
| `"differential_abundance"` | yes, but **nested** - training split only per fold | small datasets when you want a supervised ranker |
| `"fold_change"` | no in principle, but can correlate with outcome if the treatment effect is asymmetric | legacy behavior - avoid for small N |
| explicit `feature_proteins=...` | up to you | features from a truly independent source (different cohort, prior biology) |

Why it matters: on a small cohort, ranking features by `|fold-change|`
or by a full-dataset t-statistic and then running cross-validation on
the same subjects lets information about the held-out test split leak
into the feature list. Reported AUC is inflated. `"mad"` avoids this by
never consulting the outcome; `"differential_abundance"` avoids it by
re-ranking features using only the training split of each fold.

## Computing per-subject fold-changes

```python
# Log2 transform first (PRISM data is in linear space)
log2_data = data.copy()
log2_data[study_cols] = np.log2(data[study_cols].clip(lower=1e-6))

# Compute paired differences (post - pre) per subject
fc_matrix = ptk.compute_paired_fold_changes(log2_data, meta_dict, config)

# Build group labels per subject
subject_response = {}
for col, meta in meta_dict.items():
    subj = meta.get('Subject')
    resp = meta.get('Response')
    if subj and resp:
        subject_response[subj] = resp
group_labels = pd.Series(subject_response)
group_labels = group_labels.loc[group_labels.index.intersection(fc_matrix.index)]
```

## PCA of fold-changes

```python
ptk.plot_fold_change_pca(
    fc_matrix, group_labels,
    group_colors={'NR': '#1f77b4', 'R': '#ff7f0e'},
    title='PCA of Treatment Response',
)
```

## Running classification

Four methods are available: `logistic_regression`, `random_forest`,
`linear_svm`, `xgboost`. The default feature selector is `"mad"`.

```python
# MAD-based selection of the 50 most variable features, with 5-fold CV
cr = ptk.run_binary_classification(
    fc_matrix, group_labels,
    n_top_features=50,
    method='logistic_regression',
    cv_method=5,
)

# Individual ROC curve with mean +/- SD band
ptk.plot_roc_curve(cr, title='ROC: Logistic Regression')
```

You can inspect the MAD ranking directly:

```python
top = ptk.select_features_by_mad(fc_matrix, n_top_features=50)
```

## Nested differential-abundance selection

When you do want a supervised feature ranker but the dataset is small,
use nested DA. Feature ranking is performed with a Welch t-test inside
each CV fold, on the training split only; the held-out test split
never influences selection.

```python
cr = ptk.run_binary_classification(
    fc_matrix, group_labels,
    feature_selection='differential_abundance',
    n_top_features=30,
    method='logistic_regression',
    cv_method=5,
)
```

The `feature_names` entry in the returned dict is the list picked on
the *full dataset* (used to fit the final model for reporting
`feature_importances`). The cross-validated AUC reflects the per-fold
selections rather than this full-data list.

## Groups that also differ in age or another covariate

If one group is older, a classifier can score well by predicting age.
`run_covariate_adjusted_classification` removes the covariates from the features inside each
training fold and reports what the covariates achieve alone beside it.

```python
r = ptk.run_covariate_adjusted_classification(
    features,            # samples x features, log scale
    group_labels,        # Series indexed by sample
    covariates=meta[['Age', 'Sex']],
    n_jobs=4,
)
r['auc'], r['p_value']   # features, covariates removed
r['covariate_auc']       # covariates alone: the bar to clear
```

Unlike `run_binary_classification`, it does not flip AUCs below 0.5, so pure noise averages
0.5.

## Comparing multiple methods

```python
methods = ['logistic_regression', 'random_forest', 'linear_svm', 'xgboost']
method_results = {
    method: ptk.run_binary_classification(
        fc_matrix, group_labels,
        feature_selection='mad',          # or 'differential_abundance'
        n_top_features=50,
        method=method, cv_method=5,
    )
    for method in methods
}

# Overlay all methods on one ROC plot
ptk.plot_roc_comparison(method_results, title='ROC Comparison')
```

**Classification result keys:** `accuracy`, `balanced_accuracy`,
`auc_roc`, `auc_std`, `confusion_matrix`, `cv_predictions`,
`feature_importances`, `classification_report`, `feature_selection`,
`fold_roc_data`.

**Label inversion:** The module automatically detects and corrects
label inversion (AUC < 0.5) by flipping probabilities, predictions,
and per-fold ROC curves.

## Gene-name labels for plots and importance tables

PRISM and other upstream pipelines often produce opaque feature IDs
(e.g., `PG0123` protein-group identifiers). The classification API can
relabel feature IDs to gene symbols at the point where the user
surface is materialized, so plots, the `feature_importances` Series
index, and SHAP `Explanation.feature_names` show gene names while the
model is still trained on the original IDs internally.

```python
# annotation_df is typically the PRISM protein DataFrame returned by
# ptk.load_prism_data, which has 'protein_group' and 'leading_gene_name'
# columns (the defaults).
cr = ptk.run_binary_classification(
    fc_matrix, group_labels,
    n_top_features=50,
    method='random_forest',
    cv_method=5,
    annotations=annotation_df,           # opt-in; defaults to None
    id_col='protein_group',              # default
    gene_col='leading_gene_name',        # default
)

# feature_importances is indexed by gene symbol (with fallback to the
# original ID when the gene name is missing).
cr['feature_importances'].head()
```

The standalone helper is also available for use outside the
classifier:

```python
labels = ptk.relabel_features_with_genes(
    feature_ids   = ['PG0001', 'PG0002', 'PG9999'],
    annotation_df = annotation_df,
    id_col        = 'protein_group',
    gene_col      = 'leading_gene_name',
    fallback      = 'id',                # or 'empty'
)
```

`fallback='id'` keeps the original feature ID when no gene name is
found (the safer default for plots); `fallback='empty'` returns an
empty string so missing genes are visually hidden.

## SHAP interpretability for tree models

For tree-based binary classifiers (`method='random_forest'` or
`method='xgboost'`), SHAP values let you inspect which proteins drive
each prediction. The workflow is: (1) refit the classifier with
`return_model=True` so the fitted pipeline is available, then (2)
compute SHAP values on the same `X_scaled` matrix the model saw
during training.

`compute_shap_values` and `plot_shap_summary` require the optional
`shap` extra:

```
pip install proteomics-toolkit[shap]   # or: uv sync --extra shap
```

```python
cr = ptk.run_binary_classification(
    fc_matrix, group_labels,
    n_top_features=50,
    method='random_forest',
    cv_method=5,
    annotations=annotation_df,           # optional gene-name relabeling
    return_model=True,                   # keep the fitted pipeline
)

# cr now also carries:
#   cr['final_model']  - fitted classifier
#   cr['scaler']       - StandardScaler used during training
#   cr['X_scaled']     - feature matrix on the same scale
#   cr['y_encoded']    - label-encoded labels
#   cr['feature_ids']  - original IDs (preserved when annotations= is set)

explanation = ptk.compute_shap_values(
    model           = cr['final_model'],
    X               = cr['X_scaled'],
    feature_names   = cr['feature_names'],   # already gene-relabeled
    annotations     = annotation_df,         # optional; round-trip safe
)

# Beeswarm summary of the top features (default plot_type='beeswarm')
ptk.plot_shap_summary(explanation, max_display=20)

# Mean |SHAP| bar plot
ptk.plot_shap_summary(explanation, max_display=20, plot_type='bar')
```

`compute_shap_values` returns a 2-D `shap.Explanation` for the
positive class (class 1 under sklearn `LabelEncoder`'s alphabetical
ordering), so the result is directly usable with `shap.plots.beeswarm`
and friends. Linear and SVM models are not supported by `TreeExplainer`;
use `shap.LinearExplainer` directly for those.

See [06-statistical-analysis.md](06-statistical-analysis.md) for upstream
fold-change generation details.

## Recursive feature elimination with stability selection

`run_rfecv_stability(data, labels, ...)` finds a compact classifying signature
in the n-much-less-than-p regime without the optimistic bias of a plain
`sklearn.RFECV`. It wraps RFECV in an outer `RepeatedStratifiedKFold`, so
feature selection never sees the fold it is scored on.

It returns:

- `outer_auc_mean` / `outer_auc_std`: honest held-out AUC (with `fold_roc_data`
  for `plot_roc_curve`, which draws the mean ROC with a +/- 1 SD band).
- `selection_frequency`: a Series giving the fraction of outer folds in which
  each feature survived RFE. Features near 1.0 "consistently survive CV".
- `consensus_features`: features above `consensus_threshold` (default 0.5).
- `permutation_p_value`: empirical p from a label-shuffle null on the AUC.

```python
import proteomics_toolkit as ptk

res = ptk.run_rfecv_stability(
    expr,                 # samples x features
    labels,               # binary Series indexed by sample
    estimator="linear_svm",
    annotations=protein_table,   # optional gene relabeling
)
print(res["outer_auc_mean"], res["permutation_p_value"])
ptk.plot_selection_frequency(res, top_n=30)
ptk.plot_roc_curve(res)
```

For peptide-scale matrices, keep `prefilter_top_var` set (e.g. 2000-3000) and
lower `n_permutations` to control runtime.
