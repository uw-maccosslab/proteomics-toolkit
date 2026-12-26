# Two fluids from the same subjects

For studies where each subject gave two biofluids or fractions, such as plasma and CSF. When
the two were acquired and normalized separately, their absolute abundances are not on one
scale. These functions compare what is: how subjects rank within each matrix.

Both matrices are features x subjects, on a log scale, with the same feature and subject
names. Only features measured in every subject of both are used, and the number dropped is
logged. A peptide that a coding variant removes is a good fingerprint: if it is stored as
missing, fill it with a low value before matching samples.

## Do the paired samples come from the same person?

```python
match = ptk.match_samples_across_matrices(plasma_peptides, csf_peptides)
match[~match['matched']]
```

Coding variants and protein quantitative trait loci make some features differ between people
in both fluids, which works as a fingerprint. The fingerprint features are chosen on one half
of the subjects; on the other half, the score is the correlation between two samples' fingerprints,
so a subject close to the average is not penalized. Use peptides: a coding variant removes a peptide
outright. `matched` is False only when a subject matches someone else better in both
directions. That is a reason to check the sample, not proof of a swap: compare `self_score`
with `best_b_score` and `best_a_score`.

## Which features track between the fluids?

```python
r = ptk.cross_matrix_correlation(plasma, csf, covariates=meta[['Age', 'Sex']])
r.attrs['median_r'], r.attrs['median_r_p_value']   # the proteome as a whole
```

The covariates are removed from the values before ranking. Pass a number such as age as a
number: text is treated as a category.

A high correlation can come from genetics or an acute-phase response as well as from exchange
between the fluids.

## Where do the differences come from?

```python
ptk.marker_set_enrichment(log2_ratio_by_gene, {'Platelet': ['PF4', 'ITGA2B', 'GP9'], ...})
```

Each set is compared with all other measured features. Read `auc` and `median_difference`
first: members of a set vary together, so the P-values are optimistic.

## Next steps

- [Statistical analysis](06-statistical-analysis.md)
