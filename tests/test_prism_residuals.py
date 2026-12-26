"""Tests for load_prism_residuals."""

import pandas as pd
import pytest

from proteomics_toolkit.data_import import load_prism_residuals

PEPTIDE = "PeptideModifiedSequenceUnimodIds"


@pytest.fixture
def files(tmp_path):
    residuals = pd.DataFrame(
        {
            "protein_group": ["PG1", "PG1", "PG2", "PG3"],
            PEPTIDE: ["AAK", "SHAREDK", "SHAREDK", "CCR"],
            "s1__@__P1": [0.5, -1.0, 0.25, 0.0],
            "s2__@__P1": [-0.5, 1.0, -0.25, 0.0],
        }
    )
    proteins = pd.DataFrame({"protein_group": ["PG2", "PG1"], "leading_gene_name": ["GENE2", "GENE1"]})
    residuals.to_parquet(tmp_path / "r.parquet")
    proteins.to_parquet(tmp_path / "p.parquet")
    return tmp_path


def test_marks_shared_peptides_and_adds_genes(files):
    data, metadata, samples = load_prism_residuals(files / "r.parquet", files / "p.parquet")
    assert metadata is None
    assert samples == ["s1__@__P1", "s2__@__P1"]
    assert data["feature_id"].is_unique
    assert data["is_shared"].tolist() == [False, True, True, False]
    assert data["n_groups"].tolist() == [1, 2, 2, 1]
    assert data["leading_gene_name"].tolist()[:3] == ["GENE1", "GENE1", "GENE2"]
    assert pd.isna(data["leading_gene_name"].iloc[3])
    assert data["s1__@__P1"].tolist() == [0.5, -1.0, 0.25, 0.0]  # log2 values untouched


def test_refuses_another_file(files):
    with pytest.raises(ValueError, match="not a PRISM residuals file"):
        load_prism_residuals(files / "p.parquet")
