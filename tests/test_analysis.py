"""Full-runcard regressions for SIMUnet analysis."""

from pathlib import Path

import pandas as pd

from helper import run_simunet

REFERENCE = Path(__file__).resolve().parent / "regression" / "fisher"


def test_fisher_information(tmp_path):
    """Combine ATLAS 7 TeV PDF predictions with 8 TeV fixed predictions."""
    run_simunet(REFERENCE / "fisher.yaml", cwd=tmp_path)

    table = "fisher_information_matrix.csv"
    actual = pd.read_csv(tmp_path / "output" / "tables" / table, sep="\t", index_col=0)
    expected = pd.read_csv(REFERENCE / table, sep="\t", index_col=0)
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-6, atol=1e-9)
