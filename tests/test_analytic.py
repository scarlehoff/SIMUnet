"""Tests of the closed-form solution of the fixed-PDF chi2."""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from simunet.analytic import FlatDirectionError, solve_linear_chi2

NDATA, NPAR = 40, 3


def _reference_solution(data, theory_sm, theory_lin, covmat):
    """The solution previously used by the analytic initialisation, kept as a reference."""
    diff = data - theory_sm
    part1 = np.linalg.solve(covmat, theory_lin)
    part2 = np.linalg.solve(covmat, diff)
    sol = np.linalg.solve(theory_lin.T @ part1, theory_lin.T @ part2)
    leftover = diff - theory_lin @ sol
    return sol, leftover.T @ np.linalg.solve(covmat, leftover) / len(diff)


@pytest.fixture
def problem():
    rng = np.random.default_rng(1234)
    root = rng.normal(size=(NDATA, NDATA))
    covmat = root @ root.T + NDATA * np.eye(NDATA)
    theory_sm = rng.uniform(1.0, 10.0, size=NDATA)
    # Columns with very different normalisations, as for coefficients in different units
    design = rng.normal(size=(NDATA, NPAR)) * np.array([1.0, 1e-4, 1e5])
    truth = np.array([0.3, -2e3, 4e-6])
    return rng, covmat, theory_sm, design, truth


def test_matches_previous_solution(problem):
    rng, covmat, theory_sm, design, truth = problem
    data = theory_sm + design @ truth + rng.multivariate_normal(np.zeros(NDATA), covmat)

    solution = solve_linear_chi2(data - theory_sm, design, covmat)
    expected, expected_chi2 = _reference_solution(data, theory_sm, design, covmat)

    assert_allclose(solution.coefficients, expected, rtol=1e-9)
    assert_allclose(solution.chi2 / solution.ndata, expected_chi2, rtol=1e-9)
    assert solution.ndata == NDATA


def test_recovers_injected_coefficients(problem):
    _, covmat, theory_sm, design, truth = problem
    solution = solve_linear_chi2(design @ truth, design, covmat)

    assert_allclose(solution.coefficients, truth, rtol=1e-9)
    assert solution.chi2 < 1e-12


def test_covariance_is_inverse_fisher(problem):
    _, covmat, _, design, _ = problem
    solution = solve_linear_chi2(np.zeros(NDATA), design, covmat)

    assert_allclose(solution.fisher, design.T @ np.linalg.solve(covmat, design), rtol=1e-9)
    # Compare in units where each parameter has unit sensitivity
    sensitivity = np.sqrt(np.diag(solution.fisher))
    normalisation = np.outer(sensitivity, sensitivity)
    product = (solution.covariance * normalisation) @ (solution.fisher / normalisation)
    assert_allclose(product, np.eye(NPAR), atol=1e-12)
    assert_allclose(solution.covariance, solution.covariance.T, rtol=0, atol=0)


def test_replicas_are_solved_together(problem):
    rng, covmat, theory_sm, design, truth = problem
    nreplicas = 7
    noise = rng.multivariate_normal(np.zeros(NDATA), covmat, size=nreplicas).T
    residuals = (design @ truth)[:, None] + noise

    together = solve_linear_chi2(residuals, design, covmat)
    assert together.coefficients.shape == (NPAR, nreplicas)
    assert together.chi2.shape == (nreplicas,)
    for i in range(nreplicas):
        single = solve_linear_chi2(residuals[:, i], design, covmat)
        assert_allclose(together.coefficients[:, i], single.coefficients, rtol=1e-9)
        assert_allclose(together.chi2[i], single.chi2, rtol=1e-9)


def test_replica_spread_reproduces_covariance(problem):
    rng, covmat, _, design, truth = problem
    noise = rng.multivariate_normal(np.zeros(NDATA), covmat, size=40000).T
    solution = solve_linear_chi2((design @ truth)[:, None] + noise, design, covmat)

    sigma = np.sqrt(np.diag(solution.covariance))
    spread = np.cov(solution.coefficients) / np.outer(sigma, sigma)
    expected = solution.covariance / np.outer(sigma, sigma)
    assert_allclose(spread, expected, atol=0.03)
    assert_allclose(solution.coefficients.mean(axis=1) / sigma, truth / sigma, atol=0.03)


def test_accepts_dataframe_covmat(problem):
    _, covmat, _, design, truth = problem
    residuals = design @ truth
    from_frame = solve_linear_chi2(residuals, design, pd.DataFrame(covmat))
    assert_allclose(from_frame.coefficients, truth, rtol=1e-9)


def test_degenerate_parameters_are_reported(problem):
    _, covmat, _, design, _ = problem
    degenerate = design.copy()
    degenerate[:, 2] = -2.0 * degenerate[:, 0]

    with pytest.raises(FlatDirectionError) as error:
        solve_linear_chi2(np.zeros(NDATA), degenerate, covmat, names=["OtG", "Olq1", "Oed"])
    message = str(error.value)
    assert "OtG" in message and "Oed" in message
    assert "Olq1" not in message


def test_insensitive_parameter_is_reported(problem):
    _, covmat, _, design, _ = problem
    insensitive = design.copy()
    insensitive[:, 1] = 0.0

    with pytest.raises(FlatDirectionError, match="Olq1"):
        solve_linear_chi2(np.zeros(NDATA), insensitive, covmat, names=["OtG", "Olq1", "Oed"])
