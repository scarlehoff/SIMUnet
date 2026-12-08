"""
Closed-form minimisation of the chi2 of a fixed-PDF SMEFT fit.

When the PDF is kept fixed the SIMUnet prediction is linear in the coefficients,

    T(c) = T_SM + A c,

so the chi2 is exactly quadratic and its minimum needs no gradient descent:

    F = A^T C^-1 A,    c = F^-1 A^T C^-1 (D - T_SM).

This module must stay free of n3fit and TensorFlow imports.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as la


class FlatDirectionError(ValueError):
    """The data leave at least one combination of the coefficients unconstrained."""


@dataclass(frozen=True)
class LinearChi2Solution:
    """Minimum of a chi2 that is quadratic in the parameters.

    ``coefficients`` and ``chi2`` carry a trailing replica axis when the solver
    was called with one column of residuals per replica.
    """

    coefficients: np.ndarray
    fisher: np.ndarray
    covariance: np.ndarray
    chi2: np.ndarray
    ndata: int


def solve_linear_chi2(residuals, design, covmat, names=None, rcond=1e-10):
    """Minimise ``(r - A c)^T C^-1 (r - A c)`` over ``c``.

    Parameters
    ----------
    residuals: np.ndarray
        ``r = D - T_SM``, of shape ``(ndata,)`` or ``(ndata, nreplicas)``.
    design: np.ndarray
        ``A``, of shape ``(ndata, nparameters)``.
    covmat: np.ndarray
        ``C``, of shape ``(ndata, ndata)``.
    names: list[str], optional
        Parameter names, only used to describe flat directions.
    rcond: float
        A direction is flat if its Fisher eigenvalue is below ``rcond`` times the
        largest one, once each parameter is normalised to its own sensitivity.

    Returns
    -------
    LinearChi2Solution
        The best-fit coefficients, the Fisher matrix, its inverse (the covariance of
        the coefficients) and the total chi2 at the minimum.

    Raises
    ------
    FlatDirectionError
        If the data do not constrain all the parameters.
    """
    residuals = np.asarray(residuals, dtype=float)
    design = np.asarray(design, dtype=float)
    cho = la.cho_factor(np.asarray(covmat, dtype=float), lower=True)

    weighted_design = la.cho_solve(cho, design)
    fisher = design.T @ weighted_design

    covariance = _invert_fisher(fisher, names, rcond)

    coefficients = covariance @ (weighted_design.T @ residuals)
    leftover = residuals - design @ coefficients
    chi2 = np.sum(leftover * la.cho_solve(cho, leftover), axis=0)

    return LinearChi2Solution(
        coefficients=coefficients,
        fisher=fisher,
        covariance=covariance,
        chi2=chi2,
        ndata=len(residuals),
    )


def _invert_fisher(fisher, names, rcond):
    """Invert the Fisher matrix, raising if it is singular and naming the unconstrained
    directions. The inversion is done with each parameter normalised to its own
    sensitivity, so that neither it nor the check depend on the units of the coefficients."""
    names = list(names) if names is not None else [f"c{i}" for i in range(len(fisher))]

    sensitivity = np.sqrt(np.diag(fisher))
    insensitive = [name for name, value in zip(names, sensitivity) if not value > 0]
    if insensitive:
        raise FlatDirectionError("No data point is sensitive to: " + ", ".join(insensitive))

    normalisation = np.outer(sensitivity, sensitivity)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher / normalisation)
    flat = eigenvalues < rcond * eigenvalues[-1]
    if not flat.any():
        covariance = (eigenvectors / eigenvalues) @ eigenvectors.T / normalisation
        # Symmetrise away the rounding of the products
        return 0.5 * (covariance + covariance.T)

    directions = []
    for vector in eigenvectors[:, flat].T:
        # Back to the physical normalisation of the coefficients
        physical = vector / sensitivity
        physical = physical / physical[np.argmax(np.abs(physical))]
        terms = [f"{w:+.3g}*{n}" for w, n in zip(physical, names) if abs(w) > 1e-3]
        directions.append(" ".join(terms))
    raise FlatDirectionError(
        "The data do not constrain the following combination(s) of coefficients, "
        "remove or merge parameters to lift the degeneracy:\n  " + "\n  ".join(directions)
    )
