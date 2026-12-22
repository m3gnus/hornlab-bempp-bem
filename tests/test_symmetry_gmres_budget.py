"""``gmres_max_iter`` must bound the iterations it names.

scipy counts GMRES ``maxiter`` in outer restart cycles. Passing this package's
inner-iteration budget straight through let a non-converging frequency run
``restart * gmres_max_iter`` iterations -- 500,000 at the defaults.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse

from hornlab_bempp_bem import symmetry
from hornlab_bempp_bem.config import LinearSolver, SolveConfig
from hornlab_bempp_bem.symmetry import _gmres_outer_cycles


@pytest.mark.parametrize(
    ("max_iter", "restart", "expected_cycles"),
    [
        (5000, 100, 50),      # package defaults, exact
        (5000, 50, 100),
        (200, 100, 2),
        (100, 100, 1),
        (150, 100, 2),        # round up: 100 would cut off a solve needing 148
        (99, 100, 1),
        (1, 100, 1),
        (0, 100, 1),          # never ask scipy for zero cycles
        (20, 10, 2),
        (7919, 97, 82),       # neither divides the other
    ],
)
def test_inner_budget_becomes_outer_cycles(max_iter, restart, expected_cycles):
    assert _gmres_outer_cycles(max_iter, restart) == expected_cycles


@pytest.mark.parametrize(("budget", "expected_cycles"), [(None, 50), (150, 2)])
def test_the_solve_hands_scipy_cycles_not_iterations(monkeypatch, budget, expected_cycles):
    """The converted budget has to reach the call, not only the helper."""
    helmholtz = pytest.importorskip("bempp_cl.api.operators.boundary.helmholtz")
    size = 3

    class Stop(Exception):
        pass

    seen = {}

    def record(matrix, rhs, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr("scipy.sparse.linalg.gmres", record)
    for name in ("double_layer", "single_layer"):
        monkeypatch.setattr(helmholtz, name, lambda *args, **kwargs: None)
    neumann = SimpleNamespace(coefficients=np.ones(size), space=None)
    monkeypatch.setattr(
        symmetry, "_restricted_full_neumann", lambda *args, **kwargs: neumann
    )
    monkeypatch.setattr(symmetry, "dense_matrix", lambda operator: np.eye(size))
    monkeypatch.setattr(symmetry, "reduce_trial_matrix", lambda matrix, context: matrix)
    monkeypatch.setattr(symmetry, "reduce_test_vector", lambda vector, context: vector)
    context = SimpleNamespace(
        full_p1=None,
        test_p1=None,
        reduced_mass_matrix=scipy.sparse.eye(size),
        reduced_element_count=size,
    )
    overrides = {} if budget is None else {"gmres_max_iter": budget}
    config = SolveConfig(solver=LinearSolver.GMRES, **overrides)

    with pytest.raises(Stop):
        symmetry.assemble_and_solve_symmetry(context, neumann, 1.0, config, {})

    assert (seen["restart"], seen["maxiter"]) == (100, expected_cycles)
    # Also what makes the callback count inner iterations.
    assert seen["callback_type"] == "pr_norm"
