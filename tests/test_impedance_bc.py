"""Robin / impedance BC tests for the canonical solver.

Covers the new ``_assemble_and_solve_impedance`` code path added
2026-05-18:

- ``test_rigid_recovery_when_beta_is_zero``: setting
  ``impedance_sources={tag: 0+0j}`` must reproduce the rigid solve
  bit-for-bit. Guards against accidental coupling between the Robin
  branch and the standard branch when β = 0.
- ``test_light_damping_stays_finite_near_eigenvalue``: probe near a
  discrete interior-Dirichlet eigenvalue of a closed sphere mesh and
  assert both the rigid and the damped solves stay finite. The damped
  branch must not NaN/blow up.
- ``test_bm_plus_impedance_raises``: Burton-Miller + impedance BC is
  intentionally not supported (workspace BM=OFF policy); the solver
  must raise ``NotImplementedError`` rather than silently dropping one
  of the two.

Tests skip cleanly when bempp-cl isn't available, and fall back to the
numba assembler when there is no OpenCL CPU device (macOS).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _require_bempp_cpu() -> str:
    """Return the assembly backend to solve with: OpenCL CPU where there is
    one, numba otherwise.

    macOS has no CPU OpenCL device, so skipping there left these solves
    unexercised on the machines most development happens on. The assertions
    are about the Robin branch, not the assembler, so numba is a sound
    stand-in. Skips only if bempp-cl itself is unavailable.
    """
    try:
        import bempp_cl.api  # noqa: F401  -- import probe
    except Exception as exc:  # pragma: no cover - depends on env
        pytest.skip(f"bempp-cl unavailable: {exc}")

    try:
        from hornlab_bempp_bem import configure_opencl

        configure_opencl("cpu")
    except Exception:  # pragma: no cover - depends on env
        return "numba"
    return "opencl"


def _build_small_closed_mesh():
    """Tiny closed sphere from bempp shapes — no gmsh CLI dependency.

    Tag 1 = rigid wall (most of the surface). Tag 2 = velocity source
    (first ~24 elements). Returns ``(grid, physical_tags)``.
    """
    import bempp_cl.api as bempp_api

    grid = bempp_api.shapes.regular_sphere(3)  # 512 triangles
    n = grid.number_of_elements
    tags = np.ones(n, dtype=np.int32)
    tags[:24] = 2  # small "throat" patch driving the sphere
    return grid, tags


# ---------------------------------------------------------------------------
# beta = 0 must reproduce rigid solve
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_rigid_recovery_when_beta_is_zero():
    """Robin branch with β = 0 must match the standard branch."""
    backend = _require_bempp_cpu()

    from hornlab_bempp_bem.bie import solve_single_frequency
    from hornlab_bempp_bem.config import (
        BIEFormulation,
        LinearSolver,
        SolveConfig,
    )

    grid, tags = _build_small_closed_mesh()

    base_kwargs = dict(
        velocity_sources={2: 1.0},
        solver=LinearSolver.LU,
        formulation=BIEFormulation.STANDARD,
        precision="double",
        assembly_backend=backend,
    )

    cfg_rigid = SolveConfig(**base_kwargs)
    cfg_beta0 = SolveConfig(impedance_sources={1: 0.0 + 0.0j}, **base_kwargs)

    freq = 500.0
    r_rigid = solve_single_frequency(grid, tags, freq, cfg_rigid)
    r_beta0 = solve_single_frequency(grid, tags, freq, cfg_beta0)

    p_rigid = np.asarray(r_rigid.pressure_on_surface.coefficients)
    p_beta0 = np.asarray(r_beta0.pressure_on_surface.coefficients)

    # β = 0 collapses the Robin contribution to zero, so the LHS reduces
    # to A_mat exactly. We solve the same system, just via a dense LU
    # instead of the bempp linalg.lu path — that means floating-point
    # rounding can differ slightly. Tighten to machine epsilon scaled by
    # the magnitude of the rigid solution.
    rigid_norm = np.max(np.abs(p_rigid))
    max_abs_diff = np.max(np.abs(p_beta0 - p_rigid))
    np.testing.assert_allclose(
        p_beta0, p_rigid,
        atol=1e-12 * rigid_norm,
        rtol=1e-10,
        err_msg=(
            f"β=0 Robin solve diverged from rigid solve by "
            f"{max_abs_diff:.3e} (rigid norm {rigid_norm:.3e})"
        ),
    )


# ---------------------------------------------------------------------------
# Light damping near interior-Dirichlet eigenvalue: both solves stay finite
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_light_damping_stays_finite_near_eigenvalue():
    """Damped Robin solve must not NaN/blow up near k*r ≈ π.

    For the bempp unit-sphere mesh the first nontrivial interior
    Dirichlet eigenvalue is around k*r = π (≈171.5 Hz with c=343 m/s).
    On the BIGMEH td24 reference this is where unphysical +7.4 dB peaks
    appear in the rigid sweep; β=0.05 light damping cleans them up.
    We don't try to reproduce the 7.4 dB number here — we just assert
    the damped path is numerically well-behaved.
    """
    backend = _require_bempp_cpu()

    from hornlab_bempp_bem.bie import solve_single_frequency
    from hornlab_bempp_bem.config import (
        BIEFormulation,
        LinearSolver,
        SolveConfig,
    )

    grid, tags = _build_small_closed_mesh()

    # Closest discrete eigenfreq for the faceted regular_sphere(3) mesh
    # is slightly above the analytical k=π. 172 Hz lands in the regime
    # where the rigid system conditioning starts to degrade.
    freq = 172.0

    base_kwargs = dict(
        velocity_sources={2: 1.0},
        solver=LinearSolver.LU,
        formulation=BIEFormulation.STANDARD,
        precision="double",
        assembly_backend=backend,
    )
    cfg_rigid = SolveConfig(**base_kwargs)
    cfg_damped = SolveConfig(
        impedance_sources={1: 0.05 + 0.0j}, **base_kwargs,
    )

    r_rigid = solve_single_frequency(grid, tags, freq, cfg_rigid)
    r_damped = solve_single_frequency(grid, tags, freq, cfg_damped)

    p_rigid = np.asarray(r_rigid.pressure_on_surface.coefficients)
    p_damped = np.asarray(r_damped.pressure_on_surface.coefficients)

    assert np.all(np.isfinite(p_rigid)), "Rigid solve produced non-finite pressure"
    assert np.all(np.isfinite(p_damped)), "Damped solve produced non-finite pressure"

    # Neither solve should blow up to "1000 dB" territory (i.e. > 1e30 Pa).
    # The rigid sphere problem at f=172 Hz is well-conditioned enough that
    # this is a soft sanity check for a numerical break. It says nothing about
    # the sign of the damping: the assembled equation is checked below.
    max_pa = max(np.max(np.abs(p_rigid)), np.max(np.abs(p_damped)))
    assert max_pa < 1e10, f"Pressure blew up: max |p| = {max_pa:.3e} Pa"

    # And the damped solve should give a slightly different (damped)
    # answer — not bit-identical. Guard against the impedance branch
    # silently no-op'ing.
    diff_norm = np.max(np.abs(p_damped - p_rigid))
    rigid_norm = np.max(np.abs(p_rigid))
    assert diff_norm > 1e-6 * rigid_norm, (
        "Damped solve identical to rigid — impedance branch may not be "
        "actually applying the Robin BC"
    )


# ---------------------------------------------------------------------------
# The assembled equation, with the sign of the damping term
# ---------------------------------------------------------------------------

class _MatrixOperator:
    """A bempp-like boundary operator whose weak form is a given matrix."""

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix)

    def __rmul__(self, factor):
        return _MatrixOperator(factor * self.matrix)

    def __sub__(self, other):
        return _MatrixOperator(self.matrix - other.matrix)

    def weak_form(self):
        return self


def test_damped_solution_satisfies_the_robin_equation(monkeypatch):
    """The pressure must solve ``(K - I/2 + ik V diag(beta) M) p = V g``.

    Small prescribed matrices replace the operators, so the residual is worked
    out here without the solver's own system matrix. The opposite sign of the
    damping term, which makes an absorbing wall emit, leaves a large residual.
    """
    api = pytest.importorskip("bempp_cl.api")

    from hornlab_bempp_bem.bie import _assemble_and_solve_impedance
    from hornlab_bempp_bem.config import SolveConfig

    rng = np.random.default_rng(7)
    double_layer = 0.2 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    mass = np.diag([2.0, 2.4, 1.8, 2.2])
    single_layer = 0.3 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    tags = np.array([2, 1, 5, 1], dtype=np.int32)
    beta = np.array([0.0, 0.4 - 0.2j, 0.1 + 0.3j, 0.4 - 0.2j])

    boundary = api.operators.boundary
    monkeypatch.setattr(
        boundary.sparse, "identity", lambda *a, **k: _MatrixOperator(mass)
    )
    monkeypatch.setattr(
        boundary.helmholtz, "double_layer", lambda *a, **k: _MatrixOperator(double_layer)
    )
    monkeypatch.setattr(
        boundary.helmholtz, "single_layer", lambda *a, **k: _MatrixOperator(single_layer)
    )
    monkeypatch.setattr(api, "as_matrix", lambda operator: operator.matrix)
    monkeypatch.setattr(
        api,
        "GridFunction",
        lambda space, coefficients: SimpleNamespace(coefficients=coefficients),
    )
    omega, k = 700.0, 2.0
    config = SolveConfig(
        velocity_sources={2: 0.5},
        velocity_mode="velocity",
        impedance_sources={1: 0.4 - 0.2j, 5: 0.1 + 0.3j},
        precision="double",
    )

    pressure = _assemble_and_solve_impedance(
        None,
        SimpleNamespace(
            global_dof_count=4, local2global=faces, local_multipliers=np.ones((4, 3))
        ),
        SimpleNamespace(global_dof_count=4),
        tags,
        k,
        omega,
        config,
        {},
    )[0].coefficients

    to_faces = np.zeros((4, 4))
    for face, vertices in enumerate(faces):
        to_faces[face, vertices] = 1.0 / 3.0
    driver = np.array([1j * config.air_density * omega * 0.5, 0.0, 0.0, 0.0])
    rhs = single_layer @ driver
    rigid = (double_layer - 0.5 * mass) @ pressure
    damping = -1j * k * single_layer @ (beta * (to_faces @ pressure))
    np.testing.assert_allclose(rigid - damping, rhs, rtol=1e-12)
    # The wrong sign would be obvious with these inputs.
    assert np.linalg.norm(rigid + damping - rhs) > 0.1 * np.linalg.norm(rhs)


# ---------------------------------------------------------------------------
# The sign against physics, not against the solver's own equation
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("beta", [1.0 + 0.0j, 0.4 - 0.3j])
def test_lossy_sphere_takes_power_out_of_the_field(beta):
    """A lossy sphere with a driven patch must take power out of the field.

    Drive power (on the patch) has to exceed the power crossing a large sphere,
    by Re(beta)|p|^2/(2 rho c) integrated over the wall. With the reversed
    condition the wall emits and the radiated power is the larger one.
    """
    backend = _require_bempp_cpu()

    from hornlab_bempp_bem._constants import SPEED_OF_SOUND
    from hornlab_bempp_bem.bie import solve_single_frequency
    from hornlab_bempp_bem.config import BIEFormulation, LinearSolver, SolveConfig
    from hornlab_bempp_bem.field_traces import evaluate_exterior_from_traces

    grid, tags = _build_small_closed_mesh()
    config = SolveConfig(
        velocity_sources={2: 1.0},
        velocity_mode="velocity",
        impedance_sources={1: beta},
        solver=LinearSolver.LU,
        formulation=BIEFormulation.STANDARD,
        precision="double",
        assembly_backend=backend,
    )
    frequency, rho = 100.0, config.air_density
    omega = 2.0 * np.pi * frequency
    solved = solve_single_frequency(grid, tags, frequency, config)
    corners = np.asarray(solved.pressure_on_surface.coefficients)[np.asarray(grid.elements)]
    pressure = corners.mean(axis=0)
    velocity = np.asarray(solved.neumann_data.coefficients) / (1j * omega * rho)
    areas = np.asarray(grid.volumes)
    flux = 0.5 * np.real(pressure * np.conj(velocity)) * areas
    wall = tags == 1
    loss = 0.5 * beta.real * np.abs(pressure) ** 2 * areas / (rho * SPEED_OF_SOUND)

    # Far-field power by Gauss-Legendre x uniform-phi quadrature on r = 20 m.
    z, weight = np.polynomial.legendre.leggauss(12)
    phi = 2.0 * np.pi * np.arange(24) / 24
    zz, pp = np.meshgrid(z, phi, indexing="ij")
    ring = np.sqrt(1.0 - zz**2)
    points = 20.0 * np.vstack([(ring * np.cos(pp)).ravel(), (ring * np.sin(pp)).ravel(), zz.ravel()])
    p_field = evaluate_exterior_from_traces(
        grid, frequency, omega / SPEED_OF_SOUND,
        solved.pressure_on_surface.coefficients, solved.neumann_data.coefficients,
        points.T, assembly_backend=backend,
    )
    weights = np.repeat(weight, 24) * 2.0 * np.pi / 24 * 20.0**2
    radiated = np.sum(np.abs(p_field) ** 2 * weights) / (2.0 * rho * SPEED_OF_SOUND)

    assert -flux[wall].sum() == pytest.approx(loss[wall].sum(), rel=1e-6)
    assert radiated < 0.97 * flux[~wall].sum()
    assert radiated + loss[wall].sum() == pytest.approx(flux[~wall].sum(), rel=0.03)


@pytest.mark.parametrize("beta", [-1.0 + 0.0j, -0.01 + 0.5j, float("nan"), "soft"])
def test_wall_that_would_emit_or_is_not_a_number_is_refused(beta):
    """A negated beta was the workaround for the old sign; it must not pass."""
    from hornlab_bempp_bem.config import SolveConfig

    with pytest.raises(ValueError, match="impedance_sources"):
        SolveConfig(impedance_sources={1: beta})


# ---------------------------------------------------------------------------
# Burton-Miller + impedance must raise (intentional gap, BM=OFF policy)
# ---------------------------------------------------------------------------

def test_bm_plus_impedance_raises():
    """BM + Robin BC is intentionally unsupported and must error early.

    Workspace policy is BM=OFF everywhere, so the combination is not on
    the deprecation gate (see
    docs/plans/canonical-solver-migration.md "Out-of-production solver
    code paths..."). We assert the early failure so a future caller
    flipping BM on doesn't silently get a Robin-less solve.
    """
    backend = _require_bempp_cpu()

    from hornlab_bempp_bem.bie import solve_single_frequency
    from hornlab_bempp_bem.config import (
        BIEFormulation,
        LinearSolver,
        SolveConfig,
    )

    grid, tags = _build_small_closed_mesh()

    cfg = SolveConfig(
        velocity_sources={2: 1.0},
        impedance_sources={1: 0.05 + 0.0j},
        formulation=BIEFormulation.BURTON_MILLER,
        solver=LinearSolver.LU,
        precision="double",
        assembly_backend=backend,
    )

    with pytest.raises(NotImplementedError, match="Robin.*Burton-Miller"):
        solve_single_frequency(grid, tags, 500.0, cfg)
