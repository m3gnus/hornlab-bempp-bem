"""The OpenCL preflight check must fail when the runtime is *broken*, not just absent.

The cheap alternatives -- enumerating ``pyopencl.get_platforms()`` for a
CPU-type device, or reading back ``bempp_cl.api.DEFAULT_DEVICE_INTERFACE`` --
both pass on a machine whose device enumerates fine but whose kernels will not
compile. That case is real here: ``_opencl_program_cache`` carries a workaround
for exactly it, an install path containing a space. So the check assembles a
real operator, and these tests pin that it reports the stage that failed.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import hornlab_bempp_bem as bempp_bem
from hornlab_bempp_bem.device import (
    OpenCLCheck,
    OpenCLError,
    check_opencl,
    require_opencl,
)


@pytest.fixture
def mocked_runtime(monkeypatch):
    """Everything up to the operator works, with no OpenCL driver needed.

    Returns a function that installs the dense matrix the operator produces.
    """
    helmholtz = pytest.importorskip("bempp_cl.api.operators.boundary.helmholtz")
    monkeypatch.setitem(sys.modules, "pyopencl", types.ModuleType("pyopencl"))
    monkeypatch.setattr(
        "hornlab_bempp_bem.device.configure_opencl",
        lambda device_type="cpu": "  Pretend CPU Device ",
    )

    def install(to_dense):
        class WeakForm:
            def __init__(self, n):
                self._n = n

            def to_dense(self):
                return to_dense(self._n)

            @property
            def A(self):
                raise DeprecationWarning("operator.A is deprecated")

        monkeypatch.setattr(
            helmholtz,
            "single_layer",
            lambda domain, *args, **kwargs: types.SimpleNamespace(
                weak_form=lambda: WeakForm(domain.global_dof_count)
            ),
        )

    return install


def test_check_opencl_reports_ok_on_a_machine_with_a_working_runtime():
    result = check_opencl("cpu")
    if not result.ok and result.stage in {"pyopencl", "device"}:
        pytest.skip(f"no usable OpenCL device here: {result.detail}")

    assert result.ok is True
    assert result.stage == "ok"
    assert result.device_name
    assert result.device_name == result.device_name.strip()
    assert result.detail is None
    assert "OpenCL OK" in result.describe()


def test_a_missing_pyopencl_is_reported_at_its_own_stage(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", None)

    result = check_opencl("cpu")
    assert result.ok is False
    assert result.stage == "pyopencl"
    assert "PyOpenCL is unavailable" in (result.detail or "")


def test_a_missing_device_is_reported_at_the_device_stage(monkeypatch, mocked_runtime):
    """No device at all: stop before assembly and say which stage failed."""

    def no_device(device_type="cpu"):
        raise OpenCLError("Could not find suitable OpenCL CPU driver")

    monkeypatch.setattr("hornlab_bempp_bem.device.configure_opencl", no_device)

    result = check_opencl("cpu")
    assert result.ok is False
    assert result.stage == "device"
    assert result.device_name is None
    assert "CPU driver" in (result.detail or "")
    assert "UNAVAILABLE" in result.describe()


def test_a_present_but_broken_runtime_is_reported_at_the_assembly_stage(mocked_runtime):
    """The case the cheap checks miss: device enumerates, kernel will not build.

    Enumeration and ``DEFAULT_DEVICE_INTERFACE`` both look healthy here, so
    only a check that actually assembles can catch it.
    """

    def broken_build(n):
        raise RuntimeError("clBuildProgram failed: CL_BUILD_PROGRAM_FAILURE")

    mocked_runtime(broken_build)

    result = check_opencl("cpu")
    assert result.ok is False
    assert result.stage == "assembly"
    # The device name survives, because the device really was there.
    assert result.device_name == "Pretend CPU Device"
    assert "clBuildProgram" in (result.detail or "")


def test_a_runtime_that_returns_zeros_is_reported_at_the_assembly_stage(mocked_runtime):
    """The failure that actually happens, which is silent rather than loud.

    The test above models a broken runtime as one that raises. Real ones do
    not. bempp-cl never reads back the build status of the kernel it enqueues,
    so when the build fails the output buffer comes back exactly as allocated:
    all zeros, finite, correctly shaped, and returned faster than a working
    backend could have produced it.

    Measured on PoCL 7.0.0 on Windows on 2026-09-02, whose kernel object
    compiles but cannot be linked without an MSVC toolchain. Before this check
    existed, check_opencl reported ``ok`` on that machine and the smoke test's
    solve arm "passed" at 7.5x numba, with every entry of the operator zero.
    """
    mocked_runtime(lambda n: np.zeros((n, n), dtype=np.complex128))

    result = check_opencl("cpu")
    assert result.ok is False
    assert result.stage == "assembly"
    assert result.device_name == "Pretend CPU Device"
    assert "entirely zero" in (result.detail or "")


def test_a_gap_in_the_singular_assembly_is_reported_at_the_assembly_stage(mocked_runtime):
    """Non-zero overall, but a zero where the operator cannot have one.

    Weaker than the all-zero case and worth catching separately: it is what a
    partially-built kernel looks like, and the single-layer diagonal carries
    the strongly singular self terms, so a zero there is never physical.
    """
    mocked_runtime(lambda n: (0.5 + 0.5j) * (np.ones((n, n)) - np.eye(n)))

    result = check_opencl("cpu")
    assert result.ok is False
    assert result.stage == "assembly"
    assert "diagonal" in (result.detail or "")


def test_require_opencl_raises_with_the_stage_in_the_message(monkeypatch, mocked_runtime):
    monkeypatch.setattr(
        "hornlab_bempp_bem.device.configure_opencl",
        lambda device_type="cpu": (_ for _ in ()).throw(OpenCLError("no driver")),
    )

    with pytest.raises(OpenCLError) as excinfo:
        require_opencl("cpu")
    assert "device" in str(excinfo.value)


def test_require_opencl_returns_the_check_when_healthy():
    try:
        result = require_opencl("cpu")
    except OpenCLError as exc:
        pytest.skip(f"no usable OpenCL device here: {exc}")
    assert isinstance(result, OpenCLCheck)
    assert result.ok is True


def test_a_healthy_operator_passes_without_the_deprecated_A_property(mocked_runtime):
    """bempp-cl 0.4.2 deprecates ``operator.A``; ``to_dense()`` is the same call.

    The check is the one place in this package that densifies an operator
    directly, and a DeprecationWarning from a startup preflight is noise a user
    cannot act on.
    """
    sizes = []

    def to_dense(n):
        sizes.append(n)
        return np.full((n, n), 0.5 + 0.5j)

    mocked_runtime(to_dense)

    result = check_opencl("cpu")
    assert result.ok is True, result.detail
    assert result.stage == "ok"
    assert result.device_name == "Pretend CPU Device"
    assert len(sizes) == 1


def test_the_check_is_exported_from_the_package():
    """It is a startup-time entry point, so it belongs in the public surface."""
    for name in ("OpenCLCheck", "check_opencl", "require_opencl"):
        assert name in bempp_bem.__all__
        assert hasattr(bempp_bem, name)
