from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import TYPE_CHECKING, Callable, Literal, Mapping

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class BIEFormulation(Enum):
    STANDARD = "standard"
    BURTON_MILLER = "burton_miller"
    COMPLEX_K = "complex_k"


class LinearSolver(Enum):
    AUTO = "auto"
    LU = "lu"
    GMRES = "gmres"


class VelocityMode(Enum):
    VELOCITY = "velocity"
    ACCELERATION = "acceleration"


class SourceMotion:
    """How a driven source tag's prescribed velocity maps onto its faces.

    NORMAL (default): each source face vibrates along its own outward normal at
    the same speed -- a uniformly breathing cap. AXIAL: the source moves as a
    rigid piston along its axis, so the per-face normal velocity is
    ``U * (n_hat . axis)`` (full at the pole, tapering to the rim) -- the
    realistic wavefront for a rigid dome/cone/diaphragm. A flat disc reduces
    exactly to NORMAL. Mirrors hornlab-metal-bem's SourceMotion for parity.
    """

    NORMAL = "normal"
    AXIAL = "axial"


AssemblyBackend = Literal["opencl", "numba", "auto"]
NativeSymmetryPlane = Literal["yz", "xz", "xy", "yz+xz"]
GroundPlane = Literal["yz", "xz", "xy"]
GROUND_PLANES = ("yz", "xz", "xy")
VectorizationMode = Literal["auto", "novec", "vec4", "vec8", "vec16"]
VECTORIZATION_MODES = ("auto", "novec", "vec4", "vec8", "vec16")
_MAX_SPHERE_POINTS = 100_000


def _impedance_source_tag(sources: Mapping[int, object]) -> int:
    """Choose the lowest driven source tag, falling back to the lowest key."""
    return min(
        (tag for tag, weight in sources.items() if weight != 0),
        default=min(sources, default=2),
    )


def _require_passive_admittances(sources: Mapping[int, complex]) -> None:
    """Refuse a wall admittance that is not finite or would emit sound.

    Before the Robin sign was corrected, a negated beta was the only way to
    make a wall absorb. The same input now emits, so it must not pass silently.
    """
    for tag, beta in sources.items():
        try:
            value = complex(beta)
        except (TypeError, ValueError, OverflowError):
            value = complex("nan")
        if not (isfinite(value.real) and isfinite(value.imag)):
            raise ValueError(
                f"impedance_sources[{tag}] must be a finite complex number"
            )
        if value.real < 0.0:
            raise ValueError(
                f"impedance_sources[{tag}] admittance must be passive "
                "(Re(beta) >= 0)"
            )


def _is_integral_value(value: object) -> bool:
    """Return whether ``value`` represents an integer, excluding booleans."""
    if isinstance(value, bool):
        return False
    try:
        return isfinite(float(value)) and int(value) == value
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass
class ObservationConfig:
    planes: list[str] = field(default_factory=lambda: ["horizontal", "vertical"])
    distance_m: float = 2.0
    angle_min_deg: float = 0.0
    angle_max_deg: float = 180.0
    angle_count: int = 37
    origin: Literal["mouth", "throat"] = "mouth"

    # Custom observation points: plane_name -> (N, 3) array.
    # When set, build_observation_points() returns these directly
    # instead of constructing polar arcs from the frame.
    custom_points: dict[str, NDArray[np.float64]] | None = None

    # Frame-relative spherical field grid as (n_theta, n_phi). Theta spans
    # [0, sphere_theta_max_deg] inclusive and phi spans [0, 360) without a
    # duplicate wrap column. The result is theta-major and uses the same
    # observation frame, origin, and distance as the requested polar cuts.
    sphere_grid: tuple[int, int] | None = None
    sphere_theta_max_deg: float = 180.0

    def __post_init__(self) -> None:
        try:
            distance_m = float(self.distance_m)
        except (TypeError, ValueError, OverflowError):
            distance_m = float("nan")
        if not isfinite(distance_m) or distance_m <= 0.0:
            raise ValueError("distance_m must be finite and greater than zero")
        self.distance_m = distance_m

        for field_name in ("angle_min_deg", "angle_max_deg"):
            try:
                value = float(getattr(self, field_name))
            except (TypeError, ValueError, OverflowError):
                value = float("nan")
            if not isfinite(value):
                raise ValueError(f"{field_name} must be finite")
            setattr(self, field_name, value)

        if not _is_integral_value(self.angle_count) or self.angle_count < 1:
            raise ValueError("angle_count must be a positive integer")
        self.angle_count = int(self.angle_count)

        if self.origin not in ("mouth", "throat"):
            raise ValueError("origin must be 'mouth' or 'throat'")

        if self.sphere_grid is not None:
            try:
                grid = tuple(self.sphere_grid)
            except TypeError:
                raise ValueError(
                    "sphere_grid must be an iterable (n_theta, n_phi)"
                ) from None
            if len(grid) != 2:
                raise ValueError("sphere_grid must be (n_theta, n_phi)")
            if not all(_is_integral_value(value) for value in grid):
                raise ValueError("sphere_grid counts must be integers")
            n_theta, n_phi = int(grid[0]), int(grid[1])
            if n_theta < 2:
                raise ValueError("sphere_grid n_theta must be at least 2")
            if n_phi < 3:
                raise ValueError("sphere_grid n_phi must be at least 3")
            if n_theta * n_phi > _MAX_SPHERE_POINTS:
                raise ValueError(
                    "sphere_grid is too dense "
                    f"(n_theta*n_phi > {_MAX_SPHERE_POINTS})"
                )
            self.sphere_grid = (n_theta, n_phi)

        if not isinstance(self.planes, list):
            raise ValueError("planes must be a list of plane names")
        if not all(isinstance(plane, str) and plane for plane in self.planes):
            raise ValueError("planes must be a list of non-empty plane names")
        if len(set(self.planes)) != len(self.planes):
            raise ValueError("planes must not contain duplicates")
        if not self.planes and self.sphere_grid is None:
            raise ValueError("planes may be empty only when sphere_grid is set")
        if self.custom_points is None:
            unknown_planes = set(self.planes) - {
                "horizontal", "vertical", "diagonal",
            }
            if unknown_planes:
                names = ", ".join(sorted(repr(name) for name in unknown_planes))
                raise ValueError(f"planes contain unknown name(s): {names}")

        try:
            sphere_theta_max_deg = float(self.sphere_theta_max_deg)
        except (TypeError, ValueError, OverflowError):
            sphere_theta_max_deg = float("nan")
        if not (0.0 < sphere_theta_max_deg <= 180.0):
            raise ValueError("sphere_theta_max_deg must be in (0, 180]")
        self.sphere_theta_max_deg = sphere_theta_max_deg


@dataclass
class SolveConfig:

    # Frequency sweep
    freq_min_hz: float = 500.0
    freq_max_hz: float = 20_000.0
    freq_count: int = 40
    freq_spacing: Literal["log", "linear"] = "log"

    # BIE
    formulation: BIEFormulation = BIEFormulation.STANDARD
    complex_k_shift: float = 0.005
    slp_dlp_quadrature: int = 4
    slp_dlp_singular_quadrature: int = 4
    hyp_adlp_quadrature: int = 4

    # Wavelength-adaptive regular quadrature (opt-in; ported from
    # boundary-lab's BEAT Engine CPU "Dynamic Quadrature"). When enabled,
    # each frequency computes k*h with h = sqrt(p90 element area) on the
    # solve grid; while adaptive_quadrature_kh_min <= k*h <=
    # adaptive_quadrature_kh_max, regular (non-adjacent pair) assembly runs
    # at adaptive_quadrature_low_order instead of slp_dlp_quadrature /
    # hyp_adlp_quadrature. Singular
    # quadrature (slp_dlp_singular_quadrature) and far-field evaluation are
    # never reduced. Disabled by default so every existing solve is
    # bit-identical to before.
    #
    # Note bempp-cl's regular "order" maps to Gauss point counts
    # 1/3/4/6 for orders 1-4 (pair cost ~ points^2), which is a different
    # scale from BEAT's q1/q2/q4 rules, so the thresholds here are tuned
    # against the ABEC/ASRO references rather than copied from BEAT's 2.0.
    #
    # adaptive_quadrature_kh_min is a departure from BEAT justified by that
    # tuning: on the ASRO68 reference, order 2 vs a converged order-6 anchor
    # is 0.15-0.21 dB rms in the main lobe for k*h < ~0.3 (slow-converging
    # near-pair error on a polar that is flat enough to expose it; order 3
    # is no better), but only 0.02-0.04 dB rms for k*h in [0.4, 1.8].
    # 0.0 disables the lower bound, recovering BEAT's pure upper-threshold
    # behavior.
    adaptive_quadrature: bool = False
    adaptive_quadrature_kh_min: float = 0.4
    adaptive_quadrature_kh_max: float = 2.0
    adaptive_quadrature_low_order: int = 2

    # Linear solver
    solver: LinearSolver = LinearSolver.GMRES
    lu_threshold: int = 6000
    gmres_tol: float = 1e-6
    gmres_max_iter: int = 5000
    gmres_restart: int | None = None

    # Boundary condition
    velocity_mode: VelocityMode = VelocityMode.ACCELERATION
    velocity_sources: dict[int, float] = field(
        default_factory=lambda: {2: 1.0}
    )
    velocity_profile: Literal["piston", "dome", "ring"] = "piston"

    # Multi-channel drive with crossovers (opt-in; parity with BEAT's
    # radiator/channel layer). Each Channel owns a disjoint subset of
    # velocity_sources' tags and contributes a complex, frequency-dependent
    # coefficient -- polarity, level, delay, highpass, lowpass -- multiplying
    # that tag's prescribed normal velocity. Every driven tag must belong to
    # exactly one channel.
    #
    # This costs nothing at solve time: the coefficient folds into the Neumann
    # data, so a two-way system with its crossover in place is still one solve
    # per frequency. Use solve_channel_basis() instead when the crossover
    # itself is the thing being tuned -- it solves each channel once and
    # leaves the sum to be re-taken without re-solving.
    #
    # Empty by default, in which case velocity_sources drives the mesh exactly
    # as before.
    channels: list = field(default_factory=list)
    # Direction the prescribed source velocity acts in. "normal" (default) drives
    # each source face along its own outward normal (breathing cap); "axial"
    # drives the source as a rigid piston along its axis (v_n = U*(n_hat.axis)).
    # See SourceMotion. Default "normal" leaves every existing solve unchanged.
    source_motion: str = SourceMotion.NORMAL
    # Optional per-source axis for axial motion: {source tag: (x, y, z)} in the
    # mesh's coordinates (normalized on use). None (default) keeps the legacy
    # behaviour: every tag uses the observation frame axis with one
    # area-weighted sign vote. When given, every velocity-source tag needs an
    # entry; each face is driven at n_hat . axis_tag with NO sign vote, no
    # symmetry projection and no dependence on the observation frame (the
    # caller owns polarity). On a native-symmetry solve the axis must lie in
    # the symmetry subspace.
    source_axes: dict[int, tuple[float, float, float]] | None = None

    # Robin / impedance boundary condition (wall damping).
    # Maps physical tag -> normalized surface admittance β = ρc / Z_s
    # (dimensionless). β = 0 is rigid wall, β = 1 is air-matched absorber.
    # Light damping (the "clean up unrealistic dips" trick): β ~ 0.02-0.1.
    # When non-empty, the solver substitutes ∂p/∂n = −i·k·β·p directly into
    # the BIE and solves once (no iteration); see _assemble_and_solve_impedance.
    impedance_sources: dict[int, complex] = field(default_factory=dict)

    # Coupled flush-mount / infinite-baffle physics. The tagged planar mouth
    # patch closes the interior BEM domain and is coupled to the exterior
    # half-space with the Rayleigh aperture operator. This is a physics mode,
    # not a solver selection: the same mesh contract is also understood by the
    # Metal backend. A canonical physical group named ``mouth_aperture`` is
    # detected automatically when a mesh path is loaded.
    aperture_tag: int | None = None

    # Observation
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    # Frame override: skip infer_frame() when set.
    # Use this for enclosed geometries where the heuristic may get the
    # axis wrong, or when the caller has a known frame (e.g. WG bridge).
    frame_override: object | None = None  # ObservationFrame, kept as object to avoid circular import

    # Performance
    workers: int = 1
    precision: Literal["single", "double"] = "single"
    assembly_backend: AssemblyBackend = "opencl"
    opencl_device: Literal["cpu", "gpu"] = "cpu"
    # OpenCL kernel vector width. "auto" asks bempp-cl for the device's native
    # width, which is what it does by default.
    #
    # Forcing "vec16" above the native width is worth 1.07-1.09x on assemblies
    # with a large *trial* space -- measured on the 1209x4552-dof ASRO2 symmetry
    # path -- and nothing at all on small ones, where it is within noise or
    # marginally slower. The win depends on the trial count, not the test count,
    # which is why two independent benchmarks of the same idea disagreed until
    # they were compared on the same shape. "novec" is 3-5x slower and "vec4"
    # about 40% slower on this CPU; neither is ever worth selecting.
    #
    # Left at "auto" because the useful value depends on the device's native
    # width, and forcing 16 on hardware that is natively 16 (or 4) has not been
    # measured. Set it explicitly if you have benchmarked your own host.
    vectorization_mode: VectorizationMode = "auto"
    native_symmetry_plane: NativeSymmetryPlane | None = None

    # Rigid half-space ground plane (opt-in; parity with BEAT's
    # ``symmetry_mode=:ground``). Names the coordinate plane acting as an
    # infinite, perfectly rigid boundary: "yz" is x=0, "xz" is y=0 -- BEAT's
    # only choice -- and "xy" is z=0, the natural floor. The whole model must
    # lie in the non-negative half space of the mirrored coordinate; the plane
    # always passes through the origin, so a caller wanting a different height
    # translates the mesh.
    #
    # Implemented as an image source with reflection coefficient +1 and no
    # sign flip on the pressure, which is the rigid-wall boundary condition.
    # It reuses the same mirror-image assembly as ``native_symmetry_plane``
    # and composes with it (the two must name different planes), so a
    # quarter-symmetric model can stand above a ground plane and pay for four
    # images on one reduced row block.
    #
    # A model standing clear of the plane mirrors into a detached image body.
    # A model *resting* on the plane is the reduced-mesh case exactly: its
    # footprint must be an open cut so the union of body and image is one
    # closed body, and the usual seam validation applies to it.
    #
    # None by default, so every existing solve is unchanged.
    ground_plane: GroundPlane | None = None

    restrict_neumann_space: bool = True

    # Retain the complete P1 pressure and total DP0 Neumann traces needed to
    # re-evaluate the exterior field after the solve. Robin faces include the
    # pressure-dependent contribution enforced by the assembled system.
    return_surface_traces: bool = False

    # Mesh scale (applied on load if mesh isn't already in metres)
    mesh_scale: float = 1.0

    # Require the loaded mesh to be a closed surface (no open boundary
    # edges). Set by callers solving closed-mode geometries (enclosure /
    # capped free-standing box). For a native-symmetry mesh, validation occurs
    # after mirroring so cut-plane edges are permitted but any other leak is
    # rejected. Also checked for pre-loaded LoadedMesh inputs. On an
    # intentionally open mesh, Bempp's default P1 pressure space constrains
    # free-boundary DOFs to zero; hornlab-metal-bem's all-vertex P1 space does
    # not, so open-mesh results are not directly comparable across backends.
    # Closed meshes use identical P1 spaces.
    require_closed_mesh: bool = False

    # Air density (kg/m^3). Default 1.2041 matches standard air at 20 C.
    air_density: float = 1.2041

    # Progress callback: called after each frequency solve.
    # Signature: (freq_index: int, total_freqs: int, frequency_hz: float) -> None
    progress_callback: Callable[[int, int, float], None] | None = None

    # Per-frequency result callback for early stopping.
    # Signature: (freq_index: int, frequency_hz: float, log_entry: dict) -> bool
    # Return exactly False to abort the sweep (partial SolveResult is built);
    # any other return value, including None, continues.
    on_frequency_result: Callable[[int, float, dict], bool] | None = None

    def __post_init__(self) -> None:
        if self.freq_spacing not in {"log", "linear"}:
            raise ValueError("freq_spacing must be 'log' or 'linear'")
        if not _is_integral_value(self.freq_count) or self.freq_count < 1:
            raise ValueError("freq_count must be at least 1")
        self.freq_count = int(self.freq_count)
        for field_name in ("freq_min_hz", "freq_max_hz"):
            value = getattr(self, field_name)
            try:
                valid = isfinite(value) and value > 0.0
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(
                    f"{field_name} must be finite and greater than zero"
                )
        if self.freq_min_hz > self.freq_max_hz:
            raise ValueError("freq_min_hz must not exceed freq_max_hz")
        try:
            self.formulation = BIEFormulation(self.formulation)
        except (TypeError, ValueError):
            raise ValueError(
                "formulation must be 'standard', 'complex_k', or 'burton_miller'"
            ) from None
        for field_name in (
            "slp_dlp_quadrature",
            "slp_dlp_singular_quadrature",
            "hyp_adlp_quadrature",
        ):
            value = getattr(self, field_name)
            if not _is_integral_value(value) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
            setattr(self, field_name, int(value))
        try:
            self.solver = LinearSolver(self.solver)
        except (TypeError, ValueError):
            raise ValueError("solver must be 'auto', 'lu', or 'gmres'") from None
        if not _is_integral_value(self.lu_threshold) or self.lu_threshold < 1:
            raise ValueError("lu_threshold must be a positive integer")
        self.lu_threshold = int(self.lu_threshold)
        try:
            valid_gmres_tol = isfinite(self.gmres_tol) and self.gmres_tol > 0.0
        except (TypeError, ValueError):
            valid_gmres_tol = False
        if not valid_gmres_tol:
            raise ValueError("gmres_tol must be finite and greater than zero")
        if self.gmres_restart is not None:
            if (
                not _is_integral_value(self.gmres_restart)
                or self.gmres_restart < 1
            ):
                raise ValueError(
                    "gmres_restart must be a positive integer or None"
                )
            self.gmres_restart = int(self.gmres_restart)
        try:
            self.velocity_mode = VelocityMode(self.velocity_mode)
        except (TypeError, ValueError):
            raise ValueError(
                "velocity_mode must be 'velocity' or 'acceleration'"
            ) from None
        if not isinstance(self.adaptive_quadrature, bool):
            raise ValueError("adaptive_quadrature must be a boolean")
        for field_name in (
            "adaptive_quadrature_kh_min", "adaptive_quadrature_kh_max",
        ):
            try:
                value = float(getattr(self, field_name))
            except (TypeError, ValueError, OverflowError):
                value = float("nan")
            if not isfinite(value) or value < 0.0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative"
                )
            setattr(self, field_name, value)
        if self.adaptive_quadrature_kh_min > self.adaptive_quadrature_kh_max:
            raise ValueError(
                "adaptive_quadrature_kh_min must not exceed "
                "adaptive_quadrature_kh_max"
            )
        if (
            not _is_integral_value(self.adaptive_quadrature_low_order)
            or self.adaptive_quadrature_low_order < 1
        ):
            raise ValueError(
                "adaptive_quadrature_low_order must be a positive integer"
            )
        self.adaptive_quadrature_low_order = int(
            self.adaptive_quadrature_low_order
        )
        _require_passive_admittances(self.impedance_sources)
        if self.precision not in {"single", "double"}:
            raise ValueError("precision must be 'single' or 'double'")
        if self.assembly_backend not in {"opencl", "numba", "auto"}:
            raise ValueError(
                "assembly_backend must be one of: auto, opencl, numba"
            )
        if self.vectorization_mode not in VECTORIZATION_MODES:
            raise ValueError(
                "vectorization_mode must be one of: "
                + ", ".join(VECTORIZATION_MODES)
            )
        if not isinstance(self.restrict_neumann_space, bool):
            raise ValueError("restrict_neumann_space must be a boolean")
        if not isinstance(self.return_surface_traces, bool):
            raise ValueError("return_surface_traces must be a boolean")
        if self.aperture_tag is not None:
            if (
                isinstance(self.aperture_tag, bool)
                or not _is_integral_value(self.aperture_tag)
                or int(self.aperture_tag) <= 0
            ):
                raise ValueError("aperture_tag must be a positive integer or None")
            self.aperture_tag = int(self.aperture_tag)
        if self.native_symmetry_plane not in {None, "yz", "xz", "xy", "yz+xz"}:
            raise ValueError(
                "native_symmetry_plane must be None, 'yz', 'xz', 'xy', or 'yz+xz'"
            )
        if self.ground_plane is not None:
            if self.ground_plane not in GROUND_PLANES:
                raise ValueError(
                    "ground_plane must be None, "
                    + ", ".join(repr(name) for name in GROUND_PLANES)
                )
            if self.native_symmetry_plane is not None and self.ground_plane in (
                str(self.native_symmetry_plane).split("+")
            ):
                raise ValueError(
                    f"ground_plane {self.ground_plane!r} is also declared in "
                    f"native_symmetry_plane {self.native_symmetry_plane!r}; a "
                    "reduced mesh's cut plane cannot also be an infinite rigid "
                    "boundary"
                )
        if self.source_motion not in {SourceMotion.NORMAL, SourceMotion.AXIAL}:
            raise ValueError("source_motion must be 'normal' or 'axial'")
        if self.source_axes is not None:
            self._validate_source_axes()
        if self.channels:
            from .channels import Channel, validate_channels

            if not all(isinstance(item, Channel) for item in self.channels):
                raise ValueError(
                    "channels must be a list of hornlab_bempp_bem.Channel"
                )
            self.channels = list(self.channels)
            validate_channels(self.channels, self.velocity_sources)
        if self.velocity_profile != "piston":
            raise NotImplementedError(
                "hornlab-bempp-bem only supports velocity_profile='piston'; "
                "use hornlab-metal-bem source_velocity_profiles for shaped "
                "source profiles"
            )

    def _validate_source_axes(self) -> None:
        if self.source_motion != SourceMotion.AXIAL:
            raise ValueError("source_axes needs axial motion (source_motion='axial')")
        import numpy as np

        if not isinstance(self.source_axes, dict):
            raise ValueError("source_axes must be a dict {source tag: (x, y, z)}")
        axes: dict[int, tuple[float, float, float]] = {}
        for key, value in self.source_axes.items():
            if (
                isinstance(key, bool)
                or not _is_integral_value(key)
                or int(key) not in {int(t) for t in self.velocity_sources}
            ):
                raise ValueError(
                    f"source_axes tag {key!r} is not a velocity-source tag"
                )
            try:
                vec = np.asarray(value, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                raise ValueError(
                    f"source_axes for tag {key!r} must be 3 finite numbers"
                ) from None
            if (
                vec.shape[0] != 3
                or not np.all(np.isfinite(vec))
                or float(np.linalg.norm(vec)) <= 1e-12
            ):
                raise ValueError(
                    f"source_axes for tag {key!r} must be 3 finite numbers "
                    "with non-zero norm"
                )
            axes[int(key)] = (float(vec[0]), float(vec[1]), float(vec[2]))
        for tag in self.velocity_sources:
            if int(tag) not in axes:
                raise ValueError(
                    f"source_axes is missing velocity-source tag {int(tag)}"
                )
        self.source_axes = axes


def uses_image_assembly(config: SolveConfig) -> bool:
    """Whether this solve runs on the mirror-image (expanded-grid) assembler.

    True for a reduced half/quarter mesh, for a rigid ground plane, and for
    both together. Every site that used to branch on
    ``native_symmetry_plane is not None`` asks this instead, so the ground
    plane reaches the same assembly, field evaluation, and trace-retention
    paths the reduced meshes already use.
    """
    return (
        config.native_symmetry_plane is not None
        or config.ground_plane is not None
    )


def reject_unsupported_native_symmetry(config: SolveConfig) -> None:
    """Validate symmetry modes implemented by the Bempp image assembler.

    Every unsupported symmetry combination is rejected here, before the mesh is
    loaded and the symmetry context is built, so a caller learns immediately
    rather than after the first frequency's assembly.
    """
    if config.native_symmetry_plane not in {None, "yz", "xz", "yz+xz"}:
        raise NotImplementedError(
            "hornlab-bempp-bem native symmetry supports transverse half/quarter "
            "models ('yz', 'xz', and 'yz+xz'); legacy 'xy' symmetry is not "
            "implemented"
        )
    if config.native_symmetry_plane is None and config.ground_plane is None:
        return
    # Mirrored by the same guards inside assemble_and_solve_symmetry, which
    # stay as a backstop for callers reaching that function directly. A ground
    # plane rides the same mirror-image assembler, so it inherits the same two
    # limits.
    subject = (
        "a ground plane"
        if config.native_symmetry_plane is None
        else "native half/quarter symmetry"
    )
    if config.formulation is BIEFormulation.BURTON_MILLER:
        raise NotImplementedError(
            f"{subject} currently supports STANDARD and "
            "COMPLEX_K formulations; Burton-Miller is not implemented"
        )
    if config.impedance_sources:
        raise NotImplementedError(
            f"{subject} with Robin impedance boundaries "
            "is not implemented yet"
        )
