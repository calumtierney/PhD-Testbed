"""Laser tracker instrument error model (build step 1, CLAUDE.md §5).

A laser tracker measures a target in its own local spherical coordinates:
range d (distance along the beam), azimuth theta and elevation phi (the two
angles that steer the beam). These three raw measurements are corrupted by
three essentially independent noise sources:

  - Range, d, is measured interferometrically / by absolute distance meter
    -- a very precise process. sigma_d is small and, critically, does NOT
    grow with distance: the interferometer is just as precise at 20 m as
    at 2 m.
  - Azimuth and elevation, theta and phi, are measured by angular encoders.
    An encoder has a fixed *angular* precision, sigma_theta / sigma_phi,
    typically a few microradians. But an angular error only becomes a
    *position* error once multiplied by the distance to the target: the
    same angular wobble swings the far end of a long beam much further off
    target than the near end of a short one. The angular channel's
    contribution to position error is therefore d * sigma_theta and
    d * sigma_phi, and grows linearly with range.

Consequently the two directions transverse to the beam carry a position
uncertainty that scales with range, while the one direction along the beam
carries a position uncertainty that is roughly constant. Even fairly close
in, the angular channel already dominates, because encoders are simply far
noisier in relative terms than the interferometer. The measurement error
ellipsoid is therefore a flattened disc (an oblate spheroid): thin along
the beam, wide across it -- roughly 5:1 to 7:1 at 2.5 m from sensor noise
alone (CLAUDE.md §4b), reaching further towards 10:1 once atmospheric and
target-nest effects are included (§4c, not modelled here -- see below).
This is consistent with Schmitt et al.'s point that a laser tracker's
uncertainty cannot be summarised by a single `A + B*L` number, because that
number would have to describe two physically different error mechanisms at
once. This is exactly why CLAUDE.md §3 insists uncertainty is carried as a
full covariance matrix and never reduced to a scalar before the
characteristic layer.

See docs/step1_laser_tracker_physics.md for the full derivation, the
worked geometry of *why* the transverse directions come out mutually
orthogonal and orthogonal to the beam (so the noise ellipsoid's principal
axes are exactly range/azimuth/elevation), and the distinction between
this sensor-noise-only model and the larger, environment-inclusive scatter
Hughes et al. actually observed.
"""
import warnings
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from geometry.pose import InstrumentPose
from geometry.scene import Scene
from geometry.spherical import cartesian_to_spherical, spherical_jacobian
from instruments.npl_model import NPLErrorParameters

ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)

# Hughes et al. (2011) Table 4: a posteriori sensor noise standard
# deviations from a real network fit on an API T3 (CLAUDE.md §4a). These
# are used exactly as reported -- do not retune them to hit a target
# anisotropy; the ratio in §4b is a *prediction* that follows from these,
# not an input to be matched.
#
# Distance and angle are NOT simply related for this instrument: the
# paper's own distance-channel angle figure (0.312 arcsec) would subtend
# 1.513 um at 1 m, not the 1.216 um quoted for length -- the two columns
# don't check out for that row the way they do for azimuth and elevation.
# This is flagged as unresolved in CLAUDE.md §4a. We therefore use sigma_d
# as a fixed length noise (it does not need converting from an angle) and
# do not use the 0.312 arcsec figure. TODO(source): resolve what the
# distance-channel angle figure represents.
DEFAULT_SIGMA_D_M = 1.216e-6
DEFAULT_SIGMA_THETA_ARCSEC = 0.485  # azimuth
DEFAULT_SIGMA_PHI_ARCSEC = 0.694  # elevation


@dataclass(frozen=True)
class LaserTracker:
    """Spherical-noise error model for a laser tracker.

    Attributes
    ----------
    sigma_d_m : range_m standard deviation (interferometer / ADM noise).
    sigma_theta_rad : azimuth_rad standard deviation (encoder noise).
    sigma_phi_rad : elevation_rad standard deviation (encoder noise).
    systematic_std_m : an additional, ISOTROPIC standard uncertainty
        (default 0.0 -- off unless a caller opts in) representing effects
        this model otherwise omits entirely: thermal drift, atmospheric
        refraction, SMR/nest repeatability, gravity sag and fixturing.
        **It does not stand in for the uncertainty of the NPL geometric
        parameters any more**: that is modelled properly, with its
        correlation across targets and stations, when `geometric_params`
        carries a covariance (below). Keeping the old reading of this floor
        alongside a parameter set would count it twice, so a nonzero floor
        with a parameter covariance warns unless the caller sets
        `floor_excludes_geometric_parameters=True` to say the floor was
        chosen to cover only the effects listed here (CLAUDE.md §4c: the
        atmospheric and nest terms are what take the shielded 23 um to the
        unshielded 40 um). The floor's default is unchanged. None of these shrink
        when a station is moved to a better spot -- they are *irreducible
        by placement*, unlike sigma_d/theta/phi's beam-geometry-dependent
        contribution above. Folding them into one isotropic number is a
        deliberately crude placeholder, not a certified budget: real
        systematic effects have their own directional and cross-station
        correlation structure (e.g. thermal expansion scales a whole
        network coherently; refraction varies along the specific beam
        path) that an isotropic, per-point, independent term cannot
        capture. It exists so a planning experiment can ask "what
        fraction of my total uncertainty is even reallocatable by
        placement" -- `reallocatable_fraction` below answers that for a
        single station; `network.solve.solve_network` applies this same
        per-target floor to a multi-station network solve's covariance
        too (added once per target, after the fit, exactly as it's added
        here after the spherical->Cartesian Jacobian -- never through
        `_residuals`' spherical-observation weighting, for the same
        reason), so a `PlanningScenario` built with a nonzero-systematic
        tracker actually sees it, regardless of station count. Replacing
        it with a real multi-term budget is exactly the next elaboration
        CLAUDE.md §6's "optimise/refine later, once tests pass" points at
        -- not done here.
    geometric_params : optional `instruments.npl_model.NPLErrorParameters` --
        the NPL geometric error model of *this physical tracker* (axis
        offsets and tilts, encoder harmonics, range offset and scale) and
        the covariance of what is not known about them. `None` (the default)
        is the noise-only model above, byte for byte. A parameter set is a
        property of one physical instrument: stations that share a tracker
        share it (that is what correlates their errors), which is why it is
        carried here and not on a pose. It is consumed by the network layers
        (`network.design`, `network.solve`), not by the single-shot
        `covariance_local` below, which has no network to propagate it
        through; with a nonzero parameter set `covariance_local` therefore
        refuses rather than quietly ignoring it.
    floor_excludes_geometric_parameters : set True to say that `systematic_std_m`
        covers only what the geometric model does not (see that field), so
        using both is deliberate. No effect on any result; it silences the
        double-counting warning in `__post_init__`.
    """

    sigma_d_m: float = DEFAULT_SIGMA_D_M
    sigma_theta_rad: float = DEFAULT_SIGMA_THETA_ARCSEC * ARCSEC_TO_RAD
    sigma_phi_rad: float = DEFAULT_SIGMA_PHI_ARCSEC * ARCSEC_TO_RAD
    systematic_std_m: float = 0.0
    geometric_params: Optional[NPLErrorParameters] = None
    floor_excludes_geometric_parameters: bool = False

    def __post_init__(self):
        if (self.systematic_std_m > 0.0 and self.geometric_params is not None and self.geometric_params.covariance.any()
                and not self.floor_excludes_geometric_parameters):
            warnings.warn(
                "systematic_std_m > 0 together with a geometric-parameter covariance: the floor used to stand in for "
                "the parameters' uncertainty, which is now modelled, so it may be counted twice. Set "
                "floor_excludes_geometric_parameters=True if the floor covers only refraction, thermal drift, nest "
                "repeatability, gravity and fixturing.", UserWarning, stacklevel=3)

    def covariance_local(self, point_local_m: np.ndarray) -> np.ndarray:
        """3x3 Cartesian covariance of a measured point, in the instrument's
        own local frame.

        Propagates the independent spherical-coordinate variances
        (sigma_d^2, sigma_theta^2, sigma_phi^2) through the spherical ->
        Cartesian Jacobian: Sigma_xyz = J @ Sigma_spherical @ J.T. This is
        first-order (linearised) error propagation, valid as long as the
        angular noise is small compared to one radian -- true here by
        several orders of magnitude. `systematic_std_m`, if nonzero, is
        added afterwards as an isotropic `systematic_std_m**2 * I` term
        (see the class docstring) -- it does not go through the Jacobian,
        since it is not modelled as arising from spherical-coordinate
        noise in the first place.
        """
        if self.geometric_params is not None and not self.geometric_params.is_zero():
            raise NotImplementedError(
                "a nonzero geometric_params enters through the network layer "
                "(network.design / network.solve), not through the single-shot "
                "covariance; use those, or leave geometric_params None / zero()"
            )
        d, theta, phi = cartesian_to_spherical(point_local_m)
        jacobian = spherical_jacobian(d, theta, phi)
        sigma_spherical = np.diag(
            [self.sigma_d_m**2, self.sigma_theta_rad**2, self.sigma_phi_rad**2]
        )
        covariance = jacobian @ sigma_spherical @ jacobian.T
        if self.systematic_std_m > 0.0:
            covariance = covariance + (self.systematic_std_m**2) * np.eye(3)
        return covariance

    def covariance_global(self, point_global_m: np.ndarray, pose: InstrumentPose) -> np.ndarray:
        """3x3 Cartesian covariance of a measured point, in the global (scene) frame."""
        point_local_m = pose.to_local(point_global_m)
        covariance_local = self.covariance_local(point_local_m)
        return pose.covariance_to_global(covariance_local)


def scene_point_covariances(scene: Scene, tracker: LaserTracker) -> np.ndarray:
    """Per-point Cartesian covariance for every target in a scene.

    Explicit loop over points rather than a vectorised batch computation:
    per CLAUDE.md §6, clarity of the physics wins over vectorisation while
    the codebase is this young, and scene sizes here (tens to low
    thousands of targets) make this loop's cost negligible.

    Returns
    -------
    (N, 3, 3) ndarray -- covariances[i] is the global-frame covariance of
    scene.target_points_m[i].
    """
    covariances = np.empty((scene.n_points, 3, 3))
    for i in range(scene.n_points):
        covariances[i] = tracker.covariance_global(
            scene.target_points_m[i], scene.instrument_pose
        )
    return covariances


def reallocatable_fraction(tracker: LaserTracker, point_local_m: np.ndarray) -> float:
    """What share of this tracker's total variance at this point is
    reallocatable by station placement, vs pinned by `systematic_std_m`
    (see that field's docstring for what it does and doesn't model).

    `trace(geometric-only covariance) / trace(total covariance)` --
    1.0 if `systematic_std_m == 0` (nothing but placement matters, this
    codebase's behaviour before this field existed); falls towards 0 as
    the systematic term comes to dominate, meaning no amount of station
    placement can improve matters further. A planning result quoting an
    uncertainty *change* between two placements should be read alongside
    this fraction: a placement effect can only ever move the
    reallocatable share, never the rest.
    """
    total_variance = float(np.trace(tracker.covariance_local(point_local_m)))
    geometric_only = replace(tracker, systematic_std_m=0.0)
    geometric_variance = float(np.trace(geometric_only.covariance_local(point_local_m)))
    if total_variance == 0.0:
        return 1.0
    return geometric_variance / total_variance


def default_planning_tracker() -> LaserTracker:
    """The instrument the planning scenarios assume when none is passed: the
    step-1 sensor noise plus the NPL geometric model's *residual* parameter
    errors, in consider mode (`geometric_params=NPLErrorParameters.
    hughes_2011_residual()`, `docs/step1b_npl_geometric_model.md`).

    Why this and not `LaserTracker()`. `LaserTracker()` is the step-1 model:
    sensor noise only, which is what the CLAUDE.md §4b gate tests and what the
    experiments before the NPL model were run with. It leaves out that a real
    tracker's mechanism has errors of its own (axis offsets and tilts, encoder
    harmonics, a range offset) which are not independent between shots: every
    shot a tracker takes shares them. The residual set, with its Tables 2-3
    uncertainties as a covariance and zero mean, is the usual first treatment of
    those errors after the tracker's own compensation; the geometric
    parameters then enter the network covariance as a shared consider term
    (`network.design`, `network.solve`).

    Both are still available: pass `tracker=LaserTracker()` to a scenario
    builder for the step-1 noise-only instrument (what every result saved before
    this default changed was computed with), or `LaserTracker(geometric_params=
    ...)` for a measured parameter set.

    `systematic_std_m` is left at 0: that floor used to stand in for exactly the
    errors now modelled, and a nonzero value with a parameter covariance warns
    (see `LaserTracker`).

    TODO(source): `hughes_2011_residual()` is one API T3 in IFM mode from 2011,
    not a factory-compensated Leica or FARO between characterisations; GKN's own
    tracker and its network test will replace it (see the placeholder list in
    `docs/step1b_npl_geometric_model.md`).
    """
    return LaserTracker(geometric_params=NPLErrorParameters.hughes_2011_residual())


# The two instrument models a script or a review chooses between, by name.
TRACKER_MODELS = ("noise_only", "npl_residual")


def planning_tracker(model: str, systematic_std_m: float = 0.0) -> LaserTracker:
    """The instrument for a named model, so that a script states which one it
    used instead of inheriting whatever `default_planning_tracker` is today.

    "noise_only"   : the step-1 sensor noise, `LaserTracker()`. Every result
                     saved before the planning default changed (27 Nov 2026)
                     was computed with this.
    "npl_residual" : sensor noise plus the NPL geometric parameters
                     (`NPLErrorParameters.hughes_2011_residual()`) in consider
                     mode, the same as `default_planning_tracker()`.

    `systematic_std_m` adds the isotropic floor. With "npl_residual" the floor
    is taken to cover only what the geometric model leaves out (atmosphere,
    nest repeatability; CLAUDE.md §4c), so the double-counting warning is
    silenced deliberately (`floor_excludes_geometric_parameters`).
    """
    if model == "noise_only":
        return LaserTracker(systematic_std_m=systematic_std_m)
    if model == "npl_residual":
        return LaserTracker(systematic_std_m=systematic_std_m, geometric_params=NPLErrorParameters.hughes_2011_residual(),
                            floor_excludes_geometric_parameters=systematic_std_m > 0.0)
    raise ValueError(f"tracker model must be one of {list(TRACKER_MODELS)}, got {model!r}")
