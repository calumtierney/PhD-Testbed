"""Decision risk for a round (diametral) position zone: the two-dimensional case.

Why this module exists
----------------------
`risk.decision` is one-dimensional: one deviation along one direction, judged
against two limits. That is exactly right for a profile tolerance. A hole
*position* tolerance is not like that. The zone is a disc: the hole conforms if
its true centre lies within radius R = D/2 of nominal, in the plane across its
axis. The planning chain so far (`planning.qif_cell`) judged a hole along one
direction only, +-R, using the worst-measured direction's standard deviation.
That misprices a round zone in two opposite directions:

  * the process: a centred, circularly symmetric process with standard
    deviation s per axis leaves a Rayleigh-distributed radial offset, so
    P(non-conforming) = exp(-R^2 / 2 s^2). At Cpk 1.33 (R = 4 s) that is
    3.4e-4. The one-dimensional slab gives 2 Q(4) = 6.3e-5, about five times
    less (`tests/test_decision_2d.py` computes both): the slab UNDERSTATES the
    chance a hole is out of position;
  * the measurement: a tracker's error ellipse is long perpendicular to the
    beam and short along it, so across a hole's axis the two directions
    generally have different standard deviations. The slab used the worse one
    for the single direction it judged, which OVERSTATES the measurement
    error when the other is much smaller.

Which wins depends on the case. On the repository's public sheet-metal sample
(four +-625 um holes, a tracker 5.3 / 1.3 um across the axis) the net effect on
the risk of a measured hole is 7 % *lower* than the one-dimensional reading,
while the risk of accepting a hole unseen is 25 % higher (0.35 against 0.28).

What is computed
----------------
With e the true offset of the hole from nominal (plane across its axis), and
m = e + eps the measured offset:

    e   ~ N(mu, S)       process knowledge (2-vector mean, 2x2 covariance)
    eps ~ N(0, Sigma)    measurement (the network's 2x2 covariance, projected
                         onto the plane across the axis)

    conforming  :  |e| <= R               (R = zone diameter / 2)
    accepted    :  |m| <= A               (A = R is simple acceptance;
                                           A < R is a guard band)

    PFA = P(|e| > R  and  |m| <= A)     a bad part passes
    PFR = P(|e| <= R and  |m| >  A)     a good part fails

(Global risks in the sense of JCGM 106: averaged over the process, not given
one measured value.) The covariance matrices are used whole. Only the
eigen-axes of Sigma matter for the measurement, because a disc is rotation
invariant; but the *relation* between Sigma's axes and the process's bias
direction does matter, and is kept.

How it is integrated
--------------------
P(accept | e) is the probability that a bivariate normal centred on e falls in
a disc. With Sigma diagonalised (axes a, b) that is a one-dimensional integral
over the disc's chord with the *other* axis in closed form (a normal cdf):

    P = integral over t in [-pi/2, pi/2] of
            phi_a(A sin t - e_a) * [Phi((A cos t - e_b)/sigma_b)
                                  - Phi((-A cos t - e_b)/sigma_b)] * A cos t dt

(the sin-substitution removes the square-root end-point). The outer average
over the process is a polar quadrature of the prior over the zone (for PFR)
or outside it (for PFA), with radial panels cut at every length scale in the
problem. PFA is integrated directly over the non-conforming region, not as a
difference of large numbers, so a tiny PFA keeps its relative accuracy.

Not here yet (so the caller must not assume them):

  * (a Student-t process IS supported: `prior_dof`; with few builds it matters
    a great deal, since the Gaussian's tails are far lighter);
  * the conformance-probability ("best") acceptance rule: A is a plain radius;
  * the spherical zone (three dimensions);
  * any link into `planning.cell`'s risk curves, which are functions of one
    uncertainty. A position characteristic carries two (sigma_a, sigma_b).

Resolution: the chord integral is used while the measurement's larger standard
deviation is more than 1/40 of the zone radius; below that (a ±625 um hole zone
and a tracker good to a few um, the realistic case) the edge is resolved by the
second-order boundary expansion `_disk_probability_small_error`, which is *more*
accurate there than any affordable quadrature. Both agree to about 1e-3 at the
switch (a test).

Cost: about 1 s per evaluation at the defaults (`risk.decision` takes ~1 ms), so
a risk *curve* over many uncertainties is a minute, not a blink. Any wiring into
the planner should tabulate once and interpolate, as `planning.cell.RiskCurve` does.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import ndtr

_TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class Position2DRisk:
    """Result of `decision_risk_2d`. All are probabilities, per part."""

    pfa: float                   # P(non-conforming and accepted)
    pfr: float                   # P(conforming and rejected)
    nonconformance: float        # P(non-conforming): the risk of accepting unseen
    conformance: float           # P(conforming), which should equal 1 - nonconformance (a quadrature check)

    @property
    def total(self) -> float:
        return self.pfa + self.pfr


def _composite_gauss_legendre(edges: Sequence[float], n_per_panel: int):
    """Nodes and weights of Gauss-Legendre on every panel between successive `edges`."""
    edges = np.asarray(edges, dtype=float)
    base_x, base_w = np.polynomial.legendre.leggauss(n_per_panel)
    low, high = edges[:-1], edges[1:]
    half, mid = 0.5 * (high - low), 0.5 * (high + low)
    nodes = (mid[:, None] + half[:, None] * base_x[None, :]).ravel()
    weights = (half[:, None] * base_w[None, :]).ravel()
    return nodes, weights


def _gamma_quadrature(alpha: float, n: int):
    """Nodes x_i and weights (summing to 1) for E[f(x)], x ~ Gamma(alpha + 1, 1): Gauss quadrature for the generalised
    Laguerre weight by Golub-Welsch (eigenvalues of the three-term recurrence's Jacobi matrix). `scipy.special.
    roots_genlaguerre` overflows for the large alpha (many builds) a Student-t near its Gaussian limit needs; this does not."""
    k = np.arange(n)
    diagonal = 2.0 * k + alpha + 1.0
    off_diagonal = np.sqrt(k[1:] * (k[1:] + alpha))
    nodes, vectors = eigh_tridiagonal(diagonal, off_diagonal)
    return nodes, vectors[0, :] ** 2


# Radius / sigma beyond which the chord integral would need more nodes than it is worth and the error is so small
# against the zone that |centre + eps| is, to second order in sigma / radius, normal: see `_disk_probability_small_error`.
_BOUNDARY_LAYER_RATIO = 40.0


def _disk_probability_small_error(centre_a_m: np.ndarray, centre_b_m: np.ndarray, sigma_a_m: float, sigma_b_m: float,
                                  radius_m: float) -> np.ndarray:
    """P(|c + eps| <= radius) when sigma << radius, for the realistic case of a hole zone hundreds of micrometres
    across and a tracker good to a few. A point well inside the disc is accepted and well outside is not; only near
    the edge does the answer move. There, with r = |c| and eps resolved along the radius (std s_r) and across it
    (std s_t):  |c + eps| = r + eps_r + eps_t^2 / (2 r) + O(sigma^3 / r^2),  so the probability is a normal cdf of the
    edge distance with the second-order mean shift s_t^2 / (2 r). Relative error O((sigma / radius)^2): a test
    compares it with the chord integral where both are valid (radius / sigma = 40, about 1e-3 on the risks)."""
    r = np.hypot(centre_a_m, centre_b_m)
    safe_r = np.maximum(r, 1e-30)
    ca, cb = centre_a_m / safe_r, centre_b_m / safe_r
    s_r = np.sqrt((sigma_a_m * ca) ** 2 + (sigma_b_m * cb) ** 2)
    s_t = np.sqrt((sigma_a_m * cb) ** 2 + (sigma_b_m * ca) ** 2)
    near_centre = r < 0.5 * radius_m                       # far inside: certain, and the direction is ill-defined at 0
    shift = np.where(near_centre, 0.0, s_t ** 2 / (2.0 * safe_r))
    value = ndtr((radius_m - r - shift) / np.maximum(s_r, 1e-30))
    return np.where(near_centre, 1.0, value)


def disk_probability(centre_a_m: np.ndarray, centre_b_m: np.ndarray, sigma_a_m: float, sigma_b_m: float,
                     radius_m: float, n_per_panel: int = 12) -> np.ndarray:
    """P(|c + eps| <= radius) for eps ~ N(0, diag(sigma_a^2, sigma_b^2)), for each centre c = (a, b).

    The axes are Sigma's own, so no correlation term is needed. The quadrature
    runs along the axis with the larger sigma (the more spread-out normal is the
    gentler integrand) and the narrow one is a closed-form cdf.
    """
    centre_a_m, centre_b_m = np.asarray(centre_a_m, dtype=float), np.asarray(centre_b_m, dtype=float)
    if radius_m / max(sigma_a_m, sigma_b_m) > _BOUNDARY_LAYER_RATIO:
        return _disk_probability_small_error(centre_a_m, centre_b_m, sigma_a_m, sigma_b_m, radius_m)
    if sigma_a_m < sigma_b_m:  # integrate along the wider axis
        centre_a_m, centre_b_m, sigma_a_m, sigma_b_m = centre_b_m, centre_a_m, sigma_b_m, sigma_a_m
    # Panels narrower than the Gaussian's footprint in t (about sigma / radius, wider near the poles).
    n_panels = int(np.clip(np.ceil(4.0 * np.pi * radius_m / max(sigma_a_m, 1e-12)), 16, 160))
    t, w = _composite_gauss_legendre(np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_panels + 1), n_per_panel)
    chord_position = radius_m * np.sin(t)                 # coordinate along axis a
    chord_half = radius_m * np.cos(t)                     # half the chord's length along axis b
    c_a, c_b = centre_a_m[:, None], centre_b_m[:, None]
    density = np.exp(-0.5 * ((chord_position[None, :] - c_a) / sigma_a_m) ** 2) / (sigma_a_m * np.sqrt(_TWO_PI))
    inside_b = ndtr((chord_half[None, :] - c_b) / sigma_b_m) - ndtr((-chord_half[None, :] - c_b) / sigma_b_m)
    return np.sum(density * inside_b * (radius_m * np.cos(t) * w)[None, :], axis=1)


def _angular_nodes(mean: np.ndarray, scales: np.ndarray, n_theta: int, n_per_panel: int):
    """Angles and weights for the polar average over the process.

    A process whose mean offset is large against its spread is a narrow wedge in angle, about (spread / bias) wide,
    and a coarse periodic grid steps over it (an independent Monte Carlo caught exactly this: a hole process biased
    to 0.9 of the zone radius, 14 % off). So:
      * bias > 9 spreads: only the wedge matters (the process has no mass elsewhere), so Gauss-Legendre panels on
        the angle window +-asin(9 spread_max / bias) about the mean's direction;
      * otherwise the full circle, with at least 16 bias / spread_min points (spacing under 0.4 of the wedge) on top
        of the caller's `n_theta`; an unbiased process needs only the caller's.
    """
    bias = float(np.hypot(mean[0], mean[1]))
    spread_min, spread_max = float(scales.min()), float(scales.max())
    if bias > 9.0 * spread_max:
        half_width = float(np.arcsin(9.0 * spread_max / bias))
        edges = np.linspace(-half_width, half_width, 5)
        t, w = _composite_gauss_legendre(edges, max(n_per_panel, 8))
        return np.arctan2(mean[1], mean[0]) + t, w
    n = int(min(max(n_theta, np.ceil(16.0 * bias / spread_min)), 2048))
    return (np.arange(n) + 0.5) * (_TWO_PI / n), np.full(n, _TWO_PI / n)


def _validated_covariance(matrix: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (2, 2):
        raise ValueError(f"{name} must be 2x2, got {matrix.shape}")
    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-30):
        raise ValueError(f"{name} must be symmetric")
    if np.linalg.eigvalsh(matrix)[0] <= 0.0:
        raise ValueError(f"{name} must be positive definite")
    return 0.5 * (matrix + matrix.T)


def decision_risk_2d(
    zone_radius_m: float,
    prior_mean_m: Sequence[float],
    prior_cov_m2: np.ndarray,
    measurement_cov_m2: np.ndarray,
    acceptance_radius_m: Optional[float] = None,
    n_per_panel: int = 12,
    n_theta: int = 64,
    prior_dof: Optional[float] = None,
    n_mixture: int = 24,
) -> Position2DRisk:
    """PFA and PFR of a round position zone of radius `zone_radius_m`, for a process
    N(`prior_mean_m`, `prior_cov_m2`) measured with covariance `measurement_cov_m2`.

    `prior_dof=None` is a process known exactly (Gaussian). A number nu makes the
    process a bivariate **Student-t** with nu degrees of freedom, location
    `prior_mean_m` and *scale matrix* `prior_cov_m2` (not its covariance: that is
    nu/(nu-2) times larger): what a process known only from a few builds looks like
    (`risk.decision.ProcessKnowledge.from_builds` is the one-dimensional twin).
    It is integrated as a scale mixture, t = N(mu, S / w) with w ~ Gamma(nu/2,
    rate nu/2), by `n_mixture`-point generalised Gauss-Laguerre quadrature over w; a
    test checks it against the closed-form tail (1 + R^2 / nu tau^2)^(-nu/2).

    All three are in the plane across the hole's axis, in one common 2-D frame
    (metres, m^2). `acceptance_radius_m` defaults to `zone_radius_m` (simple
    acceptance). `n_per_panel` and `n_theta` set the quadrature; the defaults
    are converged to ~1e-8 absolute on the cases in the tests (a test doubles them).
    """
    if prior_dof is not None and not prior_dof > 0.0:
        raise ValueError("prior_dof must be positive (or None for a Gaussian process)")
    if prior_dof is not None:
        # E over w of the Gaussian risk with covariance S / w, w = 2x / nu, x ~ Gamma(nu / 2): generalised Laguerre.
        alpha = 0.5 * prior_dof - 1.0
        nodes, weights = _gamma_quadrature(alpha, n_mixture)
        precision_scale = 2.0 * nodes / prior_dof
        parts = [decision_risk_2d(zone_radius_m, prior_mean_m, np.asarray(prior_cov_m2, dtype=float) / w, measurement_cov_m2,
                                  acceptance_radius_m, n_per_panel, n_theta) for w in precision_scale]
        return Position2DRisk(pfa=float(sum(wt * q.pfa for wt, q in zip(weights, parts))),
                              pfr=float(sum(wt * q.pfr for wt, q in zip(weights, parts))),
                              nonconformance=float(sum(wt * q.nonconformance for wt, q in zip(weights, parts))),
                              conformance=float(sum(wt * q.conformance for wt, q in zip(weights, parts))))
    if not zone_radius_m > 0.0:
        raise ValueError("zone_radius_m must be positive")
    accept_radius = zone_radius_m if acceptance_radius_m is None else float(acceptance_radius_m)
    if not accept_radius > 0.0:
        raise ValueError("acceptance_radius_m must be positive")
    mean = np.asarray(prior_mean_m, dtype=float).reshape(2)
    prior_cov = _validated_covariance(prior_cov_m2, "prior_cov_m2")
    meas_cov = _validated_covariance(measurement_cov_m2, "measurement_cov_m2")
    # Rotate everything into the measurement ellipse's own axes. The zone and the acceptance region are discs about
    # nominal, which a rotation leaves alone; the prior's mean and covariance rotate with the frame.
    eigenvalues, axes = np.linalg.eigh(meas_cov)
    sigma_a, sigma_b = float(np.sqrt(eigenvalues[1])), float(np.sqrt(eigenvalues[0]))  # a: wider
    mean = axes.T @ mean
    prior_cov = axes.T @ prior_cov @ axes
    # disk_probability's a-axis is the wider one, i.e. eigh's last column; reorder the frame to (wide, narrow).
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    mean, prior_cov = swap @ mean, swap @ prior_cov @ swap
    precision = np.linalg.inv(prior_cov)
    norm = 1.0 / (_TWO_PI * np.sqrt(np.linalg.det(prior_cov)))
    prior_scale = float(np.sqrt(np.linalg.eigvalsh(prior_cov)[1]))
    bias = float(np.linalg.norm(mean))

    def prior_pdf(x, y):
        dx, dy = x - mean[0], y - mean[1]
        return norm * np.exp(-0.5 * (precision[0, 0] * dx * dx + 2.0 * precision[0, 1] * dx * dy + precision[1, 1] * dy * dy))

    # Every length scale in the problem is a place the radial integrand can change character.
    scales = [sigma_a, sigma_b, prior_scale]
    breakpoints = {zone_radius_m, accept_radius, bias}
    for centre in (zone_radius_m, accept_radius, bias):
        for scale in scales:
            for k in (1.0, 2.0, 4.0, 8.0):
                breakpoints.update((centre - k * scale, centre + k * scale))
    r_far = max(zone_radius_m, accept_radius) + 12.0 * sigma_a            # beyond this a part is never accepted
    r_far_prior = bias + 12.0 * prior_scale                               # beyond this the process has no mass
    theta, w_theta = _angular_nodes(mean, np.sqrt(np.linalg.eigvalsh(prior_cov)), n_theta, n_per_panel)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    def over_region(r_lo: float, r_hi: float, use: str) -> float:
        """Integral of the prior times `use` ('accept' | 'reject' | 'one') over r_lo <= |e| <= r_hi."""
        if not r_hi > r_lo:
            return 0.0
        edges = np.unique(np.concatenate([[r_lo, r_hi], [b for b in breakpoints if r_lo < b < r_hi]]))
        r, w_r = _composite_gauss_legendre(edges, n_per_panel)
        x = (r[:, None] * cos_t[None, :]).ravel()
        y = (r[:, None] * sin_t[None, :]).ravel()
        weight = (w_r[:, None] * r[:, None] * w_theta[None, :]).ravel() * prior_pdf(x, y)
        if use == "one":
            return float(weight.sum())
        accept = disk_probability(x, y, sigma_a, sigma_b, accept_radius, n_per_panel)
        return float((weight * (accept if use == "accept" else 1.0 - accept)).sum())

    r_out_prior = r_far_prior
    pfa = over_region(zone_radius_m, min(r_out_prior, max(r_far, zone_radius_m)), "accept")
    pfr = over_region(0.0, min(zone_radius_m, r_far_prior), "reject")
    nonconformance = over_region(zone_radius_m, r_out_prior, "one")
    conformance = over_region(0.0, min(zone_radius_m, r_far_prior), "one")
    return Position2DRisk(pfa=pfa, pfr=pfr, nonconformance=nonconformance, conformance=conformance)


@dataclass(frozen=True)
class Process2D:
    """What is known of a hole-position process, in the plane across the hole's axis.

    `bias_m` is the length of the mean offset from nominal, `scale_m` the per-axis
    spread (the standard deviation if `dof` is None, the t's scale if not): the
    process is taken as circularly symmetric about its mean, which is the 2-D
    twin of `ProcessKnowledge.from_builds` (one mean, one spread). Which way the
    bias points relative to the tracker's long axis depends on the layout, which
    the planner does not know in advance; `risk` therefore takes the **worse** of
    the two extreme orientations (bias along the ellipse's long axis, and across
    it), so a biased process is never under-priced. For an unbiased process the
    orientation cannot matter and only one is computed.
    """

    bias_m: float
    scale_m: float
    dof: Optional[float] = None

    def __post_init__(self):
        if not self.scale_m > 0.0 or self.bias_m < 0.0:
            raise ValueError("a process needs a positive spread and a non-negative bias")
        if self.dof is not None and not self.dof > 0.0:
            raise ValueError("dof must be positive, or None for a process known exactly")

    @classmethod
    def from_builds(cls, components: np.ndarray, n_builds: int) -> "Process2D":
        """From pooled offsets: `components` is (k, 2), each row one earlier part's offset resolved along
        (its member's bias direction, the direction across it). The mean's first component is the bias; the
        spread is both columns' variance about the pooled mean, averaged. `n_builds` parts give n - 1 degrees
        of freedom and scale s sqrt(1 + 1/n), as in one dimension (features on one part are not independent
        draws, so the pooled count is not used)."""
        if n_builds < 2:
            raise ValueError("at least two builds are needed for a sample standard deviation")
        components = np.asarray(components, dtype=float)
        mean = components.mean(axis=0)
        variance = float(np.sum((components - mean) ** 2) / (2.0 * (len(components) - 1)))
        return cls(abs(float(mean[0])), float(np.sqrt(variance * (1.0 + 1.0 / n_builds))), float(n_builds - 1))

    @classmethod
    def known(cls, bias_m: float, std_m: float) -> "Process2D":
        return cls(abs(bias_m), std_m, None)

    def nonconformance(self, zone_radius_m: float) -> float:
        """P(the hole is outside the zone): the risk of accepting every part unseen."""
        return self.risk(zone_radius_m, np.eye(2) * zone_radius_m ** 2, orientations=1, fast=True).nonconformance

    def risk(self, zone_radius_m: float, measurement_cov_m2: np.ndarray, acceptance_radius_m: Optional[float] = None,
             orientations: Optional[int] = None, fast: bool = False, n_mixture: Optional[int] = None) -> Position2DRisk:
        """`decision_risk_2d` for this process. `fast` is the coarse quadrature the planner's tables use (about
        1e-4 relative on the cases in the tests, with a 12-point mixture); `n_mixture` overrides the mixture's
        size (24 is converged to ~1e-5 for 5 degrees of freedom); `orientations` 1 or 2 (default 1 if unbiased,
        else 2)."""
        meas = np.asarray(measurement_cov_m2, dtype=float)
        n_orient = orientations if orientations is not None else (2 if self.bias_m > 0.0 else 1)
        covs = [meas]
        if n_orient == 2:
            # bias along x: the long axis lies along it (angle 0) or across it (90 degrees)
            sigma_major2, sigma_minor2 = np.linalg.eigvalsh(meas)[1], np.linalg.eigvalsh(meas)[0]
            covs = []
            for theta in (0.0, 0.5 * np.pi):
                c, s = np.cos(theta), np.sin(theta)
                rot = np.array([[c, -s], [s, c]])
                covs.append(rot @ np.diag([sigma_major2, sigma_minor2]) @ rot.T)
        kwargs = dict(n_per_panel=6, n_theta=16, n_mixture=12) if fast else {}
        if n_mixture is not None:
            kwargs["n_mixture"] = n_mixture
        mean = [self.bias_m, 0.0]
        prior = np.eye(2) * self.scale_m ** 2
        results = [decision_risk_2d(zone_radius_m, mean, prior, c, acceptance_radius_m, prior_dof=self.dof, **kwargs) for c in covs]
        worst = max(results, key=lambda r: r.total)
        return worst
