"""Decision risk for a round (diametral) position zone: the two-dimensional case.

Why this module exists
----------------------
`risk.decision` is one-dimensional: one deviation along one direction, judged
against two limits. That is exactly right for a profile tolerance. A hole
*position* tolerance is not like that. The zone is a disc: the hole conforms if
its true centre lies within radius R = D/2 of nominal, in the plane across its
axis. The planning chain so far (`planning.qif_cell`) judged a hole along one
direction only, +-R, using the worst-measured direction's standard deviation.
That understates a round zone's risk twice over:

  * the process: a centred, circularly symmetric process with standard
    deviation s per axis leaves a Rayleigh-distributed radial offset, so
    P(non-conforming) = exp(-R^2 / 2 s^2). At Cpk 1.33 (R = 4 s) that is
    3.4e-4. The one-dimensional slab gives 2 Q(4) = 6.3e-5, about five times
    less (`tests/test_decision_2d.py` computes both);
  * the measurement: a tracker's error ellipse is long perpendicular to the
    beam and short along it. Across a hole's axis the two directions generally
    have *different* standard deviations, and both decide the outcome.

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

  * a Student-t predictive process (`ProcessKnowledge.from_builds`'s n-1 degrees
    of freedom): the prior here is Gaussian, i.e. a process known exactly. With
    few builds the real tails are heavier and these numbers are optimistic;
  * the conformance-probability ("best") acceptance rule: A is a plain radius;
  * the spherical zone (three dimensions);
  * any link into `planning.cell`'s risk curves, which are functions of one
    uncertainty. A position characteristic carries two (sigma_a, sigma_b).

Resolution: the defaults agree to 7 digits with a 2x finer rule for a wider-axis
standard deviation down to 0.01 of the zone radius (0.5 um against a 50 um
radius); below that the chord integral is not resolved and `decision_risk_2d`
refuses rather than return a number it has not earned (no laser tracker is
that good over a hole-sized zone).

Cost: about 1 s per evaluation at the defaults (`risk.decision` takes ~1 ms), so
a risk *curve* over many uncertainties is a minute, not a blink. Any wiring into
the planner should tabulate once and interpolate, as `planning.cell.RiskCurve` does.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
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


def disk_probability(centre_a_m: np.ndarray, centre_b_m: np.ndarray, sigma_a_m: float, sigma_b_m: float,
                     radius_m: float, n_per_panel: int = 12) -> np.ndarray:
    """P(|c + eps| <= radius) for eps ~ N(0, diag(sigma_a^2, sigma_b^2)), for each centre c = (a, b).

    The axes are Sigma's own, so no correlation term is needed. The quadrature
    runs along the axis with the larger sigma (the more spread-out normal is the
    gentler integrand) and the narrow one is a closed-form cdf.
    """
    centre_a_m, centre_b_m = np.asarray(centre_a_m, dtype=float), np.asarray(centre_b_m, dtype=float)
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
) -> Position2DRisk:
    """PFA and PFR of a round position zone of radius `zone_radius_m`, for a process
    N(`prior_mean_m`, `prior_cov_m2`) measured with covariance `measurement_cov_m2`.

    All three are in the plane across the hole's axis, in one common 2-D frame
    (metres, m^2). `acceptance_radius_m` defaults to `zone_radius_m` (simple
    acceptance). `n_per_panel` and `n_theta` set the quadrature; the defaults
    are converged to ~1e-8 absolute on the cases in the tests (a test doubles them).
    """
    if not zone_radius_m > 0.0:
        raise ValueError("zone_radius_m must be positive")
    accept_radius = zone_radius_m if acceptance_radius_m is None else float(acceptance_radius_m)
    if not accept_radius > 0.0:
        raise ValueError("acceptance_radius_m must be positive")
    mean = np.asarray(prior_mean_m, dtype=float).reshape(2)
    prior_cov = _validated_covariance(prior_cov_m2, "prior_cov_m2")
    meas_cov = _validated_covariance(measurement_cov_m2, "measurement_cov_m2")
    if min(zone_radius_m, accept_radius) / float(np.sqrt(np.linalg.eigvalsh(meas_cov)[1])) > 110.0:
        raise ValueError("the measurement's wider standard deviation is under 1/110 of the zone radius: the chord "
                         "integral is not resolved at this quadrature and the result would not be trustworthy")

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
    theta = (np.arange(n_theta) + 0.5) * (_TWO_PI / n_theta)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    def over_region(r_lo: float, r_hi: float, use: str) -> float:
        """Integral of the prior times `use` ('accept' | 'reject' | 'one') over r_lo <= |e| <= r_hi."""
        if not r_hi > r_lo:
            return 0.0
        edges = np.unique(np.concatenate([[r_lo, r_hi], [b for b in breakpoints if r_lo < b < r_hi]]))
        r, w_r = _composite_gauss_legendre(edges, n_per_panel)
        x = (r[:, None] * cos_t[None, :]).ravel()
        y = (r[:, None] * sin_t[None, :]).ravel()
        weight = (w_r[:, None] * r[:, None] * np.full(n_theta, _TWO_PI / n_theta)[None, :]).ravel() * prior_pdf(x, y)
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
