"""Two-dimensional decision risk for a round position zone (`risk.decision_2d`).

Every claim is checked against something independent: closed forms where the
problem has one (Rayleigh), and a seeded Monte Carlo where it has not. Units in
the cases are micrometres converted to metres, so the numbers read as a
metrologist would write them.
"""
import numpy as np
import pytest

from risk.decision import ProcessKnowledge
from risk.decision_2d import decision_risk_2d, disk_probability

UM = 1e-6


def cov(sigma_a_um, sigma_b_um, angle_rad=0.0):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rotation = np.array([[c, -s], [s, c]])
    return rotation @ np.diag([(sigma_a_um * UM) ** 2, (sigma_b_um * UM) ** 2]) @ rotation.T


def monte_carlo(zone_um, prior_mean_um, prior_cov, meas_cov, accept_um=None, n=2_000_000, seed=20240607):
    rng = np.random.default_rng(seed)
    accept_um = zone_um if accept_um is None else accept_um
    e = rng.multivariate_normal(np.array(prior_mean_um) * UM, prior_cov, size=n)
    m = e + rng.multivariate_normal([0.0, 0.0], meas_cov, size=n)
    bad = np.linalg.norm(e, axis=1) > zone_um * UM
    accepted = np.linalg.norm(m, axis=1) <= accept_um * UM
    return float(np.mean(bad & accepted)), float(np.mean(~bad & ~accepted))


def test_disk_probability_matches_rayleigh_cdf_for_a_centred_isotropic_error():
    # |eps| is Rayleigh when eps is circular and centred: P(|eps| <= A) = 1 - exp(-A^2 / 2 sigma^2)
    sigma, radius = 10 * UM, 25 * UM
    got = disk_probability(np.array([0.0]), np.array([0.0]), sigma, sigma, radius)[0]
    assert got == pytest.approx(1.0 - np.exp(-radius ** 2 / (2 * sigma ** 2)), abs=1e-10)


def test_disk_probability_is_symmetric_in_the_two_axes():
    centre = np.array([3 * UM]), np.array([-7 * UM])
    ab = disk_probability(centre[0], centre[1], 12 * UM, 4 * UM, 30 * UM)[0]
    ba = disk_probability(centre[1], centre[0], 4 * UM, 12 * UM, 30 * UM)[0]
    assert ab == pytest.approx(ba, abs=1e-12)


def test_nonconformance_is_the_rayleigh_tail_and_conformance_is_its_complement():
    # Cpk 1.33 in a round zone: R = 4 s, P(non-conforming) = exp(-R^2 / 2 s^2) = exp(-8)
    s = 12.5 * UM
    r = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(5, 5))
    assert r.nonconformance == pytest.approx(np.exp(-8.0), rel=1e-6)
    assert r.conformance == pytest.approx(1.0 - np.exp(-8.0), abs=1e-9)


def test_a_round_zone_is_about_five_times_riskier_than_the_one_dimensional_slab():
    """The reason this module exists. The slab (what planning.qif_cell used) at the same s and R."""
    s, zone = 12.5 * UM, 50 * UM
    round_zone = decision_risk_2d(zone, [0, 0], np.eye(2) * s ** 2, cov(5, 5)).nonconformance
    slab = ProcessKnowledge.known(0.0, s).nonconformance(-zone, zone)
    assert slab == pytest.approx(6.33e-5, rel=1e-2)       # 2 Q(4)
    assert 4.0 < round_zone / slab < 7.0


def test_a_good_instrument_risks_only_the_parts_near_the_zone_edge():
    """Not zero, and not small by accident: with a process this wide (Cpk ~1) many parts lie within a measurement
    error of the edge. Circular, centred process, circular error sigma, expanded about the edge: the radial density
    of the process is rho(r) = (r / s^2) exp(-r^2 / 2 s^2); a part at distance x outside the edge is accepted with
    probability P(eps > x) (normal), so
        PFA = rho sigma / sqrt(2 pi) + rho' sigma^2 / 4,   PFR = rho sigma / sqrt(2 pi) - rho' sigma^2 / 4."""
    s, zone, sigma = 17 * UM, 50 * UM, 0.5 * UM
    r = decision_risk_2d(zone, [0, 0], np.eye(2) * s ** 2, cov(0.5, 0.5))
    rho = zone / s ** 2 * np.exp(-zone ** 2 / (2 * s ** 2))
    drho = rho * (1.0 / zone - zone / s ** 2)
    assert r.pfa == pytest.approx(rho * sigma / np.sqrt(2 * np.pi) + drho * sigma ** 2 / 4.0, rel=0.02)
    assert r.pfr == pytest.approx(rho * sigma / np.sqrt(2 * np.pi) - drho * sigma ** 2 / 4.0, rel=0.02)


def test_the_small_error_expansion_agrees_with_the_chord_integral_where_both_are_valid():
    """Radius / sigma = 40 is the switch: just inside it the chord integral, just outside the boundary expansion."""
    from risk import decision_2d as d
    s_um, zone = 17, 50
    process_cov = np.eye(2) * (s_um * UM) ** 2
    for sigma_wide, sigma_narrow in ((1.2, 0.4), (1.2, 1.2)):
        meas = cov(sigma_wide, sigma_narrow)
        chord = decision_risk_2d(zone * UM, [0, 0], process_cov, meas, n_per_panel=6, n_theta=16)        # ratio 41.7: expansion
        original = d._BOUNDARY_LAYER_RATIO
        d._BOUNDARY_LAYER_RATIO = 1e9                                                                   # force the chord integral
        try:
            exact = decision_risk_2d(zone * UM, [0, 0], process_cov, meas, n_per_panel=12, n_theta=64)
        finally:
            d._BOUNDARY_LAYER_RATIO = original
        assert chord.pfa == pytest.approx(exact.pfa, rel=3e-3) and chord.pfr == pytest.approx(exact.pfr, rel=3e-3)


def test_a_realistic_hole_zone_and_a_good_tracker_match_a_one_dimensional_edge_integral():
    """+-625 um zone, tracker 5 um (radius / sigma = 125). Circular, centred process and circular error: only the
    radial error matters to first order, so PFA = int rho(R + x) P(eps > x) dx and PFR = int rho(R - x) P(eps > x) dx
    with rho the process's radial density. (A Taylor expansion of rho is not enough here: it falls by e per 19 um and
    the tracker is 5 um, so the integral is done, not expanded.) The tangential error lengthens the measured radius by
    eps_t^2 / (2 r) on average, which moves the edge by sigma^2 / 2R = 0.02 um: 0.5-1 % of these tiny risks, kept."""
    from scipy.integrate import quad
    from scipy.special import ndtr
    zone, s, sigma = 625.0, 108.0, 5.0                      # micrometres
    rho = lambda r: r / s ** 2 * np.exp(-r ** 2 / (2 * s ** 2))
    shift = lambda r: sigma ** 2 / (2 * r)
    pfa, _ = quad(lambda x: rho(zone + x) * ndtr(-(x + shift(zone + x)) / sigma), 0, 12 * sigma, epsabs=0, epsrel=1e-10)
    pfr, _ = quad(lambda x: rho(zone - x) * ndtr(-(x - shift(zone - x)) / sigma), 0, 12 * sigma, epsabs=0, epsrel=1e-10)
    r = decision_risk_2d(zone * UM, [0, 0], np.eye(2) * (s * UM) ** 2, cov(5, 5))
    assert r.pfa == pytest.approx(pfa, rel=1e-3) and r.pfr == pytest.approx(pfr, rel=1e-3)


def test_risk_with_a_hopeless_instrument_is_the_loss_of_every_conforming_part():
    s = 17 * UM
    # an instrument far worse than the zone accepts almost nothing: PFA -> 0, PFR -> P(conforming)
    bad = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(2000, 2000))
    assert bad.pfa < 1e-3 and bad.pfr == pytest.approx(bad.conformance, abs=2e-2)


@pytest.mark.parametrize("label, zone, mean, prior, meas, accept", [
    ("circular process, anisotropic tracker", 50, [0, 0], cov(17, 17), cov(25, 8), None),
    ("tracker rotated 40 degrees", 50, [0, 0], cov(17, 17), cov(25, 8, np.deg2rad(40)), None),
    ("biased process, tracker long axis across the bias", 50, [14, 0], cov(15, 15), cov(25, 8, np.deg2rad(90)), None),
    ("biased process, tracker long axis along the bias", 50, [14, 0], cov(15, 15), cov(25, 8, 0.0), None),
    ("elliptical process, rotated tracker", 50, [6, -9], cov(20, 9, np.deg2rad(25)), cov(22, 7, np.deg2rad(-30)), None),
    ("guard band (accept inside 40 um)", 50, [0, 0], cov(17, 17), cov(25, 8), 40.0),
])
def test_matches_a_seeded_monte_carlo(label, zone, mean, prior, meas, accept):
    r = decision_risk_2d(zone * UM, np.array(mean) * UM, prior, meas, None if accept is None else accept * UM)
    mc_pfa, mc_pfr = monte_carlo(zone, mean, prior, meas, accept)
    n = 2_000_000
    for name, got, want in (("PFA", r.pfa, mc_pfa), ("PFR", r.pfr, mc_pfr)):
        standard_error = np.sqrt(max(want, 1.0 / n) / n)
        assert abs(got - want) < 4.5 * standard_error, f"{label}: {name} {got:.5f} vs Monte Carlo {want:.5f}"
    assert r.pfa + r.pfr > 1e-3  # the case is not so easy that agreement means nothing


def test_rotating_the_measurement_ellipse_changes_nothing_for_a_centred_circular_process():
    s = 15 * UM
    base = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(24, 6))
    for angle in (0.3, 1.1, 2.0):
        turned = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(24, 6, angle))
        assert turned.pfa == pytest.approx(base.pfa, rel=1e-6) and turned.pfr == pytest.approx(base.pfr, rel=1e-6)


def test_the_ellipse_orientation_matters_once_the_process_is_biased():
    """A process drifting in x is hurt more when the tracker's long axis lies along the drift than across it,
    or the other way round: either way the two must differ, and the angle must be kept."""
    mean, prior = np.array([20 * UM, 0.0]), np.eye(2) * (12 * UM) ** 2
    along = decision_risk_2d(50 * UM, mean, prior, cov(25, 6, 0.0))
    across = decision_risk_2d(50 * UM, mean, prior, cov(25, 6, np.pi / 2))
    assert abs(along.pfa + along.pfr - across.pfa - across.pfr) > 1e-3


def test_rotating_the_whole_problem_changes_nothing():
    mean, prior, meas = np.array([9 * UM, -4 * UM]), cov(18, 10, 0.4), cov(22, 7, -0.2)
    base = decision_risk_2d(50 * UM, mean, prior, meas)
    a = 0.9
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    turned = decision_risk_2d(50 * UM, rot @ mean, rot @ prior @ rot.T, rot @ meas @ rot.T)
    assert turned.pfa == pytest.approx(base.pfa, rel=1e-6) and turned.pfr == pytest.approx(base.pfr, rel=1e-6)


def test_risk_rises_with_either_standard_deviation():
    s = 17 * UM
    prior = np.eye(2) * s ** 2
    base = decision_risk_2d(50 * UM, [0, 0], prior, cov(15, 8))
    for worse in (cov(25, 8), cov(15, 16)):
        got = decision_risk_2d(50 * UM, [0, 0], prior, worse)
        assert got.pfa + got.pfr > base.pfa + base.pfr


def test_the_quadrature_is_converged():
    mean, prior, meas = np.array([9 * UM, -4 * UM]), cov(18, 10, 0.4), cov(22, 7, -0.2)
    coarse = decision_risk_2d(50 * UM, mean, prior, meas)
    fine = decision_risk_2d(50 * UM, mean, prior, meas, n_per_panel=20, n_theta=160)
    assert coarse.pfa == pytest.approx(fine.pfa, abs=1e-8) and coarse.pfr == pytest.approx(fine.pfr, abs=1e-8)


def test_a_tiny_pfa_keeps_its_relative_accuracy():
    """PFA is integrated over the non-conforming region directly, not as accept - (accept and conform)."""
    s = 8 * UM  # Cpk ~2: nonconformance exp(-R^2/2s^2) = exp(-19.5) ~ 3e-9
    r = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(8, 3))
    assert 0.0 < r.pfa < r.nonconformance < 1e-7


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.array([[1.0, 2.0], [0.0, 1.0]]), np.eye(3)])
def test_a_bad_covariance_is_refused(bad):
    with pytest.raises(ValueError):
        decision_risk_2d(50 * UM, [0, 0], np.eye(2) * (10 * UM) ** 2, bad)


# -- Student-t process (a process known from a few builds) -------------------------------------------
@pytest.mark.parametrize("nu", [3, 5, 10, 30])
def test_student_t_process_nonconformance_is_the_closed_form_tail(nu):
    """Centred, circular bivariate t: P(|e| > R) = (1 + R^2 / (nu tau^2))^(-nu/2)."""
    tau, zone = 12.5 * UM, 50 * UM
    r = decision_risk_2d(zone, [0, 0], np.eye(2) * tau ** 2, cov(20, 6), prior_dof=nu, n_per_panel=6, n_theta=16)
    assert r.nonconformance == pytest.approx((1 + zone ** 2 / (nu * tau ** 2)) ** (-nu / 2), rel=1e-3)
    assert r.conformance + r.nonconformance == pytest.approx(1.0, abs=1e-9)


def test_a_large_dof_is_the_gaussian_process():
    s = 12.5 * UM
    gauss = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(20, 6), n_per_panel=6, n_theta=16)
    near = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(20, 6), prior_dof=5000, n_per_panel=6, n_theta=16)
    assert near.pfa == pytest.approx(gauss.pfa, rel=0.02) and near.pfr == pytest.approx(gauss.pfr, rel=0.02)
    # and a hundred degrees of freedom are NOT yet Gaussian in the tail (a 4-sigma zone): the quadrature must not hide that
    hundred = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(20, 6), prior_dof=100, n_per_panel=6, n_theta=16)
    assert hundred.nonconformance == pytest.approx((1 + (50 / 12.5) ** 2 / 100) ** (-50.0), rel=1e-3)
    assert hundred.nonconformance > 1.3 * gauss.nonconformance


def test_few_builds_make_a_round_zone_far_riskier_than_a_known_process():
    """The reason the t matters: the same centre and scale, 5 degrees of freedom, hugely more unmeasured risk."""
    s = 12.5 * UM
    known = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(8, 3), n_per_panel=6, n_theta=16)
    few = decision_risk_2d(50 * UM, [0, 0], np.eye(2) * s ** 2, cov(8, 3), prior_dof=5, n_per_panel=6, n_theta=16)
    assert few.nonconformance > 50 * known.nonconformance
    assert few.pfa > 10 * known.pfa


def test_student_t_matches_a_seeded_monte_carlo():
    nu, zone, mean_um = 6.0, 50.0, np.array([7.0, -3.0])
    prior_scale, meas = cov(14, 14), cov(22, 7, np.deg2rad(35))
    n = 2_000_000
    rng = np.random.default_rng(7)
    w = rng.gamma(nu / 2.0, 2.0 / nu, size=n)
    e = mean_um * UM + rng.multivariate_normal([0, 0], prior_scale, size=n) / np.sqrt(w)[:, None]
    m = e + rng.multivariate_normal([0, 0], meas, size=n)
    bad, accepted = np.linalg.norm(e, axis=1) > zone * UM, np.linalg.norm(m, axis=1) <= zone * UM
    r = decision_risk_2d(zone * UM, mean_um * UM, prior_scale, meas, prior_dof=nu)
    for got, want in ((r.pfa, np.mean(bad & accepted)), (r.pfr, np.mean(~bad & ~accepted))):
        assert abs(got - want) < 4.5 * np.sqrt(want / n)


def test_a_bad_dof_is_refused():
    with pytest.raises(ValueError, match="prior_dof"):
        decision_risk_2d(50 * UM, [0, 0], np.eye(2) * (12 * UM) ** 2, cov(8, 3), prior_dof=0.0)


# -- a biased process is a narrow wedge in angle (found by the review's independent Monte Carlo) ----------------
@pytest.mark.parametrize("settings", [dict(), dict(n_per_panel=6, n_theta=16)])
@pytest.mark.parametrize("dof", [None, 5.0])
def test_a_process_biased_close_to_the_zone_edge_matches_monte_carlo_even_at_the_coarse_setting(settings, dof):
    """The sheet-metal sample's holes: mean offset 0.91 of the zone radius, spread 0.17 of the offset. A coarse
    periodic angle grid stepped over this wedge and reported a PFR 14 % low."""
    zone, bias, scale = 625.0, 569.0, 108.0
    meas = cov(9, 4, np.deg2rad(20))
    n = 3_000_000
    rng = np.random.default_rng(11)
    spread = scale * UM * np.ones((n, 1))
    if dof is not None:
        spread = spread / np.sqrt(rng.gamma(dof / 2.0, 2.0 / dof, size=(n, 1)))
    e = np.array([bias * UM, 0.0]) + spread * rng.standard_normal((n, 2))
    m = e + rng.multivariate_normal([0, 0], meas, size=n)
    bad, accepted = np.linalg.norm(e, axis=1) > zone * UM, np.linalg.norm(m, axis=1) <= zone * UM
    r = decision_risk_2d(zone * UM, [bias * UM, 0.0], np.eye(2) * (scale * UM) ** 2, meas, prior_dof=dof,
                         **({"n_mixture": 24, **settings} if dof is not None else settings))
    for got, want in ((r.pfa, np.mean(bad & accepted)), (r.pfr, np.mean(~bad & ~accepted))):
        assert abs(got - want) < 4.5 * np.sqrt(max(want, 1e-7) / n)
