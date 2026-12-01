"""A hole position is priced against its round zone in the planner (`planning.cell.RiskSurface`,
`planning.qif_cell`), not along one direction. The two-dimensional risk itself is tested in `test_decision_2d`;
here: the table reads it back correctly, the scorer supplies both sigmas, and the QIF cell uses them."""
import numpy as np
import pytest
from pathlib import Path

import planning.qif_cell as qif_cell_module
from interchange.qif import read_qif
from planning.cell import RiskObjective, RiskSurface, build_risk_surface, layout_poses
from planning.qif_cell import build_qif_cell, describe_layout, plan_qif_cell
from risk.decision_2d import Process2D

UM = 1e-6
SAMPLE = Path(__file__).resolve().parent.parent / "scenes" / "qif" / "SheetMetal_QIF_Results_6_samples.QIF"


@pytest.fixture(scope="module")
def surface():
    return build_risk_surface(Process2D.known(0.0, 12.5 * UM), 50 * UM)


def test_the_table_reproduces_a_direct_evaluation_on_and_between_its_nodes(surface):
    process, zone = Process2D.known(0.0, 12.5 * UM), 50 * UM
    rng = np.random.default_rng(3)
    for _ in range(6):
        u, q = float(np.exp(rng.uniform(np.log(1.5 * UM), np.log(100 * UM)))), float(rng.uniform(0.12, 1.0))
        r = process.risk(zone, np.diag([u * u, (q * u) ** 2]), fast=True)
        assert surface(u, q * u) == pytest.approx(r.pfa + r.pfr, rel=0.12)
    i, j = 7, 3                                          # exactly on a node: no interpolation error at all
    u, q = float(np.exp(surface.log_u_major_m[i])), float(surface.ratio[j])
    assert surface(u, q * u) == pytest.approx(float(np.exp(surface.log_risk[i, j])), rel=1e-12)


def test_risk_rises_with_either_sigma_and_a_missing_minor_sigma_is_the_pessimistic_circular_one(surface):
    assert surface(8 * UM, 2 * UM) < surface(8 * UM, 6 * UM) < surface(8 * UM, 8 * UM)
    assert surface(8 * UM, 4 * UM) < surface(16 * UM, 4 * UM)
    assert surface(8 * UM) == surface(8 * UM, 8 * UM) == surface(8 * UM, float("nan"))
    assert surface(8 * UM, 0.001 * UM) == surface(8 * UM, 0.1 * 8 * UM)   # more elongated than tabulated: priced as the most
    assert surface(float("nan"), 1 * UM) == surface.unmeasured


def test_the_unmeasured_risk_is_the_process_nonconformance(surface):
    assert surface.unmeasured == pytest.approx(np.exp(-8.0), rel=1e-4)    # R = 4 s, Rayleigh


@pytest.fixture(scope="module")
def cell_model_stations():
    """The sheet-metal sample with coarse tables (the real ones take minutes; the wiring is the same) and a feasible
    layout from a short search."""
    originals = qif_cell_module.build_risk_surface, qif_cell_module.build_risk_curve
    qif_cell_module.build_risk_surface = lambda proc, radius, workers=1: build_risk_surface(proc, radius, n_u=6, n_ratio=3)
    qif_cell_module.build_risk_curve = lambda prior, lo, hi, rule="simple": originals[1](prior, lo, hi, "simple", n_points=12)
    try:
        cell = build_qif_cell(read_qif(SAMPLE))
        model = cell.risk_model("best")
        plan = plan_qif_cell(cell, station_counts=(2,), objectives=("A1",), rule="simple", de=dict(maxiter=4, popsize=5, tol=1e-8, workers=1))
    finally:
        qif_cell_module.build_risk_surface, qif_cell_module.build_risk_curve = originals
    stations = [(s["s_m"], s["height_m"], s["segment"]) for s in plan["plans"]["A1|2"]["stations"]]
    return cell, model, stations


def test_the_four_holes_are_round_zone_characteristics_and_nothing_is_approximate(cell_model_stations):
    cell, _, _ = cell_model_stations
    holes = [p for p in cell.planned if p.kind == "Position"]
    assert len(holes) == 4 and all(p.round_zone_2d and not p.approximate for p in holes)
    assert not any(p.round_zone_2d for p in cell.planned if p.kind != "Position")
    assert set(cell.knowledge_2d) == {p.cluster for p in holes}
    process = cell.knowledge_2d[holes[0].cluster]
    assert process.dof == 5.0 and process.scale_m > 0
    assert any("two dimensions" in n for n in cell.notes)
    assert not any("judged in one dimension" in n for n in cell.notes)


def test_a_round_zone_is_a_surface_and_asking_for_the_best_rule_is_said_not_silent(cell_model_stations):
    cell, model, _ = cell_model_stations
    kinds = [type(c).__name__ for c in model.curves]
    assert kinds.count("RiskSurface") == 4 and kinds.count("RiskCurve") == len(cell.planned) - 4
    assert any("rule 'best' is not available" in n for n in model.notes)


def test_the_scorer_gives_both_sigmas_for_a_round_zone_and_none_for_a_profile(cell_model_stations):
    cell, _, stations = cell_model_stations
    score = cell.scorer().score(layout_poses(stations, cell.scenario, cell.track))
    assert score.feasible
    holes = np.array([p.kind == "Position" for p in cell.planned])
    assert np.all(np.isfinite(score.u_minor_m[holes])) and np.all(score.u_minor_m[holes] <= score.u_m[holes])
    assert np.all(np.isnan(score.u_minor_m[~holes]))


def test_describe_layout_reports_both_sigmas_and_prices_with_the_surface(cell_model_stations):
    cell, model, stations = cell_model_stations
    scorer = cell.scorer()
    score = scorer.score(layout_poses(stations, cell.scenario, cell.track))
    report = describe_layout(cell, stations, scorer, model)
    assert set(report["u_minor_um"]) == {p.name for p in cell.planned if p.kind == "Position"}
    assert report["total_risk"] == pytest.approx(model.total(score.u_m, score.u_minor_m))
    assert RiskObjective(model)(score) == pytest.approx(report["total_risk"])
    # the surface is what prices a hole: with the second sigma withheld the same layout costs at least as much
    assert model.total(score.u_m, None) >= model.total(score.u_m, score.u_minor_m)


def test_a_second_request_for_the_same_surface_is_the_remembered_one():
    process = Process2D.known(0.0, 12.5 * UM)
    assert build_risk_surface(process, 50 * UM) is build_risk_surface(process, 50 * UM)
