"""The plan review prices a hole's round zone in two dimensions, says so, and checks it independently."""
from pathlib import Path

import numpy as np
import pytest

import planning.qif_cell as qif_cell_module
from planning.cell import build_risk_surface
from review.core import build_context, review_with_context
from review.demo import demo_plan
from review.scene import ReviewScene
from review.settings import ReviewSettings
from review.verify import check_review

SAMPLE = Path(__file__).resolve().parent.parent / "scenes" / "qif" / "SheetMetal_QIF_Results_6_samples.QIF"


@pytest.fixture(scope="module")
def reviewed():
    """The sheet-metal sample reviewed with coarse tables (the real ones take minutes; the wiring is the same)."""
    original = qif_cell_module.build_risk_surface
    qif_cell_module.build_risk_surface = lambda proc, radius, workers=1: build_risk_surface(proc, radius, n_u=8, n_ratio=3)
    try:
        scene = ReviewScene.from_qif_bytes(SAMPLE.read_bytes(), "sample")
        settings = ReviewSettings(tracker_model="noise_only")
        context = build_context(scene, settings)
        plan = demo_plan(scene, n_stations=3)
        review = review_with_context(context, plan)
    finally:
        qif_cell_module.build_risk_surface = original
    return scene, context, plan, review


def test_holes_are_round_zone_rows_with_both_sigmas(reviewed):
    scene, context, plan, review = reviewed
    assert review.feasible
    holes = [r for r in review.characteristics if r["kind"] == "Position"]
    assert len(holes) == 4 and all(r["round_zone"] for r in holes)
    for r in holes:
        assert r["measured"] and 0.0 < r["u_minor_um"] <= r["u_um"]
        assert r["acceptance_um"] == pytest.approx([-r["tolerance_half_um"], r["tolerance_half_um"]])
        assert "round zone" in r["acceptance_note"]
    assert not any(r["round_zone"] for r in review.characteristics if r["kind"] != "Position")


def test_the_exact_and_the_tabulated_risks_are_both_reported_for_a_hole(reviewed):
    _, _, _, review = reviewed
    for r in (r for r in review.characteristics if r["round_zone"]):
        assert r["risk_exact"] == pytest.approx(r["pfa"] + r["pfr"]) and r["risk"] >= 0.0


def test_the_independent_two_dimensional_monte_carlo_agrees_with_the_reviewed_hole_risks(reviewed):
    scene, context, plan, review = reviewed
    checks = check_review(context, plan, review, n_parts=400_000)
    round_checks = [c for c in checks if "round zone" in c.name]
    assert len(round_checks) == 8                               # PFA and PFR for each of four holes
    assert all(c.passed for c in round_checks), [c for c in round_checks if not c.passed]
    assert all(c.passed for c in checks), [c.name for c in checks if not c.passed]


def test_the_review_says_which_rule_it_could_not_honour():
    original = qif_cell_module.build_risk_surface, qif_cell_module.build_risk_curve
    qif_cell_module.build_risk_surface = lambda proc, radius, workers=1: build_risk_surface(proc, radius, n_u=6, n_ratio=3)
    qif_cell_module.build_risk_curve = lambda prior, lo, hi, rule="simple": original[1](prior, lo, hi, "simple", n_points=12)
    try:
        scene = ReviewScene.from_qif_bytes(SAMPLE.read_bytes(), "sample")
        context = build_context(scene, ReviewSettings(tracker_model="noise_only", decision_rule="best"))
    finally:
        qif_cell_module.build_risk_surface, qif_cell_module.build_risk_curve = original
    assert any("rule 'best' is not available" in n for n in context.provenance["risk_model_notes"])
