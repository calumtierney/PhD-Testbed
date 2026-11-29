"""The cell experiment scripts state their instrument model and marginal prior.

Why this file exists. The saved factory-cell results (results/cell_results*.json,
results/cell_sensitivity*.json) were computed with the sensor-noise-only tracker.
On 27 Nov 2026 the planning default became the NPL residual model, so a script that
inherited the default would have produced different numbers under the same file
name. The scripts now name the model (`--tracker`) and the marginal prior
(`--marginal-process`), default to what the saved files used, and add to the file
name for any other choice. These tests pin all three properties, and check that the
default still reproduces a saved layout's uncertainties exactly.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from instruments.laser_tracker import TRACKER_MODELS, LaserTracker, default_planning_tracker, planning_tracker
from planning.cell import DatumCellScorer, layout_poses
from planning.experiment import MARGINAL_CLUSTER
from viz import run_cell_experiment as rce
from viz import run_cell_sensitivity as rcs

RESULTS = Path(__file__).resolve().parent.parent / "results"


# -- the named instrument models ---------------------------------------------------------
def test_noise_only_is_the_step_1_instrument():
    assert planning_tracker("noise_only") == LaserTracker()


def test_npl_residual_is_the_planning_default():
    assert planning_tracker("npl_residual") == default_planning_tracker()


def test_a_floor_on_the_npl_model_is_deliberate_and_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tracker = planning_tracker("npl_residual", 2e-6)
    assert tracker.systematic_std_m == 2e-6 and tracker.geometric_params is not None


def test_an_unknown_model_is_refused():
    with pytest.raises(ValueError, match="tracker model"):
        planning_tracker("api_t3")
    assert TRACKER_MODELS == ("noise_only", "npl_residual")


# -- run_cell_experiment -----------------------------------------------------------------
@pytest.mark.parametrize("args, suffix", [
    (("datum", "minus_x_tip", True, "noise_only", "stress"), "_datum"),
    (("datum", "minus_x_tip", False, "noise_only", "stress"), "_datum_no_network"),
    (("anchor", "minus_x_tip", True, "noise_only", "stress"), ""),
    (("anchor", "plus_x_tip", True, "noise_only", "stress"), "_plus_x_tip"),
    (("datum", "minus_x_tip", True, "npl_residual", "stress"), "_datum_npl_residual"),
    (("datum", "minus_x_tip", False, "npl_residual", "stress"), "_datum_no_network_npl_residual"),
    (("datum", "minus_x_tip", True, "npl_residual", "typical"), "_datum_npl_residual_typical"),
])
def test_the_defaults_keep_the_saved_names_and_anything_else_adds_to_them(args, suffix):
    assert rce.output_suffix(*args) == suffix


def test_the_scenario_carries_the_named_tracker():
    _, noise = rce.build_scenario("minus_x_tip", True, "noise_only", "stress")
    _, npl = rce.build_scenario("minus_x_tip", True, "npl_residual", "stress")
    assert noise.tracker == LaserTracker()
    assert npl.tracker == default_planning_tracker()


def test_the_typical_process_replaces_only_the_marginal_prior():
    _, stress = rce.build_scenario("minus_x_tip", True, "noise_only", "stress")
    _, typical = rce.build_scenario("minus_x_tip", True, "noise_only", "typical")
    for name, a in stress.assignments.items():
        b = typical.assignments[name]
        if name.startswith("cluster2"):
            assert a.cluster.prior == MARGINAL_CLUSTER.prior
            assert (b.cluster.prior.mean_m, b.cluster.prior.std_m) == (10e-6, 10e-6)
            assert b.confidence == a.confidence
        else:
            assert b == a
    # same Cpk, 1.33, for both: (50 - 38) / (3 * 3) and (50 - 10) / (3 * 10)
    for prior in (MARGINAL_CLUSTER.prior, typical.assignments["cluster2_profile_0"].cluster.prior):
        assert (50e-6 - prior.mean_m) / (3 * prior.std_m) == pytest.approx(4 / 3, rel=1e-3)


def test_the_default_still_reproduces_a_saved_layout():
    """A saved datum-frame layout, rescored with the default (noise-only, stress)
    scenario, gives the uncertainties the file holds: the pinning changed nothing
    for the saved results."""
    saved = json.loads((RESULTS / "cell_results_datum.json").read_text())
    entry = saved["layouts"]["C|4"]
    track, scenario = rce.build_scenario("minus_x_tip", True, "noise_only", "stress")
    score = DatumCellScorer(scenario, require_all_characteristics=False).score(layout_poses(entry["stations"], scenario, track))
    names = [c.name for c in scenario.characteristics]
    np.testing.assert_allclose(score.u_m * 1e6, [entry["u_um"][n] for n in names], rtol=1e-9)


# -- run_cell_sensitivity ----------------------------------------------------------------
def test_the_sensitivity_file_names():
    assert rcs.output_path(rcs.DEFAULT_CASES, "noise_only").name == "cell_sensitivity.json"
    assert rcs.output_path(rcs.DEFAULT_CASES, "npl_residual").name == "cell_sensitivity_npl_residual.json"
    assert rcs.output_path(("centred_cpk1",), "npl_residual").name == "cell_sensitivity_centred_cpk1_npl_residual.json"


def test_every_sensitivity_case_uses_the_named_model_floor_cases_included():
    _, baseline, _ = rcs.build("baseline", "npl_residual")
    _, floor, _ = rcs.build("floor_2um", "npl_residual")
    _, noise_floor, _ = rcs.build("floor_2um", "noise_only")
    assert baseline.tracker == default_planning_tracker()
    assert floor.tracker.geometric_params is not None and floor.tracker.systematic_std_m == pytest.approx(2e-6)
    assert noise_floor.tracker == LaserTracker(systematic_std_m=2e-6)


# -- the summariser the paper's tables come from -----------------------------------------
def test_the_summariser_reproduces_the_saved_noise_only_table():
    """The numbers the earlier draft quoted (objectives at equal station count,
    stations to reach C's risk) come out of the saved file unchanged."""
    from viz.summarise_cell_results import risk_table, stations_to_reach

    table = risk_table(json.loads((RESULTS / "cell_results_datum.json").read_text()))
    assert [round(table[2][n], 3) for n in ("A0", "A1", "T", "C")] == [0.123, 0.118, 0.133, 0.034]
    assert table[4]["A1"] / table[4]["C"] == pytest.approx(2.99, abs=0.01)
    reach = stations_to_reach(table)
    first = reach[max(reach)]
    assert (first["A0"], first["A1"], first["C"]) == (5, 3, 2)
