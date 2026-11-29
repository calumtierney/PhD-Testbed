"""Does the factory-cell result survive changes to what was assumed?

    python -m viz.run_cell_sensitivity        # about 40 min on 4 cores

The main experiment (`viz.run_cell_experiment --frame datum`) found that, with a
reference network and uncertainty referenced to the part's datums, the plan that
minimises decision risk (objective C) carries about a third of the risk of the
plan that minimises summed uncertainty along the tolerances (A1) at the same
number of stations. That is one configuration. This repeats the comparison of
A0, A1 and C at 2-5 stations with one assumption changed at a time:

  floor_1um, floor_2um, floor_4um   an isotropic uncertainty no placement can
        reduce, added to every point (`LaserTracker.systematic_std_m`). The
        sensor model has none; CLAUDE.md §4c records an SMR nest repeatability
        of about 4 um as a *distribution width*, so the standard deviation it
        implies is not known and a range is run.
  tol_25um, tol_100um               the tolerance, priors scaled so Cpk is kept.
  centred_marginal                  the marginal cluster centred with a wide
        spread (mean 0, std 12.5 um: the same Cpk 1.33 as the offset one).
  centred_cpk1                      the marginal cluster centred and only just
        capable: mean 0, std 16.7 um (Cpk 1.0).
  residual_offset_10um              a calibrated process with a small residual
        offset: mean 10 um, std 10 um (Cpk 1.33).
  anchor_frame                      is not here: see results/cell_results.json.

`--cases name ...` runs only those cases and writes
results/cell_sensitivity_<names>.json, leaving the full file untouched.

`--tracker` names the instrument model (`instruments.laser_tracker.planning_tracker`),
applied to every case, the floor cases included (floor added to that model). It
defaults to "noise_only", what results/cell_sensitivity*.json were computed with;
"npl_residual" writes `_npl_residual` files. It is recorded in the JSON.

For each case and station count it records each objective's best layout, its
uncertainties and its total risk (simple acceptance, process known: objective
C's own measure), and the station count each objective needs to reach a set of
risk targets. Writes results/cell_sensitivity.json.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from instruments.laser_tracker import TRACKER_MODELS, planning_tracker
from planning.cell import DatumCellScorer, factory_cell_scenario, layout_poses, search_cell_layout, standard_objectives
from planning.experiment import LONG_PART_GA_HEIGHT_BOUNDS_M, long_part_track, with_marginal_prior
from planning.track_experiment import with_tolerance
from risk.jcgm106 import ProcessPrior

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "cell_sensitivity.json"
COUNTS = (2, 3, 4, 5)
NAMES = ("A0", "A1", "C")
DE = dict(seed=0, maxiter=150, popsize=25, tol=1e-8, workers=1)
CASES = ("baseline", "floor_1um", "floor_2um", "floor_4um", "tol_25um", "tol_100um", "centred_marginal",
         "centred_cpk1", "residual_offset_10um")
DEFAULT_CASES = CASES[:7]  # the set results/cell_sensitivity.json holds
_CACHE = {}


def build(case, tracker_model):
    """The cell for one case under one instrument model. The model is passed with
    every job, not held in a module global, so worker processes started fresh
    (Windows, macOS) build the same instrument as the parent."""
    key = (case, tracker_model)
    if key not in _CACHE:
        track = long_part_track()
        scenario = factory_cell_scenario(track=track, tracker=planning_tracker(tracker_model))
        if case.startswith("floor_"):
            scenario = replace(scenario, tracker=planning_tracker(tracker_model, float(case[6:-2]) * 1e-6))
        elif case.startswith("tol_"):
            scenario = with_tolerance(scenario, float(case[4:-2]) * 1e-6)
        elif case == "centred_marginal":
            scenario = with_marginal_prior(scenario, ProcessPrior(mean_m=0.0, std_m=12.5e-6))
        elif case == "centred_cpk1":
            scenario = with_marginal_prior(scenario, ProcessPrior(mean_m=0.0, std_m=50e-6 / 3.0))
        elif case == "residual_offset_10um":
            scenario = with_marginal_prior(scenario, ProcessPrior(mean_m=10e-6, std_m=10e-6))
        _CACHE[key] = (track, scenario, standard_objectives(scenario))
    return _CACHE[key]


def run_job(job):
    case, tracker_model, name, k, seeds = job
    track, scenario, objectives = build(case, tracker_model)
    start = time.time()
    result = search_cell_layout(DatumCellScorer(scenario), objectives[name], track, k, LONG_PART_GA_HEIGHT_BOUNDS_M,
                                seed_stations=seeds, **DE)
    return case, name, k, [list(s) for s in result.stations], result.value, time.time() - start


def output_path(cases, tracker_model):
    """The saved names for the default model; `_<model>` added for any other, so a
    rerun never overwrites the noise-only files."""
    stem = "cell_sensitivity" if cases == DEFAULT_CASES else f"cell_sensitivity_{'_'.join(cases)}"
    if tracker_model != "noise_only":
        stem += f"_{tracker_model}"
    return RESULTS_PATH.with_name(stem + ".json")


def describe(case, stations, tracker_model):
    track, scenario, objectives = build(case, tracker_model)
    score = DatumCellScorer(scenario).score(layout_poses(stations, scenario, track))
    return {"stations": stations, "u_um": (score.u_m * 1e6).tolist(), "n_shots": score.n_shots,
            "objective_values": {n: float(objectives[n](score)) for n in NAMES}}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(DEFAULT_CASES))
    parser.add_argument("--tracker", choices=TRACKER_MODELS, default="noise_only",
                        help="instrument model for every case (default noise_only: what the saved results used)")
    args = parser.parse_args()
    cases = tuple(args.cases)
    tm = args.tracker
    path = output_path(cases, tm)
    layouts = {}
    with Pool(4) as pool:
        jobs = [(case, tm, name, k, None) for case in cases for k in COUNTS for name in NAMES]
        for case, name, k, stations, value, seconds in pool.imap_unordered(run_job, jobs):
            layouts[(case, name, k)] = stations
            print(f"[{case} {name} k={k}] {value:.4g} ({seconds:.0f} s)", flush=True)
        # one seeded re-run wherever another objective's layout beats an objective under its own measure
        again = []
        for case in cases:
            for k in COUNTS:
                known = [layouts[(case, n, k)] for n in NAMES if layouts.get((case, n, k))]
                values = [describe(case, s, tm)["objective_values"] for s in known]
                for name in NAMES:
                    own = describe(case, layouts[(case, name, k)], tm)["objective_values"][name]
                    if min(v[name] for v in values) < own * (1 - 1e-3):
                        again.append((case, tm, name, k, known))
        for case, name, k, stations, value, seconds in pool.imap_unordered(run_job, again):
            candidates = [stations] + [layouts[(case, n, k)] for n in NAMES]
            layouts[(case, name, k)] = min(candidates, key=lambda s: describe(case, s, tm)["objective_values"][name])
            print(f"[{case} {name} k={k}] re-run seeded ({seconds:.0f} s)", flush=True)

    results = {"de": DE, "counts": list(COUNTS), "tracker_model": tm, "cases": {}}
    for case in cases:
        entry = {"layouts": {f"{name}|{k}": describe(case, layouts[(case, name, k)], tm) for name in NAMES for k in COUNTS}}
        risk = {name: {k: entry["layouts"][f"{name}|{k}"]["objective_values"]["C"] for k in COUNTS} for name in NAMES}
        entry["risk_by_objective_and_count"] = risk
        entry["risk_ratio_to_C"] = {name: {k: risk[name][k] / risk["C"][k] for k in COUNTS} for name in ("A0", "A1")}
        targets = sorted({risk["C"][k] for k in COUNTS[:-1]}, reverse=True)  # what C achieves with 2, 3 and 4 stations
        entry["stations_to_reach"] = {
            f"{t:.4g}": {name: next((k for k in COUNTS if risk[name][k] <= t * (1 + 1e-9)), None) for name in NAMES} for t in targets
        }
        results["cases"][case] = entry
        print(case, "risk ratio A1/C:", {k: round(v, 2) for k, v in entry["risk_ratio_to_C"]["A1"].items()},
              "stations to reach:", entry["stations_to_reach"], flush=True)
    path.write_text(json.dumps(results, indent=1, default=float))
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
