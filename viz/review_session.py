"""What a plan-review front end does, with no UI toolkit in it.

`viz/plan_review_tab.py` (Streamlit) and `viz/qt/` (Qt Widgets) are both thin layers over `src/review`. The decisions that are not
widgets -- how a scene is built from a file and a few choices, how a nest list is read, what must be chosen before a run, what a run
calls and logs, how the results are laid out as tables -- live here, so they are tested without a display and a second front end does
not re-decide them. Nothing here imports Streamlit, Qt or draws a figure (figures are drawn by `viz.review_figures`, on the main
thread, from what a run returns). Runs offline: files are read in memory and never copied.

The Streamlit tab still carries its own copy of the run logic (it predates this module); moving it onto this one is a refactor of a
working, tested tab and has not been done.
"""
import csv
import io
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from interchange.plan_file import PlanFile
from review.core import PlanReview, build_context, compare_plans, format_comparison, review_with_context
from review.counterparts import algorithm_counterparts
from review.export import bundle_json, comparison_bundle
from review.log import ReviewLog
from review.scene import ReviewScene
from review.settings import ReviewSettings

ROLES = ("engineer", "metrologist", "planner", "researcher", "other")
UNIT_TO_METRES = {"m": 1.0, "mm": 1e-3, "um": 1e-6}
Progress = Callable[[float, str], None]


# -- scenes ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SceneSpec:
    """Everything a scene is built from. `source` is "factory" or "qif"."""

    source: str = "factory"
    marginal_process: str = "typical"                  # factory only: "typical" or "stress"
    qif_bytes: Optional[bytes] = None
    qif_name: str = ""
    stl_bytes: Optional[bytes] = None
    stl_metres_per_unit: Optional[float] = None
    scope_id: Optional[str] = None
    up_axis: str = "z"
    alignment: str = "auto"
    nests_m: Optional[Tuple[Tuple[float, float, float], ...]] = None            # the cell's real reference nests, cell frame
    nest_normals: Optional[Tuple[Tuple[float, float, float], ...]] = None
    cluster_overrides: Tuple[Tuple[str, str], ...] = ()                        # (QIF characteristic id, cluster label)


def build_scene(spec: SceneSpec) -> ReviewScene:
    """The scene `spec` describes. Raises what `ReviewScene` raises (`SceneError`, `QifError`, `ValueError`) with its message."""
    if spec.source == "factory":
        return ReviewScene.from_factory_cell(marginal_process=spec.marginal_process)
    if spec.source != "qif":
        raise ValueError(f"source must be 'factory' or 'qif', got {spec.source!r}")
    if spec.qif_bytes is None:
        raise ValueError("no QIF file chosen")
    return ReviewScene.from_qif_bytes(
        spec.qif_bytes, spec.qif_name or "QIF file", spec.stl_bytes, spec.stl_metres_per_unit or None, spec.scope_id, spec.up_axis, spec.alignment,
        reference_nests_m=None if spec.nests_m is None else np.array(spec.nests_m, dtype=float),
        reference_nest_normals=None if spec.nest_normals is None else np.array(spec.nest_normals, dtype=float),
        cluster_overrides=dict(spec.cluster_overrides) or None)


def parse_nests_csv(text: str, unit: str = "m") -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """The cell's reference nests from CSV text: columns x, y, z (cell frame) and optionally nx, ny, nz (the direction each nest faces).
    A header row, blank lines and `#` comments are skipped; `unit` is "m", "mm" or "um" for the coordinates. Returns (points_m, normals or
    None). Every row must have 3 or 6 numbers, all rows the same count; anything else is an error naming the line, not guessed at."""
    if unit not in UNIT_TO_METRES:
        raise ValueError(f"unit must be one of {sorted(UNIT_TO_METRES)}, got {unit!r}")
    rows: List[List[float]] = []
    for line_number, row in enumerate(csv.reader(io.StringIO(text)), start=1):
        cells = [c.strip() for c in row if c.strip() != ""]
        if not cells or cells[0].startswith("#"):
            continue
        try:
            rows.append([float(c) for c in cells])
        except ValueError:
            if not rows and line_number <= 2:
                continue                                  # a header row
            raise ValueError(f"line {line_number}: not numbers: {', '.join(cells)}") from None
        if len(rows[-1]) not in (3, 6):
            raise ValueError(f"line {line_number}: {len(rows[-1])} numbers; each nest needs x, y, z (and optionally nx, ny, nz)")
    if not rows:
        raise ValueError("no nests found in the file")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("some rows give facing directions and some do not")
    data = np.array(rows, dtype=float)
    if not np.all(np.isfinite(data)):
        raise ValueError("a coordinate is not finite")
    points = data[:, :3] * UNIT_TO_METRES[unit]
    return points, (data[:, 3:6] if data.shape[1] == 6 else None)


def scene_tables(scene: ReviewScene) -> Dict[str, Any]:
    """What was read from the file and what was not, for display: the planned characteristics (with the tolerance type, the zone it is priced
    as, the cluster) and the skipped ones with their reasons. The built-in cell has no file, so only its characteristics."""
    if scene.kind == "qif" and scene.qif_cell is not None:
        cell = scene.qif_cell
        planned = [{"id": p.qif_id, "name": p.name, "type": p.kind, "tolerance_half_um": p.tolerance_half_width_m * 1e6,
                    "priced_as": ("round zone, two dimensions" if p.round_zone_2d else
                                  "one dimension, approximate" if p.approximate else "one direction (profile)"),
                    "cluster": p.cluster} for p in cell.planned]
        return {"planned": planned, "skipped": [{"name": n, "reason": r} for n, r in cell.skipped]}
    planned = [{"id": "", "name": n, "type": k, "tolerance_half_um": float("nan"), "priced_as": "built-in cell", "cluster": c}
               for n, k, c in zip(scene.characteristic_names, scene.characteristic_kinds, scene.clusters)]
    return {"planned": planned, "skipped": []}


# -- what must be chosen -----------------------------------------------------------------------------------
def missing_requirements(settings: Optional[ReviewSettings], role: Optional[str], plans: Sequence[PlanFile],
                         counterpart_objectives: Optional[Sequence[str]] = None, scene_ready: bool = True) -> List[str]:
    """What is still to be chosen before a run, in the order a person would do it. The instrument model and the role have no default."""
    missing = []
    if not scene_ready:
        missing.append("build a scene")
    if settings is None:
        missing.append("choose the instrument model")
    if role is None:
        missing.append("choose your role")
    if not plans:
        missing.append("add a plan")
    if counterpart_objectives is not None and not counterpart_objectives:
        missing.append("choose at least one objective")
    return missing


# -- running ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CounterpartConfig:
    target: int
    objectives: Tuple[str, ...]
    maxiter: int = 60
    popsize: int = 15
    seed: int = 0


class ContextCache:
    """Scorers and risk models are slow to build (minutes for the conformance-probability rule and for a round-zone table) and are the same
    for every plan under one scene and settings: build once, keep."""

    def __init__(self):
        self._store: Dict[Tuple[str, str], Any] = {}

    def get(self, scene: ReviewScene, settings: ReviewSettings):
        key = (scene.scene_hash(), repr(sorted(settings.to_dict().items())))
        if key not in self._store:
            self._store[key] = build_context(scene, settings)
        return self._store[key]


@dataclass
class ReviewRun:
    """What a run returns: plain data, plus the review objects the figures and the explainer are drawn from."""

    comparison: Dict[str, Any]
    text: str
    bundle_json: str
    reviews: List[PlanReview]
    plans: List[PlanFile]
    not_found: List[str]
    log_path: str
    n_logged: int
    role: str
    name: Optional[str]
    log_names: bool
    labels: Dict[str, str]
    settings_json: str
    notes: List[str] = field(default_factory=list)


def run_review(scene: ReviewScene, settings: ReviewSettings, plans: Sequence[PlanFile], role: str, name: Optional[str], log_names: bool,
               counterparts: Optional[CounterpartConfig] = None, cache: Optional[ContextCache] = None, progress: Optional[Progress] = None,
               log_dir=None) -> ReviewRun:
    """Review `plans` under one context, search algorithm counterparts if asked, compare, and log. The same calls, in the same order, as the
    Streamlit tab; `progress(fraction, text)` is told how far it has got. Raises `LogError` (before anything is computed) if the log
    directory is not allowed."""
    note = progress or (lambda fraction, text: None)
    if counterparts is not None:
        settings = ReviewSettings.from_dict({**settings.to_dict(), "de_maxiter": counterparts.maxiter, "de_popsize": counterparts.popsize,
                                             "seed": counterparts.seed})
    log = ReviewLog(log_dir, role, name, log_names)
    note(0.0, "Building the scorer and the risk model (the 'best' rule and a round-zone table take minutes) ...")
    context = (cache or ContextCache()).get(scene, settings)
    note(0.1, "Reviewing the plans ...")
    reviews = [review_with_context(context, p) for p in plans]
    found, not_found, search = (), (), {}
    if counterparts is not None:
        def inner(done: int, total: int, label: str) -> None:
            note(0.15 + 0.75 * min(done / max(total, 1), 1.0), f"Searching algorithm plans: {label} ({done}/{total})")
        result = algorithm_counterparts(scene, plans[counterparts.target], settings, context=context, objectives=counterparts.objectives, progress=inner)
        found, not_found, search = result.counterparts, result.not_found, result.search
        reviews += [c.review for c in found]
    note(0.92, "Comparing and writing the log ...")
    comparison = compare_plans(reviews)
    records = log.log_session(scene, settings, reviews, comparison, found, search)
    bundle = comparison_bundle(comparison, reviews, found, search, not_found)
    note(1.0, "Done")
    return ReviewRun(
        comparison=comparison, text=format_comparison(comparison), bundle_json=bundle_json(bundle), reviews=reviews,
        plans=list(plans) + [c.plan for c in found], not_found=list(not_found), log_path=str(log.path), n_logged=len(records), role=role, name=name,
        log_names=log_names, labels={row["plan_hash"]: f"#{row['label']} {row['name']}" for row in comparison["rows"]},
        settings_json=__import__("json").dumps(settings.to_dict(), sort_keys=True), notes=list(getattr(context.risk_model, "notes", ())))


def record_sign_off(run: ReviewRun, chosen_plan_hash: Optional[str], reason: str, log_dir=None) -> Dict[str, Any]:
    """Log the reviewer's choice (None: none of the plans is acceptable) and why. Refuses an empty reason."""
    if not reason.strip():
        raise ValueError("give a reason")
    return ReviewLog(log_dir, run.role, run.name, run.log_names).log_sign_off(run.comparison, chosen_plan_hash, reason)


# -- results as tables -------------------------------------------------------------------------------------------
def _fmt(value: Optional[float], spec: str) -> str:
    return "-" if value is None else format(value, spec)


def comparison_table(comparison: Dict[str, Any]) -> Tuple[List[str], List[List[str]]]:
    """(headers, rows) of the side-by-side table."""
    headers = ["#", "Plan", "Role", "Stations", "Shots", "Minutes (per station | per reading)", "Expected wrong decisions", "PFA", "PFR",
               "Escape probability", "Worst TUR", "Largest u [µm]", "Unmeasured", "Status"]
    rows = []
    for r in comparison["rows"]:
        rows.append([
            str(r["label"]), r["name"], r["author_role"], str(r["n_stations"]), str(r["n_shots"]),
            f"{r['time_per_station_model_min']:.0f} | {r['time_per_observation_model_min']:.0f}",
            _fmt(r["expected_wrong_decisions"], ".4g"), _fmt(r["expected_false_accepts"], ".2e"), _fmt(r["expected_false_rejects"], ".2e"),
            _fmt(r["escape_probability"], ".2e"), "-" if r["worst_tur"] is None else f"{r['worst_tur']:.1f}:1",
            _fmt(r["largest_u_um"], ".1f"), _fmt(r["n_unmeasured"], "d"), "feasible" if r["feasible"] else "INFEASIBLE - not scored"])
    return headers, rows


def characteristic_table(comparison: Dict[str, Any]) -> Tuple[List[str], List[List[str]]]:
    """(headers, rows): each characteristic's tolerance and, per plan, its uncertainty (both sigmas for a round zone) and risk."""
    if not comparison["characteristics"]:
        return [], []
    plan_tags = [f"#{e['label']}" for e in next(iter(comparison["characteristics"].values()))["plans"]]
    headers = ["Characteristic", "Tolerance ± [µm]"] + [h for t in plan_tags for h in (f"{t} u [µm]", f"{t} risk")]
    rows = []
    for name, entry in comparison["characteristics"].items():
        row = [name, f"{entry['tolerance_half_um']:.0f}"]
        for p in entry["plans"]:
            if not p["feasible"]:
                row += ["-", "-"]
                continue
            u = _fmt(p["u_um"], ".1f")
            if p.get("u_minor_um") is not None:
                u += f" / {p['u_minor_um']:.1f}"
            row += [u, format(p["risk"], ".2e") + ("" if p["measured"] else " *")]
        rows.append(row)
    return headers, rows
