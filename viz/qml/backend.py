"""The one Python object the QML interface talks to.

QML reads `state`, `texts`, `lists`, `constants`, `busy`, `progress`, `status`, `error` and four table models, and calls the slots. Nothing
here lays anything out; what a run does and how results become tables is `viz.review_session`, and the computing is `src/review`. Slow calls
(building a scene, a review, the explainer) run on a `BackgroundTask` (`viz.qt.worker`, no widget in it).

The rules the Widgets window and the Streamlit tab keep are kept here, in Python, so QML cannot bypass them: the instrument model and the
reviewer's role have no default and `state.canRun` is false until both are chosen, a scene is built and a plan exists; a log directory inside
the repository disables Run; a bad file is a message in words and changes nothing; a task cannot be cancelled part-way (no Cancel).
"""
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib.pyplot as plt
from PySide6.QtCore import Property, QObject, QUrl, Signal, Slot

from interchange.plan_file import PlanFile, PlanFileError, read_plan_file
from interchange.qif import QifError
from review.counterparts import OBJECTIVES
from review.demo import demo_plan
from review.explain import explain_plan
from review.log import LOG_FILE_NAME, LogError, resolve_log_dir
from review.scene import ReviewScene, qif_scopes
from review.settings import DECISION_RULES, ELEVATION_LIMITS, TRACKER_MODELS, ReviewSettings
from viz.qml.models import FigureImageProvider, TableModel
from viz.qt.worker import BackgroundTask
from viz.review_figures import figure_bytes, plan_view_figure, risk_by_characteristic_figure
from viz.review_session import (ROLES, ContextCache, CounterpartConfig, ReviewRun, SceneSpec, build_scene, characteristic_table,
                                comparison_table, missing_requirements, parse_nests_csv, record_sign_off, run_review, scene_tables)

TRACKER_LABELS = {"noise_only": "Sensor noise only (the step-1 instrument)",
                  "npl_residual": "Sensor noise + NPL geometric parameters (Hughes 2011 residual), consider mode"}
RULE_LABELS = {"simple": "simple acceptance", "best": "conformance probability (slow)"}
ELEVATION_LABELS = {"none": "none", "api_t3": "API T3: -60 to +77 deg"}
MARGINALS = {"typical": "typical: mean +10 um, std 10 um", "stress": "stress case: mean +38 um, std 3 um"}
NONE_ACCEPTABLE = "None of these is acceptable"
BEST_PICK = "(the one with the most risk)"

# what QML may set through `setValue`, and the type each must have: anything else is refused, not stored
_EDITABLE = {
    "source": str, "marginal": str, "upAxis": str, "alignment": str, "scopeIndex": int, "stlScale": float, "nestsUnit": str,
    "trackerIndex": int, "ruleIndex": int, "floorUm": float, "useBuilds": bool, "nBuilds": int, "requireAll": bool, "elevationIndex": int,
    "roleIndex": int, "name": str, "logNames": bool, "demo": bool,
    "cpEnabled": bool, "cpTarget": int, "cpMaxiter": int, "cpPopsize": int, "cpSeed": int,
}


class ReviewBackend(QObject):
    stateChanged = Signal()
    textsChanged = Signal()
    listsChanged = Signal()
    busyChanged = Signal()
    progressChanged = Signal()
    statusChanged = Signal()
    errorChanged = Signal()
    figuresChanged = Signal()

    def __init__(self, log_dir=None, images: Optional[FigureImageProvider] = None, parent=None):
        super().__init__(parent)
        self._log_dir = log_dir                       # None: LVM_TESTBED_LOG_DIR or the user's data directory (never the repository)
        self.images = images or FigureImageProvider()
        self.cache = ContextCache()
        self.scene: Optional[ReviewScene] = None
        self.plans: List[PlanFile] = []
        self.run: Optional[ReviewRun] = None
        self._run_scene: Optional[ReviewScene] = None
        self._qif: Optional[bytes] = None
        self._qif_name = ""
        self._stl: Optional[bytes] = None
        self._nests = None                            # (points_m, normals or None)
        self._scope_keys: List[str] = []
        self._default_clusters: Dict[str, str] = {}
        self._cluster_overrides: Dict[str, str] = {}
        self._figures: Dict[str, Any] = {}
        self._task: Optional[BackgroundTask] = None
        self._explain_indices: List[int] = []
        self._explain_chars: List[Optional[str]] = []
        self._log_error: Optional[str] = None
        self._busy, self._progress, self._status, self._error = False, 0.0, "", ""
        self._figure_revision = 0
        self.comparison_model, self.characteristics_model = TableModel(self), TableModel(self)
        self.planned_model, self.skipped_model = TableModel(self), TableModel(self)
        self._state: Dict[str, Any] = {
            "source": "factory", "marginal": "typical", "upAxis": "z", "alignment": "auto", "scopeIndex": 0, "stlScale": 0.0, "nestsUnit": "m",
            "trackerIndex": -1, "ruleIndex": 0, "floorUm": 0.0, "useBuilds": False, "nBuilds": 5, "requireAll": False, "elevationIndex": 0,
            "roleIndex": -1, "name": "", "logNames": False, "demo": False,
            "cpEnabled": False, "cpTarget": 0, "cpObjectives": list(OBJECTIVES), "cpMaxiter": 60, "cpPopsize": 15, "cpSeed": 0,
        }
        self._texts: Dict[str, str] = {k: "" for k in (
            "qifLabel", "stlLabel", "nestsLabel", "sceneSummary", "sceneWarning", "sceneNotes", "provenance", "warnings", "explain",
            "signoffStatus", "logMessage", "cpWarning")}
        self._texts["nestsLabel"] = "(the rule-drawn placeholder network)"
        self._texts["provenance"] = "Choose a scene, the settings and a plan, then Review the plans."
        self._lists: Dict[str, List[str]] = {k: [] for k in ("scopes", "plans", "explainPlans", "explainChars", "signoffChoices")}
        self._constants = {
            "trackerLabels": [TRACKER_LABELS[k] for k in TRACKER_MODELS], "ruleLabels": [RULE_LABELS[k] for k in DECISION_RULES],
            "elevationLabels": [ELEVATION_LABELS[k] for k in ELEVATION_LIMITS], "marginalLabels": [MARGINALS[k] for k in MARGINALS],
            "marginalKeys": list(MARGINALS), "roles": list(ROLES), "objectives": list(OBJECTIVES),
            "logFileName": LOG_FILE_NAME}
        self._check_log_dir()
        self._recompute()

    # -- properties QML binds to --------------------------------------------------------------------
    @Property("QVariantMap", notify=stateChanged)
    def state(self):
        return self._state

    @Property("QVariantMap", notify=textsChanged)
    def texts(self):
        return self._texts

    @Property("QVariantMap", notify=listsChanged)
    def lists(self):
        return self._lists

    @Property("QVariantMap", constant=True)
    def constants(self):
        return self._constants

    @Property(bool, notify=busyChanged)
    def busy(self):
        return self._busy

    @Property(float, notify=progressChanged)
    def progress(self):
        return self._progress

    @Property(str, notify=statusChanged)
    def status(self):
        return self._status

    @Property(str, notify=errorChanged)
    def error(self):
        return self._error

    @Property(int, notify=figuresChanged)
    def figureRevision(self):
        return self._figure_revision

    @Property(QObject, constant=True)
    def comparisonModel(self):
        return self.comparison_model

    @Property(QObject, constant=True)
    def characteristicsModel(self):
        return self.characteristics_model

    @Property(QObject, constant=True)
    def plannedModel(self):
        return self.planned_model

    @Property(QObject, constant=True)
    def skippedModel(self):
        return self.skipped_model

    # -- state, and what is still to choose ---------------------------------------------------------
    def _check_log_dir(self) -> None:
        try:
            directory = resolve_log_dir(self._log_dir)
            self._log_error = None
            self._texts["logMessage"] = f"Every review is logged to {directory / LOG_FILE_NAME} (this machine only; no telemetry)."
        except LogError as error:
            self._log_error = str(error)
            self._texts["logMessage"] = f"The review log cannot be written: {error}"

    def _is_factory(self) -> bool:
        return self._state["source"] == "factory"

    def _settings(self) -> Optional[ReviewSettings]:
        s = self._state
        if s["trackerIndex"] < 0:
            return None
        n_builds = int(s["nBuilds"]) if s["useBuilds"] and self._is_factory() else None
        try:
            return ReviewSettings(list(TRACKER_MODELS)[s["trackerIndex"]], float(s["floorUm"]), list(DECISION_RULES)[s["ruleIndex"]], n_builds,
                                  bool(s["requireAll"]), list(ELEVATION_LIMITS)[s["elevationIndex"]])
        except ValueError as error:
            self._set_status(str(error))
            return None

    def _role(self) -> Optional[str]:
        return ROLES[self._state["roleIndex"]] if 0 <= self._state["roleIndex"] < len(ROLES) else None

    def _current_plans(self) -> List[PlanFile]:
        plans = list(self.plans)
        if self._state["demo"] and self.scene is not None:
            plans.append(demo_plan(self.scene))
        return plans

    def _objectives(self) -> Optional[List[str]]:
        return list(self._state["cpObjectives"]) if self._state["cpEnabled"] else None

    def _missing(self) -> List[str]:
        missing = missing_requirements(self._settings(), self._role(), self._current_plans(), self._objectives(), self.scene is not None)
        if self._log_error:
            missing.append("set a log directory outside the repository (LVM_TESTBED_LOG_DIR)")
        return missing

    def _recompute(self) -> None:
        """Derived state: what is still to choose, whether Run is allowed, the plan list, the counterpart warning."""
        plans = self._current_plans()
        missing = self._missing()
        s = self._state
        s["isFactory"] = self._is_factory()
        s["hasQif"] = self._qif is not None
        s["hasNests"] = self._nests is not None
        s["sceneReady"] = self.scene is not None
        s["hasRun"] = self.run is not None
        s["missing"] = missing
        s["canRun"] = not missing and not self._busy
        s["canBuild"] = not self._busy and (self._is_factory() or self._qif is not None)
        s["canExplain"] = self.run is not None and not self._busy
        s["isQifScene"] = self.scene is not None and self.scene.kind == "qif"
        s["nPlans"] = len(plans)
        self._lists["plans"] = [f"#{i + 1} {p.name}: {p.n_stations} stations, {p.frame} frame, by {p.author_role}" for i, p in enumerate(plans)]
        if self._objectives() is not None and plans:
            k = plans[min(max(s["cpTarget"], 0), len(plans) - 1)].n_stations
            self._texts["cpWarning"] = (f"This runs up to {len(self._objectives()) + k + 1} differential-evolution searches. The progress bar "
                                        "shows each search finishing; a search cannot be cancelled part-way.")
        else:
            self._texts["cpWarning"] = ""
        if not self._busy:
            self._status = "To run: " + ", ".join(missing) + "." if missing else "Ready."
            self.statusChanged.emit()
        self.stateChanged.emit()
        self.listsChanged.emit()
        self.textsChanged.emit()

    @Slot(str, "QVariant")
    def setValue(self, key: str, value) -> None:
        """Set one input. Refused (and said) for an unknown key or a value of the wrong type; ignored while a task runs."""
        if key not in _EDITABLE:
            self._fail(f"unknown setting {key!r}")
            return
        kind = _EDITABLE[key]
        try:
            value = kind(value) if kind is not bool else bool(value)
        except (TypeError, ValueError):
            self._fail(f"{key}: {value!r} is not a {kind.__name__}")
            return
        if self._busy:
            return
        self._state[key] = value
        self._recompute()

    @Slot(str, bool)
    def setObjective(self, name: str, checked: bool) -> None:
        if name not in OBJECTIVES or self._busy:
            return
        self._state["cpObjectives"] = [o for o in OBJECTIVES if (o == name and checked) or (o != name and o in self._state["cpObjectives"])]
        self._recompute()

    # -- scene ---------------------------------------------------------------------------------------
    @staticmethod
    def _path(url) -> Path:
        text = url.toString() if isinstance(url, QUrl) else str(url)
        local = QUrl(text).toLocalFile() if text.startswith("file:") else text
        return Path(local)

    @Slot("QVariant")
    def loadQif(self, url) -> None:
        path = self._path(url)
        try:
            data = path.read_bytes()
            scopes = qif_scopes(data)
        except (OSError, QifError, ValueError) as error:
            self._fail(f"Cannot read {path.name}: {error}")
            return
        self._qif, self._qif_name = data, path.name
        self._scope_keys = list(scopes)
        self._lists["scopes"] = [scopes[k] for k in scopes]
        self._state["scopeIndex"] = 0
        self._texts["qifLabel"] = path.name
        self._cluster_overrides, self._default_clusters = {}, {}
        self._recompute()

    @Slot("QVariant")
    def loadStl(self, url) -> None:
        path = self._path(url)
        try:
            self._stl = path.read_bytes()
        except OSError as error:
            self._fail(f"Cannot read {path.name}: {error}")
            return
        self._texts["stlLabel"] = path.name
        self._recompute()

    @Slot("QVariant")
    def loadNests(self, url) -> None:
        path = self._path(url)
        try:
            points, normals = parse_nests_csv(path.read_text(encoding="utf-8-sig"), self._state["nestsUnit"])
        except (OSError, ValueError) as error:
            self._fail(f"Cannot read the nests: {error}")
            return
        self._nests = (points, normals)
        self._texts["nestsLabel"] = (f"{len(points)} nests from {path.name}"
                                     + ("" if normals is not None else " (facing assumed horizontal, toward the part)"))
        self._recompute()

    @Slot()
    def clearNests(self) -> None:
        self._nests = None
        self._texts["nestsLabel"] = "(the rule-drawn placeholder network)"
        self._recompute()

    def _scene_spec(self) -> SceneSpec:
        s = self._state
        if self._is_factory():
            return SceneSpec("factory", marginal_process=s["marginal"])
        nests = self._nests
        scope = self._scope_keys[s["scopeIndex"]] if 0 <= s["scopeIndex"] < len(self._scope_keys) else None
        return SceneSpec("qif", qif_bytes=self._qif, qif_name=self._qif_name, stl_bytes=self._stl, stl_metres_per_unit=float(s["stlScale"]) or None,
                         scope_id=scope, up_axis=s["upAxis"], alignment=s["alignment"],
                         nests_m=None if nests is None else tuple(map(tuple, nests[0])),
                         nest_normals=None if nests is None or nests[1] is None else tuple(map(tuple, nests[1])),
                         cluster_overrides=tuple(sorted(self._cluster_overrides.items())))

    @Slot()
    def buildScene(self) -> None:
        spec = self._scene_spec()
        self._start(lambda progress: build_scene(spec), self._scene_built, "Building the scene ...")

    def _scene_built(self, scene: ReviewScene) -> None:
        self.scene = scene
        summary = scene.summary()
        self._texts["sceneSummary"] = (f"{scene.label}: {summary['n_characteristics']} characteristics, {summary['n_targets']} targets "
                                       f"({summary['n_datum_targets']} datum targets), scene {summary['scene_hash'][:10]}")
        warnings = []
        if scene.placement_assumed:
            warnings.append("The part's placement in the cell was not supplied and is ASSUMED.")
        if scene.kind == "qif" and self._nests is None:
            warnings.append("The reference network is assumed (laid out by rule round the part), not the real cell's.")
        self._texts["sceneWarning"] = " ".join(warnings)
        self._texts["sceneNotes"] = "\n".join("- " + n for n in scene.notes)
        tables = scene_tables(scene)
        if not self._default_clusters:
            self._default_clusters = {r["id"]: r["cluster"] for r in tables["planned"]}
        self.planned_model.set_table(
            ["QIF id", "Characteristic", "Type", "Tolerance ± [µm]", "Priced as", "Cluster"],
            [[r["id"], r["name"], r["type"], f"{r['tolerance_half_um']:.0f}" if r["tolerance_half_um"] == r["tolerance_half_um"] else "-",
              r["priced_as"], r["cluster"]] for r in tables["planned"]], editable_column=5)
        self.skipped_model.set_table(["Characteristic", "Why it is not planned"], [[r["name"], r["reason"]] for r in tables["skipped"]])
        self._recompute()

    @Slot()
    def applyClusterEdits(self) -> None:
        """Rebuild the scene with the cluster names edited in the Scene tab. A name equal to the rule's own is no override."""
        overrides = {}
        for row in self.planned_model.rows():
            qif_id, label = row[0], row[5].strip()
            if qif_id and label and label != self._default_clusters.get(qif_id):
                overrides[qif_id] = label
        self._cluster_overrides = overrides
        self.buildScene()

    # -- plans ----------------------------------------------------------------------------------------
    @Slot("QVariant")
    def addPlanFile(self, url) -> None:
        path = self._path(url)
        try:
            self.plans.append(read_plan_file(path.read_bytes()))
        except (OSError, PlanFileError) as error:
            self._fail(f"{path.name}: {error}")
            return
        self._recompute()

    @Slot("QVariant")
    def addPlanFiles(self, urls) -> None:
        for url in urls:
            self.addPlanFile(url)

    @Slot(int)
    def removePlan(self, index: int) -> None:
        if 0 <= index < len(self.plans):
            del self.plans[index]
            self._recompute()

    # -- running --------------------------------------------------------------------------------------
    def _set_status(self, text: str) -> None:
        self._status = text
        self.statusChanged.emit()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.busyChanged.emit()

    def _start(self, fn: Callable, on_result: Callable, label: str) -> None:
        if self._busy:
            return
        self._progress = 0.0
        self.progressChanged.emit()
        self._set_busy(True)
        self._set_status(label)
        task = BackgroundTask(fn, self)
        task.progress.connect(self._on_progress)
        task.finished.connect(on_result)
        task.failed.connect(self._fail)
        task.done.connect(self._on_done)
        self._task = task
        self._recompute()
        task.start()

    def _on_progress(self, fraction: float, text: str) -> None:
        self._progress = float(fraction)
        self.progressChanged.emit()
        self._set_status(text)

    def _on_done(self) -> None:
        self._task = None
        self._set_busy(False)
        self._recompute()

    @Slot()
    def runReview(self) -> None:
        settings, role = self._settings(), self._role()
        if self._missing() or self.scene is None or settings is None or role is None:
            return
        plans, scene = self._current_plans(), self.scene
        name = self._state["name"].strip() or None
        log_names, log_dir, cache = bool(self._state["logNames"]), self._log_dir, self.cache
        objectives = self._objectives()
        counterparts = None
        if objectives is not None:
            counterparts = CounterpartConfig(min(max(self._state["cpTarget"], 0), len(plans) - 1), tuple(objectives), int(self._state["cpMaxiter"]),
                                             int(self._state["cpPopsize"]), int(self._state["cpSeed"]))
        self._run_scene = scene
        self._start(lambda progress: run_review(scene, settings, plans, role, name, log_names, counterparts, cache, progress, log_dir),
                    self._review_done, "Building the scorer and the risk model ...")

    def _review_done(self, run: ReviewRun) -> None:
        self.run = run
        comparison = run.comparison
        prov = comparison["provenance"]
        self._texts["provenance"] = (
            f"<b>Instrument model:</b> {comparison['tracker_label']}<br><b>Decision rule:</b> {prov['decision_rule']}<br>"
            f"<b>Uncertainty:</b> {prov['uncertainty_reference']['method']}<br><b>Elevation limits:</b> {prov['elevation_limits']}<br>"
            f"<b>Station 1 is the anchor:</b> {prov['first_station']}.<br>"
            f"<i>Reference network: {prov['reference_network']}. Time: {prov['time_basis']}. Commit {prov['git']['commit'][:10]}"
            f"{' (uncommitted changes)' if prov['git']['dirty'] else ''}; scene {prov['scene']['scene_hash'][:10]}.</i>")
        lines = []
        if prov["placement_assumed"]:
            lines.append("PLACEMENT ASSUMED: the part's position in the cell was not supplied.")
        if prov["process_priors_include_placeholder"]:
            lines.append("PLACEHOLDER process statistics are in use: the risk figures are illustrative only.")
        lines += [f"RISK MODEL: {n}" for n in run.notes]
        for r in comparison["rows"]:
            lines += [f"#{r['label']} {r['name']}: BLOCKING: {t}" for t in r["blocking_findings"]]
            lines += [f"#{r['label']} {r['name']}: {t}" for t in r["warnings"]]
        lines += [f"Not found: {t}" for t in run.not_found]
        lines.append(comparison["caveat"])
        self._texts["warnings"] = "\n".join(lines)
        headers, rows = comparison_table(comparison)
        self.comparison_model.set_table(headers, rows)
        headers, rows = characteristic_table(comparison)
        self.characteristics_model.set_table(headers, rows)
        self._draw_figures(run)
        self._explain_indices = [i for i, r in enumerate(run.reviews) if r.feasible]
        self._lists["explainPlans"] = [f"#{i + 1} {run.reviews[i].plan['name']}" for i in self._explain_indices]
        self._fill_explain_characteristics(0)
        self._lists["signoffChoices"] = [NONE_ACCEPTABLE] + list(run.labels.values())
        self._texts["signoffStatus"] = f"Logged {run.n_logged} records to {run.log_path}."
        self._texts["explain"] = ""
        self._recompute()

    def _draw_figures(self, run: ReviewRun) -> None:
        for figure in self._figures.values():
            plt.close(figure)
        self._figures = {"plan_view": plan_view_figure(self._run_scene, run.reviews), "risk": risk_by_characteristic_figure(run.reviews)}
        for name, figure in self._figures.items():
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")  # screen resolution; exports use 200 dpi / SVG
            self.images.set_png(name, buffer.getvalue())
        self._figure_revision += 1
        self.figuresChanged.emit()

    # -- explain, sign-off, export ---------------------------------------------------------------------
    @Slot(int)
    def selectExplainPlan(self, list_index: int) -> None:
        self._fill_explain_characteristics(list_index)
        self.listsChanged.emit()

    def _fill_explain_characteristics(self, list_index: int) -> None:
        self._explain_chars = [None]
        names = [BEST_PICK]
        if self.run is not None and 0 <= list_index < len(self._explain_indices):
            for c in self.run.reviews[self._explain_indices[list_index]].characteristics:
                if c["measured"]:
                    self._explain_chars.append(c["name"])
                    names.append(c["name"])
        self._lists["explainChars"] = names

    @Slot(int, int, int)
    def explain(self, plan_list_index: int, char_list_index: int, trials: int) -> None:
        run = self.run
        if run is None or not 0 <= plan_list_index < len(self._explain_indices):
            return
        index = self._explain_indices[plan_list_index]
        characteristic = self._explain_chars[char_list_index] if 0 <= char_list_index < len(self._explain_chars) else None
        scene, cache = self._run_scene, self.cache
        settings = ReviewSettings.from_dict(json.loads(run.settings_json))
        trials = max(int(trials), 0)

        def work(progress):
            context = cache.get(scene, settings)
            return explain_plan(context, run.plans[index], run.reviews[index], characteristic, 500_000, trials, 0,
                                (lambda done, total: progress(done / total, f"Whole-chain Monte Carlo: trial {done} of {total}")) if trials else None
                                ).to_text()

        self._start(work, self._explained, "Working through the chain ...")

    def _explained(self, text: str) -> None:
        self._texts["explain"] = text
        self.textsChanged.emit()

    @Slot(int, str)
    def signOff(self, choice_index: int, reason: str) -> None:
        if self.run is None:
            return
        if choice_index < 0 or not reason.strip():
            self._texts["signoffStatus"] = "Choose a plan (or 'none of these') and give a reason."
            self.textsChanged.emit()
            return
        hashes = [None] + list(self.run.labels)
        try:
            record = record_sign_off(self.run, hashes[choice_index], reason, self._log_dir)
        except (LogError, ValueError, IndexError) as error:
            self._texts["signoffStatus"] = str(error)
            self.textsChanged.emit()
            return
        self._texts["signoffStatus"] = f"Recorded (record {record['record_id'][:8]}) in {self.run.log_path}."
        self.textsChanged.emit()

    @Slot("QVariant")
    def exportJson(self, url) -> None:
        if self.run is None:
            self._fail("Nothing to export yet: run a review first.")
            return
        try:
            self._path(url).write_text(self.run.bundle_json, encoding="utf-8")
        except OSError as error:
            self._fail(f"Cannot write the file: {error}")

    @Slot(str, "QVariant")
    def exportFigure(self, which: str, url) -> None:
        if which not in self._figures:
            self._fail("Nothing to export yet: run a review first.")
            return
        path = self._path(url)
        suffix = path.suffix.lstrip(".").lower()
        try:
            path.write_bytes(figure_bytes(self._figures[which], suffix))
        except (OSError, ValueError) as error:
            self._fail(f"Cannot export the figure: {error}")

    # -- shutdown --------------------------------------------------------------------------------------
    @Slot()
    def shutdown(self) -> None:
        """Release what the backend holds outside Qt: the matplotlib figures (pyplot keeps every figure open until told otherwise)."""
        for figure in self._figures.values():
            plt.close(figure)
        self._figures = {}

    # -- errors ----------------------------------------------------------------------------------------
    def _fail(self, message: str) -> None:
        self._error = message
        self._set_status(message)
        self.errorChanged.emit()

    @Slot()
    def clearError(self) -> None:
        self._error = ""
        self.errorChanged.emit()
