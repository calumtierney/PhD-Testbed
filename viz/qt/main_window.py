"""The plan-review window (Qt Widgets): the Streamlit "Plan review" tab, as a desktop application.

Left: what to review and how -- the scene (the built-in cell, or a QIF file with an optional STL, the cell's real reference nests and the
engineer's cluster choices), the settings, the plans, the optional algorithm counterparts, and the Run button. Right: the result -- the
comparison, each characteristic under each plan, the plan view and the risk figure, what was read from the file and priced as what, an
explainer, and the sign-off. Every review is logged (`review.log`) to a directory outside the repository.

Nothing is computed here. Widgets call `viz.review_session` (what a run does, how results become tables) and `review.*`; slow calls run on
a `BackgroundTask`. The instrument model and the reviewer's role have no default: Run stays disabled until both are chosen, and the model
is printed above every result, as in the Streamlit tab.
"""
import json
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

import matplotlib.pyplot as plt

from interchange.plan_file import PlanFile, PlanFileError, read_plan_file
from interchange.qif import QifError
from review.counterparts import OBJECTIVES
from review.demo import demo_plan
from review.explain import explain_plan
from review.log import LOG_FILE_NAME, LogError, resolve_log_dir
from review.scene import ReviewScene, qif_scopes
from review.settings import DECISION_RULES, ELEVATION_LIMITS, TRACKER_MODELS, ReviewSettings
from viz.qt.worker import BackgroundTask
from viz.review_figures import figure_bytes, plan_view_figure, risk_by_characteristic_figure
from viz.review_session import (ROLES, ContextCache, CounterpartConfig, ReviewRun, SceneSpec, build_scene, characteristic_table,
                                comparison_table, missing_requirements, parse_nests_csv, record_sign_off, run_review, scene_tables)

TRACKER_LABELS = {"noise_only": "Sensor noise only (the step-1 instrument)",
                  "npl_residual": "Sensor noise + NPL geometric parameters (Hughes 2011 residual), consider mode"}
RULE_LABELS = {"simple": "simple acceptance", "best": "conformance probability (slow)"}
ELEVATION_LABELS = {"none": "none", "api_t3": "API T3: -60 to +77 deg"}
FACTORY, QIF = "Built-in factory cell (synthetic)", "QIF file"
NONE_ACCEPTABLE = "None of these is acceptable"


class ImageView(QScrollArea):
    """A figure shown as a picture, scaled to the width of the pane (and scrolled if taller). Static on purpose: a live matplotlib canvas
    resizes the figure to the window, which would change what is exported; the exports (`figure_bytes`) use the figure as built."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._label = QLabel(alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self.setWidget(self._label)
        self.setWidgetResizable(False)

    def set_png(self, data: bytes) -> None:
        self._pixmap = QPixmap()
        self._pixmap.loadFromData(data, "PNG")
        self._rescale()

    def has_image(self) -> bool:
        return not self._pixmap.isNull()

    def _rescale(self) -> None:
        if self._pixmap.isNull():
            return
        width = max(self.viewport().width() - 4, 100)
        scaled = self._pixmap.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
        self._label.setPixmap(scaled)
        self._label.resize(scaled.size())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()


def _fill(table: QTableWidget, headers: List[str], rows: List[List[str]], editable_column: Optional[int] = None) -> None:
    table.clear()
    table.setColumnCount(len(headers))
    table.setRowCount(len(rows))
    table.setHorizontalHeaderLabels(headers)
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            item = QTableWidgetItem(text)
            if j != editable_column:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(i, j, item)
    table.resizeColumnsToContents()
    table.verticalHeader().setVisible(False)


class MainWindow(QMainWindow):
    def __init__(self, log_dir=None, quiet: bool = False):
        super().__init__()
        self._quiet = quiet                             # True: errors go to the status line only (tests; no modal dialog)
        self.setWindowTitle("LVM measurement-plan review")
        self.resize(1500, 900)
        self._log_dir = log_dir                         # None: LVM_TESTBED_LOG_DIR or the user's data directory (never the repository)
        self.scene: Optional[ReviewScene] = None
        self.plans: List[PlanFile] = []
        self.run: Optional[ReviewRun] = None
        self.cache = ContextCache()
        self._qif: Optional[bytes] = None
        self._stl: Optional[bytes] = None
        self._nests = None                                  # (points_m, normals or None)
        self._scopes: Dict[str, str] = {}
        self._default_clusters: Dict[str, str] = {}
        self._cluster_overrides: Dict[str, str] = {}
        self._task: Optional[BackgroundTask] = None
        self._figures: Dict[str, object] = {}
        self._log_error: Optional[str] = None
        self._build_ui()
        self._check_log_dir()
        self._refresh()

    # -- layout -------------------------------------------------------------------------------------------
    def _build_ui(self) -> None:
        left = QWidget()
        column = QVBoxLayout(left)
        column.addWidget(self._scene_group())
        column.addWidget(self._settings_group())
        column.addWidget(self._plans_group())
        column.addWidget(self._counterparts_group())
        column.addWidget(self._run_group())
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(680)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("tabs")
        self._build_result_tabs()
        splitter = QSplitter()
        splitter.addWidget(scroll)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([700, 800])
        for combo in self.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(16)
        self.setCentralWidget(splitter)
        self._build_menu()
        self.statusBar().showMessage("")

    def _scene_group(self) -> QGroupBox:
        box = QGroupBox("1. Scene")
        form = QFormLayout(box)
        self.source = QComboBox(objectName="source")
        self.source.addItems([FACTORY, QIF])
        self.marginal = QComboBox(objectName="marginal")
        self.marginal.addItem("typical: mean +10 um, std 10 um", "typical")
        self.marginal.addItem("stress case: mean +38 um, std 3 um", "stress")
        self.qif_button = QPushButton("Choose QIF file ...", objectName="qif_button")
        self.qif_label = QLabel("(none)")
        self.stl_button = QPushButton("Choose STL (optional) ...", objectName="stl_button")
        self.stl_label = QLabel("(none)")
        self.stl_scale = QDoubleSpinBox(objectName="stl_scale", decimals=6, maximum=1000.0)
        self.stl_scale.setSpecialValueText("the QIF file's unit")
        self.up_axis = QComboBox(objectName="up_axis")
        self.up_axis.addItems(["z", "y", "x"])
        self.alignment = QComboBox(objectName="alignment")
        self.alignment.addItems(["auto", "datums", "best_fit"])
        self.scope = QComboBox(objectName="scope")
        self.nests_button = QPushButton("Load reference nests (CSV) ...", objectName="nests_button")
        self.nests_unit = QComboBox(objectName="nests_unit")
        self.nests_unit.addItems(["m", "mm", "um"])
        self.nests_label = QLabel("(the rule-drawn placeholder network)")
        self.nests_clear = QPushButton("Use placeholder network", objectName="nests_clear")
        self.build_button = QPushButton("Build scene", objectName="build_button")
        self.scene_label = QLabel("")
        self.scene_label.setWordWrap(True)
        self.scene_warning = QLabel("")
        self.scene_warning.setWordWrap(True)
        self.scene_warning.setStyleSheet("color: #8a4b00;")
        self.qif_widgets = [self.qif_button, self.qif_label, self.stl_button, self.stl_label, self.stl_scale, self.up_axis, self.alignment,
                            self.scope, self.nests_button, self.nests_unit, self.nests_label, self.nests_clear]
        form.addRow("Scene", self.source)
        form.addRow("Placeholder process (marginal)", self.marginal)
        form.addRow(self.qif_button, self.qif_label)
        form.addRow(self.stl_button, self.stl_label)
        form.addRow("STL metres per unit", self.stl_scale)
        form.addRow("Which file axis is vertical", self.up_axis)
        form.addRow("Part frame", self.alignment)
        form.addRow("Part or assembly", self.scope)
        form.addRow(self.nests_button, self.nests_unit)
        form.addRow(self.nests_label, self.nests_clear)
        form.addRow(self.build_button)
        form.addRow(self.scene_label)
        form.addRow(self.scene_warning)
        self.source.currentIndexChanged.connect(self._refresh)
        self.qif_button.clicked.connect(self.choose_qif)
        self.stl_button.clicked.connect(self.choose_stl)
        self.nests_button.clicked.connect(self.choose_nests)
        self.nests_clear.clicked.connect(self.clear_nests)
        self.build_button.clicked.connect(self.build_scene_clicked)
        return box

    def _settings_group(self) -> QGroupBox:
        box = QGroupBox("2. Settings")
        form = QFormLayout(box)
        self.tracker = QComboBox(objectName="tracker")
        self.tracker.setPlaceholderText("Choose the instrument model (required)")
        for key in TRACKER_MODELS:
            self.tracker.addItem(TRACKER_LABELS[key], key)
        self.tracker.setCurrentIndex(-1)
        self.rule = QComboBox(objectName="rule")
        for key in DECISION_RULES:
            self.rule.addItem(RULE_LABELS[key], key)
        self.floor = QDoubleSpinBox(objectName="floor", maximum=50.0, singleStep=0.5, suffix=" µm")
        self.use_builds = QCheckBox("Read the cell's process statistics as from n builds (built-in cell)", objectName="use_builds")
        self.n_builds = QSpinBox(objectName="n_builds", minimum=2, maximum=1000, value=5)
        self.require_all = QCheckBox("A characteristic no station measures makes the plan infeasible", objectName="require_all")
        self.elevation = QComboBox(objectName="elevation")
        for key in ELEVATION_LIMITS:
            self.elevation.addItem(ELEVATION_LABELS[key], key)
        self.role = QComboBox(objectName="role")
        self.role.setPlaceholderText("Choose your role (required)")
        self.role.addItems(list(ROLES))
        self.role.setCurrentIndex(-1)
        self.name = QPlainTextEdit(objectName="name")
        self.name.setMaximumHeight(28)
        self.name.setPlaceholderText("Name (optional; recorded only if you give one)")
        self.log_names = QCheckBox("Keep the scene's names in the log", objectName="log_names")
        form.addRow("Instrument model", self.tracker)
        form.addRow("Decision rule", self.rule)
        form.addRow("Systematic floor", self.floor)
        form.addRow(self.use_builds, self.n_builds)
        form.addRow(self.require_all)
        form.addRow("Elevation limits", self.elevation)
        form.addRow("Reviewer role", self.role)
        form.addRow("Name", self.name)
        form.addRow(self.log_names)
        for widget in (self.tracker, self.rule, self.elevation, self.role):
            widget.currentIndexChanged.connect(self._refresh)
        self.use_builds.toggled.connect(self._refresh)
        return box

    def _plans_group(self) -> QGroupBox:
        box = QGroupBox("3. Plans")
        layout = QVBoxLayout(box)
        buttons = QHBoxLayout()
        self.add_plans = QPushButton("Add plan files (JSON) ...", objectName="add_plans")
        self.remove_plan = QPushButton("Remove selected", objectName="remove_plan")
        buttons.addWidget(self.add_plans)
        buttons.addWidget(self.remove_plan)
        self.demo = QCheckBox("Add the synthetic demonstration plan (NOT an engineer's plan)", objectName="demo")
        self.plan_list = QListWidget(objectName="plan_list")
        self.plan_list.setMaximumHeight(120)
        layout.addLayout(buttons)
        layout.addWidget(self.demo)
        layout.addWidget(self.plan_list)
        self.add_plans.clicked.connect(self.choose_plans)
        self.remove_plan.clicked.connect(self.remove_selected_plan)
        self.demo.toggled.connect(self._refresh)
        return box

    def _counterparts_group(self) -> QGroupBox:
        box = QGroupBox("4. Algorithm counterparts (optional, slow)")
        box.setObjectName("counterparts")
        box.setCheckable(True)
        box.setChecked(False)
        form = QFormLayout(box)
        self.cp_target = QComboBox(objectName="cp_target")
        self.cp_objectives = {o: QCheckBox(o, objectName=f"cp_{o}") for o in OBJECTIVES}
        row = QHBoxLayout()
        for check in self.cp_objectives.values():
            check.setChecked(True)
            check.toggled.connect(self._refresh)
            row.addWidget(check)
        self.cp_maxiter = QSpinBox(objectName="cp_maxiter", minimum=1, maximum=1000, value=60)
        self.cp_popsize = QSpinBox(objectName="cp_popsize", minimum=2, maximum=500, value=15)
        self.cp_seed = QSpinBox(objectName="cp_seed", minimum=0, maximum=10**6, value=0)
        self.cp_warning = QLabel("")
        self.cp_warning.setWordWrap(True)
        form.addRow("Counterparts of", self.cp_target)
        form.addRow("Objectives", row)
        form.addRow("Generations", self.cp_maxiter)
        form.addRow("Population", self.cp_popsize)
        form.addRow("Seed", self.cp_seed)
        form.addRow(self.cp_warning)
        box.toggled.connect(self._refresh)
        return box

    def _run_group(self) -> QGroupBox:
        box = QGroupBox("5. Review")
        layout = QVBoxLayout(box)
        self.run_button = QPushButton("Review the plans", objectName="run_button")
        self.progress = QProgressBar(objectName="progress")
        self.progress.setRange(0, 1000)
        self.status = QLabel("", objectName="status")
        self.status.setWordWrap(True)
        layout.addWidget(self.run_button)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        self.run_button.clicked.connect(self.run_clicked)
        return box

    def _build_result_tabs(self) -> None:
        # comparison
        page = QWidget()
        layout = QVBoxLayout(page)
        self.provenance = QLabel("Choose a scene, the settings and a plan, then Review the plans.", objectName="provenance")
        self.provenance.setWordWrap(True)
        self.provenance.setTextFormat(Qt.TextFormat.RichText)
        self.warnings = QPlainTextEdit(objectName="warnings", readOnly=True)
        self.warnings.setMaximumHeight(130)
        self.comparison_table = QTableWidget(objectName="comparison_table")
        self.comparison_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.provenance)
        layout.addWidget(self.warnings)
        layout.addWidget(self.comparison_table)
        self.tabs.addTab(page, "Comparison")
        # characteristics
        self.characteristics_table = QTableWidget(objectName="characteristics_table")
        self.characteristics_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.characteristics_table)
        layout.addWidget(QLabel("u in µm: for a round hole zone, larger / smaller across-axis standard deviation. * not measured: priced at its "
                                "process prior as accepted or rejected unseen."))
        self.tabs.addTab(page, "Characteristics")
        # figures
        self.plan_view, self.risk_view = ImageView(), ImageView()
        self.plan_view.setObjectName("plan_view")
        self.risk_view.setObjectName("risk_view")
        self.tabs.addTab(self.plan_view, "Plan view")
        self.tabs.addTab(self.risk_view, "Risk by characteristic")
        # scene
        page = QWidget()
        layout = QVBoxLayout(page)
        self.planned_table = QTableWidget(objectName="planned_table")
        self.skipped_table = QTableWidget(objectName="skipped_table")
        self.scene_notes = QPlainTextEdit(objectName="scene_notes", readOnly=True)
        self.apply_clusters = QPushButton("Rebuild the scene with the cluster names edited above", objectName="apply_clusters")
        layout.addWidget(QLabel("Read from the file and planned (edit a Cluster to pool characteristics into one process; the default is a rule):"))
        layout.addWidget(self.planned_table, 3)
        layout.addWidget(self.apply_clusters)
        layout.addWidget(QLabel("Not planned, with the reason:"))
        layout.addWidget(self.skipped_table, 1)
        layout.addWidget(QLabel("Scene notes:"))
        layout.addWidget(self.scene_notes, 2)
        self.tabs.addTab(page, "Scene")
        self.apply_clusters.clicked.connect(self.apply_cluster_edits)
        # explain
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.explain_plan = QComboBox(objectName="explain_plan")
        self.explain_char = QComboBox(objectName="explain_char")
        self.explain_trials = QSpinBox(objectName="explain_trials", maximum=100000, singleStep=100)
        self.explain_button = QPushButton("Explain the numbers", objectName="explain_button")
        self.explain_text = QPlainTextEdit(objectName="explain_text", readOnly=True)
        form.addRow("Plan", self.explain_plan)
        form.addRow("Characteristic", self.explain_char)
        form.addRow("Whole-chain Monte Carlo trials (0 = skip)", self.explain_trials)
        layout.addLayout(form)
        layout.addWidget(self.explain_button)
        layout.addWidget(self.explain_text)
        self.tabs.addTab(page, "Explain")
        self.explain_plan.currentIndexChanged.connect(self._fill_explain_characteristics)
        self.explain_button.clicked.connect(self.explain_clicked)
        # sign-off
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.signoff_choice = QComboBox(objectName="signoff_choice")
        self.signoff_reason = QPlainTextEdit(objectName="signoff_reason")
        self.signoff_button = QPushButton("Record the sign-off", objectName="signoff_button")
        self.signoff_status = QLabel("", objectName="signoff_status")
        self.signoff_status.setWordWrap(True)
        form.addRow("Which plan would you sign off?", self.signoff_choice)
        form.addRow("Why (logged as written)", self.signoff_reason)
        layout.addLayout(form)
        layout.addWidget(self.signoff_button)
        layout.addWidget(self.signoff_status)
        layout.addStretch(1)
        self.tabs.addTab(page, "Sign-off")
        self.signoff_button.clicked.connect(self.sign_off_clicked)

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("&File")
        for label, handler in (("Export comparison (JSON) ...", lambda: self._export_dialog("comparison.json", "JSON (*.json)", self.export_json)),
                               ("Export plan view (PNG) ...", lambda: self._export_dialog("plan_view.png", "PNG (*.png)", lambda p: self.export_figure("plan_view", p))),
                               ("Export plan view (SVG) ...", lambda: self._export_dialog("plan_view.svg", "SVG (*.svg)", lambda p: self.export_figure("plan_view", p))),
                               ("Export risk figure (PNG) ...", lambda: self._export_dialog("risk.png", "PNG (*.png)", lambda p: self.export_figure("risk", p))),
                               ("Export risk figure (SVG) ...", lambda: self._export_dialog("risk.svg", "SVG (*.svg)", lambda p: self.export_figure("risk", p)))):
            action = QAction(label, self)
            action.triggered.connect(handler)
            menu.addAction(action)
        menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)

    # -- state ----------------------------------------------------------------------------------------------
    def _check_log_dir(self) -> None:
        try:
            directory = resolve_log_dir(self._log_dir)
            self._log_error = None
            self.statusBar().showMessage(f"Every review is logged to {directory / LOG_FILE_NAME} (this machine only; no telemetry).")
        except LogError as error:
            self._log_error = str(error)
            self.statusBar().showMessage(f"The review log cannot be written: {error}")

    def current_settings(self) -> Optional[ReviewSettings]:
        if self.tracker.currentIndex() < 0:
            return None
        n_builds = int(self.n_builds.value()) if self.use_builds.isChecked() and self._is_factory() else None
        try:
            return ReviewSettings(self.tracker.currentData(), float(self.floor.value()), self.rule.currentData(), n_builds,
                                  self.require_all.isChecked(), self.elevation.currentData())
        except ValueError as error:
            self.status.setText(str(error))
            return None

    def current_role(self) -> Optional[str]:
        return self.role.currentText() if self.role.currentIndex() >= 0 else None

    def current_plans(self) -> List[PlanFile]:
        plans = list(self.plans)
        if self.demo.isChecked() and self.scene is not None:
            plans.append(demo_plan(self.scene))
        return plans

    def counterpart_objectives(self) -> Optional[List[str]]:
        box = self.findChild(QGroupBox, "counterparts")
        if not box.isChecked():
            return None
        return [o for o, check in self.cp_objectives.items() if check.isChecked()]

    def missing(self) -> List[str]:
        missing = missing_requirements(self.current_settings(), self.current_role(), self.current_plans(), self.counterpart_objectives(),
                                       self.scene is not None)
        if self._log_error:
            missing.append("set a log directory outside the repository (LVM_TESTBED_LOG_DIR)")
        return missing

    def _is_factory(self) -> bool:
        return self.source.currentText() == FACTORY

    def _busy(self) -> bool:
        return self._task is not None

    def _refresh(self) -> None:
        factory = self._is_factory()
        self.marginal.setEnabled(factory)
        self.use_builds.setEnabled(factory)
        self.n_builds.setEnabled(factory and self.use_builds.isChecked())
        for widget in self.qif_widgets:
            widget.setEnabled(not factory)
        self.nests_clear.setEnabled(not factory and self._nests is not None)
        self.build_button.setEnabled(not self._busy() and (factory or self._qif is not None))
        self.plan_list.clear()
        plans = self.current_plans()
        for i, plan in enumerate(plans):
            self.plan_list.addItem(f"#{i + 1} {plan.name}: {plan.n_stations} stations, {plan.frame} frame, by {plan.author_role}")
        current = self.cp_target.currentIndex()
        self.cp_target.clear()
        self.cp_target.addItems([f"#{i + 1} {p.name}" for i, p in enumerate(plans)])
        if 0 <= current < len(plans):
            self.cp_target.setCurrentIndex(current)
        if self.counterpart_objectives() is not None and plans:
            k = plans[max(self.cp_target.currentIndex(), 0)].n_stations
            n = len(self.counterpart_objectives() or [])
            self.cp_warning.setText(f"This runs up to {n + k + 1} differential-evolution searches. The progress bar shows each search finishing; "
                                    "a search cannot be cancelled part-way.")
        missing = self.missing()
        self.run_button.setEnabled(not missing and not self._busy())
        if not self._busy():
            self.status.setText("To run: " + ", ".join(missing) + "." if missing else "Ready.")

    # -- scene ----------------------------------------------------------------------------------------------
    def choose_qif(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "QIF file", "", "QIF (*.qif *.QIF *.xml)")
        if path:
            self.load_qif(Path(path))

    def load_qif(self, path: Path) -> None:
        """Read a QIF file's bytes (in memory only) and offer its parts and assemblies."""
        data = Path(path).read_bytes()
        try:
            scopes = qif_scopes(data)
        except (QifError, ValueError) as error:
            self._error(f"Cannot read {Path(path).name}: {error}")
            return
        self._qif, self._scopes = data, scopes
        self.qif_label.setText(Path(path).name)
        self._qif_name = Path(path).name
        self._cluster_overrides, self._default_clusters = {}, {}
        self.scope.clear()
        for key, label in scopes.items():
            self.scope.addItem(label, key)
        self.scope.setEnabled(len(scopes) > 1)
        self._refresh()

    def choose_stl(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Part shape (STL)", "", "STL (*.stl *.STL)")
        if path:
            self._stl = Path(path).read_bytes()
            self.stl_label.setText(Path(path).name)

    def choose_nests(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Reference nests (CSV: x, y, z[, nx, ny, nz])", "", "CSV (*.csv *.txt)")
        if path:
            self.load_nests(Path(path))

    def load_nests(self, path: Path) -> None:
        try:
            points, normals = parse_nests_csv(Path(path).read_text(encoding="utf-8-sig"), self.nests_unit.currentText())
        except ValueError as error:
            self._error(f"Cannot read the nests: {error}")
            return
        self._nests = (points, normals)
        self.nests_label.setText(f"{len(points)} nests from {Path(path).name}"
                                 + ("" if normals is not None else " (facing assumed horizontal, toward the part)"))
        self._refresh()

    def clear_nests(self) -> None:
        self._nests = None
        self.nests_label.setText("(the rule-drawn placeholder network)")
        self._refresh()

    def scene_spec(self) -> SceneSpec:
        if self._is_factory():
            return SceneSpec("factory", marginal_process=self.marginal.currentData())
        scale = float(self.stl_scale.value())
        nests = self._nests
        return SceneSpec("qif", qif_bytes=self._qif, qif_name=getattr(self, "_qif_name", "QIF file"), stl_bytes=self._stl,
                         stl_metres_per_unit=scale or None, scope_id=self.scope.currentData(), up_axis=self.up_axis.currentText(),
                         alignment=self.alignment.currentText(),
                         nests_m=None if nests is None else tuple(map(tuple, nests[0])),
                         nest_normals=None if nests is None or nests[1] is None else tuple(map(tuple, nests[1])),
                         cluster_overrides=tuple(sorted(self._cluster_overrides.items())))

    def build_scene_clicked(self) -> None:
        spec = self.scene_spec()
        self._start(lambda progress: build_scene(spec), self._scene_built, "Building the scene ...")

    def _scene_built(self, scene: ReviewScene) -> None:
        self.scene = scene
        summary = scene.summary()
        self.scene_label.setText(f"{scene.label}: {summary['n_characteristics']} characteristics, {summary['n_targets']} targets "
                                 f"({summary['n_datum_targets']} datum targets), scene {summary['scene_hash'][:10]}")
        warnings = []
        if scene.placement_assumed:
            warnings.append("The part's placement in the cell was not supplied and is ASSUMED.")
        if scene.kind == "qif" and self._nests is None:
            warnings.append("The reference network is assumed (laid out by rule round the part), not the real cell's.")
        self.scene_warning.setText(" ".join(warnings))
        tables = scene_tables(scene)
        if not self._default_clusters:
            self._default_clusters = {r["id"]: r["cluster"] for r in tables["planned"]}
        self._fill_scene_tab(tables)
        self._refresh()

    def _fill_scene_tab(self, tables: Dict) -> None:
        planned = [[r["id"], r["name"], r["type"], f"{r['tolerance_half_um']:.0f}" if r["tolerance_half_um"] == r["tolerance_half_um"] else "-",
                    r["priced_as"], r["cluster"]] for r in tables["planned"]]
        _fill(self.planned_table, ["QIF id", "Characteristic", "Type", "Tolerance ± [µm]", "Priced as", "Cluster"], planned, editable_column=5)
        _fill(self.skipped_table, ["Characteristic", "Why it is not planned"], [[r["name"], r["reason"]] for r in tables["skipped"]])
        self.scene_notes.setPlainText("\n".join("- " + n for n in self.scene.notes))
        self.apply_clusters.setEnabled(self.scene.kind == "qif")

    def apply_cluster_edits(self) -> None:
        """Rebuild the scene with the edited cluster names. A name equal to the rule's own is no override."""
        overrides = {}
        for row in range(self.planned_table.rowCount()):
            qif_id = self.planned_table.item(row, 0).text()
            label = self.planned_table.item(row, 5).text().strip()
            if qif_id and label and label != self._default_clusters.get(qif_id):
                overrides[qif_id] = label
        self._cluster_overrides = overrides
        self.build_scene_clicked()

    # -- plans ---------------------------------------------------------------------------------------------
    def choose_plans(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Plan files", "", "Plan files (*.json)")
        for path in paths:
            self.add_plan_file(Path(path))

    def add_plan_file(self, path: Path) -> bool:
        try:
            self.plans.append(read_plan_file(Path(path).read_bytes()))
        except PlanFileError as error:
            self._error(f"{Path(path).name}: {error}")
            return False
        self._refresh()
        return True

    def remove_selected_plan(self) -> None:
        row = self.plan_list.currentRow()
        if 0 <= row < len(self.plans):
            del self.plans[row]
            self._refresh()

    # -- running -------------------------------------------------------------------------------------------
    def _start(self, fn: Callable, on_result: Callable, label: str) -> None:
        if self._busy():
            return
        self.progress.setValue(0)
        self.status.setText(label)
        task = BackgroundTask(fn, self)
        task.progress.connect(self._on_progress)
        task.finished.connect(on_result)
        task.failed.connect(self._on_failed)
        task.done.connect(self._on_done)
        self._task = task
        for button in (self.run_button, self.build_button, self.explain_button, self.apply_clusters):
            button.setEnabled(False)
        task.start()

    def _on_progress(self, fraction: float, text: str) -> None:
        self.progress.setValue(int(1000 * fraction))
        self.status.setText(text)

    def _on_failed(self, message: str) -> None:
        self.status.setText(message)
        self._error(message)

    def _on_done(self) -> None:
        self._task = None
        self.progress.setValue(self.progress.value())
        self._refresh()
        self.explain_button.setEnabled(self.run is not None)
        self.apply_clusters.setEnabled(self.scene is not None and self.scene.kind == "qif")

    def run_clicked(self) -> None:
        settings, role = self.current_settings(), self.current_role()
        if self.missing() or self.scene is None or settings is None or role is None:
            return
        plans, scene = self.current_plans(), self.scene
        name = self.name.toPlainText().strip() or None
        log_names, log_dir, cache = self.log_names.isChecked(), self._log_dir, self.cache
        objectives = self.counterpart_objectives()
        counterparts = None
        if objectives is not None:
            counterparts = CounterpartConfig(max(self.cp_target.currentIndex(), 0), tuple(objectives), self.cp_maxiter.value(),
                                             self.cp_popsize.value(), self.cp_seed.value())
        self._run_scene = scene
        self._start(lambda progress: run_review(scene, settings, plans, role, name, log_names, counterparts, cache, progress, log_dir),
                    self._review_done, "Building the scorer and the risk model ...")

    def _review_done(self, run: ReviewRun) -> None:
        self.run = run
        self._show_result(run)

    # -- results -------------------------------------------------------------------------------------------
    def _show_result(self, run: ReviewRun) -> None:
        comparison = run.comparison
        prov = comparison["provenance"]
        self.provenance.setText(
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
        self.warnings.setPlainText("\n".join(lines))
        headers, rows = comparison_table(comparison)
        _fill(self.comparison_table, headers, rows)
        headers, rows = characteristic_table(comparison)
        _fill(self.characteristics_table, headers, rows)
        self._draw_figures(run)
        self.explain_plan.clear()
        for i, review in enumerate(run.reviews):
            if review.feasible:
                self.explain_plan.addItem(f"#{i + 1} {review.plan['name']}", i)
        self.signoff_choice.clear()
        self.signoff_choice.addItem(NONE_ACCEPTABLE, None)
        for plan_hash, label in run.labels.items():
            self.signoff_choice.addItem(label, plan_hash)
        self.signoff_choice.setCurrentIndex(-1)
        self.signoff_status.setText(f"Logged {run.n_logged} records to {run.log_path}.")
        self.tabs.setCurrentIndex(0)

    def _draw_figures(self, run: ReviewRun) -> None:
        for figure in self._figures.values():
            plt.close(figure)
        scene = self._run_scene
        self._figures = {"plan_view": plan_view_figure(scene, run.reviews), "risk": risk_by_characteristic_figure(run.reviews)}
        for view, key in ((self.plan_view, "plan_view"), (self.risk_view, "risk")):
            buffer = BytesIO()
            self._figures[key].savefig(buffer, format="png", dpi=110, bbox_inches="tight")  # screen resolution; exports use 200 dpi / SVG
            view.set_png(buffer.getvalue())

    def _fill_explain_characteristics(self) -> None:
        self.explain_char.clear()
        index = self.explain_plan.currentData()
        if self.run is None or index is None:
            return
        self.explain_char.addItem("(the one with the most risk)", None)
        for c in self.run.reviews[index].characteristics:
            if c["measured"]:
                self.explain_char.addItem(c["name"], c["name"])

    def explain_clicked(self) -> None:
        run, index = self.run, self.explain_plan.currentData()
        if run is None or index is None:
            return
        scene, cache = self._run_scene, self.cache
        settings = ReviewSettings.from_dict(json.loads(run.settings_json))
        trials, characteristic = self.explain_trials.value(), self.explain_char.currentData()

        def work(progress):
            context = cache.get(scene, settings)
            return explain_plan(context, run.plans[index], run.reviews[index], characteristic, 500_000, trials, 0,
                                (lambda done, total: progress(done / total, f"Whole-chain Monte Carlo: trial {done} of {total}")) if trials else None
                                ).to_text()

        self._start(work, self.explain_text.setPlainText, "Working through the chain ...")

    def sign_off_clicked(self) -> None:
        if self.run is None:
            return
        if self.signoff_choice.currentIndex() < 0 or not self.signoff_reason.toPlainText().strip():
            self.signoff_status.setText("Choose a plan (or 'none of these') and give a reason.")
            return
        try:
            record = record_sign_off(self.run, self.signoff_choice.currentData(), self.signoff_reason.toPlainText(), self._log_dir)
        except (LogError, ValueError) as error:
            self.signoff_status.setText(str(error))
            return
        self.signoff_status.setText(f"Recorded (record {record['record_id'][:8]}) in {self.run.log_path}.")

    # -- export --------------------------------------------------------------------------------------------
    def _export_dialog(self, default: str, pattern: str, writer: Callable[[Path], None]) -> None:
        if self.run is None:
            self._error("Nothing to export yet: run a review first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export", default, pattern)
        if path:
            writer(Path(path))

    def export_json(self, path: Path) -> None:
        if self.run is None:
            raise ValueError("nothing to export: no review has been run")
        Path(path).write_text(self.run.bundle_json, encoding="utf-8")

    def export_figure(self, which: str, path: Path) -> None:
        if which not in self._figures:
            raise ValueError("nothing to export: no review has been run")
        suffix = Path(path).suffix.lstrip(".").lower()
        Path(path).write_bytes(figure_bytes(self._figures[which], suffix))

    def closeEvent(self, event) -> None:
        """Close the matplotlib figures this window drew (pyplot keeps every figure open until told otherwise)."""
        for figure in self._figures.values():
            plt.close(figure)
        self._figures = {}
        super().closeEvent(event)

    def _error(self, message: str) -> None:
        self.status.setText(message)
        if not self._quiet:
            QMessageBox.warning(self, "Plan review", message)
