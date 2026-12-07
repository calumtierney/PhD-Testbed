"""The QML plan-review window (`viz/qml/`), loaded headless (Qt Quick software renderer) and driven through the same backend the interface calls.

Three things are checked that a Python-only test cannot: the QML loads with **no warnings** (a binding error, a missing property or a type
error in any `.qml` file is a Qt message, and every test fails on one); the controls the rules are about (the instrument-model and role
combos, Run, the tables, the figure images) are in the scene with the state the rules require; and one real mouse click goes through
QML to Python. What a run computes is `tests/test_review_session.py`'s business.
"""
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, Qt, qInstallMessageHandler  # noqa: E402
from PySide6.QtQuick import QQuickItem  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from review.log import load_log  # noqa: E402
from viz.qml.__main__ import UI_DIR, create_engine  # noqa: E402
from viz.qml.backend import ReviewBackend  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "scenes" / "qif" / "SheetMetal_QIF_Results_6_samples.QIF"
QML_FILES = sorted(UI_DIR.glob("*.qml"))


@pytest.fixture
def messages():
    seen = []
    previous = qInstallMessageHandler(lambda mode, ctx, text: seen.append(text) if "propagateSizeHints" not in text else None)
    yield seen
    qInstallMessageHandler(previous)


@pytest.fixture
def ui(qapp, qtbot, tmp_path, messages):
    engine, backend = create_engine(log_dir=tmp_path / "logs")
    assert engine.rootObjects(), f"the QML did not load: {messages}"
    window = engine.rootObjects()[0]
    window.resize(1440, 1700)
    qapp.processEvents()
    yield window, backend, engine
    destroy(qapp, engine)
    assert not messages, f"QML/Qt messages during the test: {messages}"   # a binding error or type error in any .qml file lands here


def destroy(qapp, engine):
    """Delete the engine now (not at some later event loop), inside the test's message capture, so teardown noise is attributed to this test.
    The backend's matplotlib figures are closed first: pyplot keeps every figure open, and 20 of them make a later test warn."""
    for backend in engine.findChildren(ReviewBackend):
        backend.shutdown()
    engine.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def find(window, name):
    item = window.findChild(QObject, name)
    assert item is not None, f"no item with objectName {name!r}"
    return item


def idle(qtbot, backend, timeout=240000):
    qtbot.waitUntil(lambda: not backend.busy, timeout=timeout)


def build_factory(qtbot, backend):
    backend.buildScene()
    idle(qtbot, backend)
    assert backend.scene is not None


def choose(backend, tracker=0, role=1):
    backend.setValue("trackerIndex", tracker)
    backend.setValue("roleIndex", role)


def center(window, item):
    point = item.mapToScene(QPointF(item.width() / 2, item.height() / 2))
    return point.toPoint()


# -- the files ------------------------------------------------------------------------------------------------
def test_every_qml_file_is_listed_in_what_main_loads_or_is_a_component():
    names = {p.stem for p in QML_FILES}
    assert {"Main", "Theme", "Card", "DataTable", "SceneGroup", "SettingsGroup", "PlansGroup", "CounterpartsGroup", "RunGroup",
            "ComparisonPage", "CharacteristicsPage", "FigurePage", "ScenePage", "ExplainPage", "SignOffPage"} <= names
    assert (UI_DIR / "qmldir").read_text().strip() == "singleton Theme 1.0 Theme.qml"


def test_the_interface_loads_with_no_qt_warnings(ui):
    window, _, _ = ui
    assert window.property("title") == "LVM measurement-plan review"


# -- the rules ---------------------------------------------------------------------------------------------------
def test_no_default_instrument_model_or_role_and_run_waits_for_everything(ui, qtbot):
    window, backend, _ = ui
    assert find(window, "trackerCombo").property("currentIndex") == -1 and find(window, "roleCombo").property("currentIndex") == -1
    run = find(window, "runButton")
    assert not run.property("enabled") and not backend.state["canRun"]
    assert backend.state["missing"] == ["build a scene", "choose the instrument model", "choose your role", "add a plan"]
    assert backend.status.startswith("To run: build a scene")
    build_factory(qtbot, backend)
    backend.setValue("demo", True)
    assert not run.property("enabled")                       # a scene and a plan are not enough: the model has no default
    backend.setValue("trackerIndex", 0)
    assert not run.property("enabled") and backend.state["missing"] == ["choose your role"]
    backend.setValue("roleIndex", 1)
    assert run.property("enabled") and backend.status == "Ready."
    assert find(window, "trackerCombo").property("currentIndex") == 0                 # the control follows the state


def test_a_real_click_on_build_scene_goes_through_qml_to_python(ui, qtbot):
    window, backend, _ = ui
    button = find(window, "buildButton")
    assert button.property("enabled")
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center(window, button))
    idle(qtbot, backend)
    assert backend.scene is not None and "built-in factory cell" in find(window, "sceneSummary").property("text")


def test_settings_are_typed_and_unknown_ones_are_refused(ui):
    window, backend, _ = ui
    backend.setValue("floorUm", 2.5)
    assert backend.state["floorUm"] == 2.5
    backend.setValue("nonsense", 1)
    assert "unknown setting" in backend.error
    assert find(window, "errorDialog").property("visible") is True        # said in words, not swallowed
    backend.clearError()
    assert find(window, "errorDialog").property("visible") is False
    backend.setValue("trackerIndex", "not a number")
    assert "not a int" in backend.error or "is not a" in backend.error
    assert backend.state["trackerIndex"] == -1
    backend.clearError()


# -- a run ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def reviewed(ui, qtbot):
    window, backend, engine = ui
    build_factory(qtbot, backend)
    backend.setValue("demo", True)
    choose(backend)
    backend.runReview()
    idle(qtbot, backend)
    assert backend.run is not None
    return window, backend, engine


def test_a_review_fills_the_tables_the_figures_and_the_log(reviewed, qtbot, tmp_path):
    window, backend, _ = reviewed
    assert backend.comparison_model.rowCount() == 1 and backend.comparison_model.text(0, backend.comparison_model.columnCount() - 1) == "feasible"
    assert backend.characteristics_model.rowCount() >= 1
    assert "sensor noise only" in find(window, "provenanceLabel").property("text")
    assert "PLACEHOLDER" in find(window, "resultWarnings").property("text")
    # the table the user sees has the rows and columns of the model
    qtbot.waitUntil(lambda: find(window, "comparisonTable").findChild(QObject, "table").property("rows") == 1, timeout=10000)
    table = find(window, "comparisonTable").findChild(QObject, "table")
    assert table.property("columns") == backend.comparison_model.columnCount()
    # both figures loaded as pictures
    images = [i for i in window.findChildren(QQuickItem) if i.objectName() == "figureImage"]
    assert len(images) == 2
    qtbot.waitUntil(lambda: all(i.property("progress") == 1.0 and i.property("implicitWidth") > 0 for i in images), timeout=10000)   # loaded, non-empty
    assert backend.images.has("plan_view") and backend.images.has("risk")
    # logged
    assert [r["event"] for r in load_log(tmp_path / "logs")] == ["scene_loaded", "plan_reviewed", "comparison"]


def test_sign_off_needs_a_choice_and_a_reason_and_is_logged(reviewed, tmp_path):
    window, backend, _ = reviewed
    assert find(window, "signoffChoice").property("currentIndex") == -1                    # no plan is preselected
    backend.signOff(-1, "")
    assert "Choose a plan" in backend.texts["signoffStatus"]
    backend.signOff(1, "   ")
    assert "Choose a plan" in backend.texts["signoffStatus"]
    backend.signOff(1, "good enough for the demonstration")
    assert backend.texts["signoffStatus"].startswith("Recorded")
    assert load_log(tmp_path / "logs")[-1]["event"] == "sign_off"


def test_the_explainer_runs_and_fills_its_text(reviewed, qtbot):
    window, backend, _ = reviewed
    assert backend.lists["explainPlans"] and backend.lists["explainChars"][0] == "(the one with the most risk)"
    backend.explain(0, 0, 0)
    idle(qtbot, backend)
    assert len(find(window, "explainText").property("text")) > 200


def test_exports_write_the_json_and_both_figure_formats(reviewed, tmp_path):
    _, backend, _ = reviewed
    backend.exportJson(tmp_path / "c.json")
    json.loads((tmp_path / "c.json").read_text())
    backend.exportFigure("plan_view", tmp_path / "p.png")
    backend.exportFigure("risk", tmp_path / "r.svg")
    assert (tmp_path / "p.png").read_bytes()[:4] == b"\x89PNG" and b"<svg" in (tmp_path / "r.svg").read_bytes()[:400]
    backend.exportFigure("risk", tmp_path / "r.bmp")
    assert "Cannot export" in backend.error
    backend.clearError()


def test_counterparts_run_with_progress_and_add_plans(ui, qtbot):
    window, backend, _ = ui
    build_factory(qtbot, backend)
    backend.setValue("demo", True)
    choose(backend)
    backend.setValue("cpEnabled", True)
    for name in ("A0", "TUR", "risk"):
        backend.setObjective(name, False)
    assert backend.state["cpObjectives"] == ["A1"]
    backend.setValue("cpMaxiter", 3)
    backend.setValue("cpPopsize", 4)
    assert "differential-evolution searches" in find(window, "cpWarning").property("text")
    backend.setObjective("A1", False)
    assert not backend.state["canRun"] and "choose at least one objective" in backend.state["missing"]
    backend.setObjective("A1", True)
    backend.runReview()
    idle(qtbot, backend)
    assert len(backend.run.reviews) >= 2 and backend.comparison_model.rowCount() == len(backend.run.reviews)


# -- a real part -----------------------------------------------------------------------------------------------------
def test_a_qif_scene_takes_the_nests_and_the_clusters_and_the_table_edits_them(ui, qtbot, tmp_path):
    window, backend, _ = ui
    backend.setValue("source", "qif")
    assert not backend.state["canBuild"]
    backend.loadQif(SAMPLE)
    assert backend.state["canBuild"] and backend.texts["qifLabel"] == SAMPLE.name
    nests = tmp_path / "nests.csv"
    nests.write_text("x,y,z\n-2,4,1\n-2,-4,1\n3,5,2.5\n3,-5,2.5\n")
    backend.loadNests(nests.as_uri())                                         # the form QML's file dialog gives
    assert "4 nests" in backend.texts["nestsLabel"] and backend.state["hasNests"]
    backend.buildScene()
    idle(qtbot, backend)
    assert len(backend.scene.scenario.target_points_m) == backend.scene.n_part_targets + 4
    planned = backend.planned_model
    assert planned.rowCount() == 21 and planned.editableColumn == 5 and backend.skipped_model.rowCount() == 0
    kinds = [planned.text(r, 2) for r in range(21)]
    assert {planned.text(r, 4) for r in range(21)} >= {"round zone, two dimensions", "one direction (profile)"}
    assert "reference network is assumed" not in find(window, "sceneWarning").property("text")
    # edit two cells the way the table's text field does (setData on the edit role), then rebuild
    holes = [r for r in range(21) if kinds[r] == "Position"]
    for r in holes[:2]:
        assert planned.setData(planned.index(r, 5), "my holes", Qt.ItemDataRole.EditRole)
    assert not planned.setData(planned.index(0, 1), "renamed", Qt.ItemDataRole.EditRole)      # only the cluster column is editable
    backend.applyClusterEdits()
    idle(qtbot, backend)
    assert sum(backend.planned_model.text(r, 5) == "my holes" for r in range(21)) == 2
    assert "overridden for 2" in find(window, "sceneNotes").property("text")
    backend.clearNests()
    assert "placeholder" in backend.texts["nestsLabel"]


def test_bad_files_are_said_in_words_and_change_nothing(ui, tmp_path):
    window, backend, _ = ui
    backend.setValue("source", "qif")
    backend.loadQif(SAMPLE)
    bad = tmp_path / "bad.csv"
    bad.write_text("1,2,3\n4,five,6\n")
    backend.loadNests(bad)
    assert "line 2" in backend.error and not backend.state["hasNests"]
    assert find(window, "errorDialog").property("visible") is True
    backend.clearError()
    plan = tmp_path / "plan.json"
    plan.write_text("{not json")
    backend.addPlanFile(plan)
    assert plan.name in backend.error and backend.plans == []
    backend.clearError()
    notqif = tmp_path / "x.qif"
    notqif.write_text("<nope/>")
    backend.loadQif(notqif)
    assert "Cannot read x.qif" in backend.error and backend.texts["qifLabel"] == SAMPLE.name      # the good file is still the one in use
    backend.clearError()


def test_a_log_directory_inside_the_repository_disables_run_and_says_why(qapp, qtbot, messages):
    repo = Path(__file__).resolve().parent.parent
    engine, backend = create_engine(log_dir=repo / "results" / "logs")
    window = engine.rootObjects()[0]
    build_factory(qtbot, backend)
    backend.setValue("demo", True)
    choose(backend)
    assert not backend.state["canRun"] and any("log directory outside the repository" in m for m in backend.state["missing"])
    assert "inside the repository" in find(window, "logMessage").property("text")
    destroy(qapp, engine)
    assert not messages


# -- design time (Qt Design Studio / Qt Creator's QML preview: no Python) ---------------------------------------------
def test_without_a_python_backend_the_interface_loads_on_its_mock_with_no_warnings(qapp, qtbot, messages):
    """What Qt Design Studio does: load Main.qml with nothing registered. The pages must render on `MockBackend.qml`, not error."""
    from PySide6.QtCore import QUrl
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuickControls2 import QQuickStyle
    from viz.qml.__main__ import MAIN_QML
    if QQuickStyle.name() != "Basic":                                                     # the style the app sets (Qt allows it once)
        QQuickStyle.setStyle("Basic")
    engine = QQmlApplicationEngine()                                                      # no context property, no image provider
    engine.load(QUrl.fromLocalFile(str(MAIN_QML)))
    assert engine.rootObjects(), f"did not load on the mock: {messages}"
    window = engine.rootObjects()[0]
    qapp.processEvents()
    assert "Review the plans" == find(window, "runButton").property("text")
    assert not find(window, "runButton").property("enabled")                  # the mock says canRun: false
    assert find(window, "trackerCombo").property("currentIndex") == -1        # and still no default model
    assert "To run:" in find(window, "statusLabel").property("text")
    destroy(qapp, engine)
    assert not [m for m in messages if "image://figures" not in m], messages


# -- the worker thread and the garbage collector -----------------------------------------------------------------------
def test_the_cycle_collector_is_off_while_a_task_runs_and_back_on_after(qapp, qtbot):
    """An intermittent abort (Qt object finalised by the collector on the worker thread) is why: see `viz/qt/worker.py`."""
    import gc
    from viz.qt.worker import BackgroundTask
    was = gc.isenabled()
    gc.enable()
    seen = []
    task = BackgroundTask(lambda progress: seen.append(gc.isenabled()) or "done")
    results = []
    task.finished.connect(results.append)
    task.start()
    assert not gc.isenabled()                                  # off from the moment it starts
    qtbot.waitUntil(lambda: results == ["done"], timeout=10000)
    qtbot.waitUntil(lambda: gc.isenabled(), timeout=10000)     # back on once it has ended (on the main thread)
    assert seen == [False]
    if not was:
        gc.disable()


def test_a_collector_that_was_off_is_left_off(qapp, qtbot):
    import gc
    from viz.qt.worker import BackgroundTask
    was = gc.isenabled()
    gc.disable()
    task = BackgroundTask(lambda progress: "x")
    done = []
    task.done.connect(lambda: done.append(1))
    task.start()
    qtbot.waitUntil(lambda: bool(done), timeout=10000)
    assert not gc.isenabled()                                  # not switched on behind the caller's back
    if was:
        gc.enable()


def test_repeated_scene_builds_with_garbage_around_do_not_abort(ui, qtbot):
    """The shape of the failure: scene builds in the worker while cyclic Qt-holding garbage exists on the main thread."""
    window, backend, _ = ui
    backend.setValue("source", "qif")
    backend.loadQif(SAMPLE)
    for _ in range(6):
        junk = [QObject() for _ in range(50)]
        for a, b in zip(junk, junk[1:]):                       # cycles through Python attributes
            a.partner, b.partner = b, a
        del junk
        backend.buildScene()
        idle(qtbot, backend)
    assert backend.scene is not None


def test_shutting_the_backend_down_closes_its_figures(reviewed):
    import matplotlib.pyplot as plt
    _, backend, _ = reviewed
    assert len(backend._figures) == 2 and all(plt.fignum_exists(f.number) for f in backend._figures.values())
    figures = list(backend._figures.values())
    backend.shutdown()
    assert backend._figures == {} and not any(plt.fignum_exists(f.number) for f in figures)
