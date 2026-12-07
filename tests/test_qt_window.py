"""The Qt Widgets plan-review window, driven offscreen with pytest-qt (the Streamlit tab's AppTest gate, for Qt).

The window is a thin layer (`viz.review_session` decides what a run does and is tested without a display); these tests check the layer:
no run before the instrument model and role are chosen, a run fills every table and figure and is logged, a sign-off is logged, errors
are shown as words, and the cell inputs (reference nests, cluster names) reach the scene.
"""
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from review.log import load_log  # noqa: E402
from viz.qt.main_window import FACTORY, QIF, MainWindow  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "scenes" / "qif" / "SheetMetal_QIF_Results_6_samples.QIF"


@pytest.fixture
def window(qtbot, tmp_path):
    w = MainWindow(log_dir=tmp_path / "logs", quiet=True)
    qtbot.addWidget(w)
    w.show()
    return w


def wait_idle(qtbot, w, timeout=180000):
    qtbot.waitUntil(lambda: not w._busy(), timeout=timeout)


def build_factory(qtbot, w):
    w.build_button.click()
    wait_idle(qtbot, w)
    assert w.scene is not None


def choose(w, tracker="noise_only", role="metrologist"):
    w.tracker.setCurrentIndex(w.tracker.findData(tracker))
    w.role.setCurrentIndex(w.role.findText(role))


def test_nothing_runs_until_a_scene_a_model_a_role_and_a_plan_exist(qtbot, window):
    w = window
    assert not w.run_button.isEnabled() and "build a scene" in w.status.text()
    build_factory(qtbot, w)
    assert not w.run_button.isEnabled() and "choose the instrument model, choose your role, add a plan" in w.status.text()
    w.demo.setChecked(True)
    assert not w.run_button.isEnabled()                      # a plan alone is not enough: the model has no default
    w.tracker.setCurrentIndex(w.tracker.findData("noise_only"))
    assert not w.run_button.isEnabled() and "choose your role" in w.status.text()
    w.role.setCurrentIndex(w.role.findText("metrologist"))
    assert w.run_button.isEnabled() and w.status.text() == "Ready."
    assert w.tracker.currentIndex() != -1 and w.log_names.isChecked() is False


def test_a_review_fills_every_result_logs_and_can_be_signed_off_and_exported(qtbot, window, tmp_path):
    w = window
    build_factory(qtbot, w)
    w.demo.setChecked(True)
    choose(w)
    w.run_button.click()
    wait_idle(qtbot, w)
    assert w.run is not None and w.run.reviews[0].feasible
    # comparison, characteristics, and the instrument model printed above the result
    assert w.comparison_table.rowCount() == 1 and w.comparison_table.item(0, w.comparison_table.columnCount() - 1).text() == "feasible"
    assert w.characteristics_table.rowCount() >= 1 and w.characteristics_table.columnCount() >= 4
    assert "sensor noise only" in w.provenance.text() and "Instrument model" in w.provenance.text()
    assert "PLACEHOLDER" in w.warnings.toPlainText()          # the built-in cell's process statistics are placeholders, said every time
    # figures drawn on the main thread, one picture each
    assert w.plan_view.has_image() and w.risk_view.has_image() and set(w._figures) == {"plan_view", "risk"}
    # logged
    records = load_log(tmp_path / "logs")
    assert [r["event"] for r in records] == ["scene_loaded", "plan_reviewed", "comparison"] and records[0]["reviewer_role"] == "metrologist"
    # explain tab populated
    assert w.explain_plan.count() == 1 and w.explain_char.count() > 1
    # sign-off: needs a choice and a reason, then is logged
    w.sign_off_clicked()
    assert "give a reason" in w.signoff_status.text() or "Choose a plan" in w.signoff_status.text()
    w.signoff_choice.setCurrentIndex(1)
    w.signoff_reason.setPlainText("good enough for the demonstration")
    w.sign_off_clicked()
    assert w.signoff_status.text().startswith("Recorded")
    assert load_log(tmp_path / "logs")[-1]["event"] == "sign_off"
    # export
    w.export_json(tmp_path / "c.json")
    json.loads((tmp_path / "c.json").read_text())
    w.export_figure("plan_view", tmp_path / "p.png")
    w.export_figure("risk", tmp_path / "r.svg")
    assert (tmp_path / "p.png").read_bytes()[:4] == b"\x89PNG" and b"<svg" in (tmp_path / "r.svg").read_bytes()[:400]


def test_the_explainer_runs_off_the_interface_thread(qtbot, window):
    w = window
    build_factory(qtbot, w)
    w.demo.setChecked(True)
    choose(w)
    w.run_button.click()
    wait_idle(qtbot, w)
    w.explain_button.click()
    wait_idle(qtbot, w)
    assert "Link" in w.explain_text.toPlainText() or len(w.explain_text.toPlainText()) > 200


def test_algorithm_counterparts_run_with_progress_and_add_plans(qtbot, window):
    w = window
    build_factory(qtbot, w)
    w.demo.setChecked(True)
    choose(w)
    w.findChild(type(w.findChild(object, "counterparts")), "counterparts").setChecked(True)
    for name, check in w.cp_objectives.items():
        check.setChecked(name == "A1")
    w.cp_maxiter.setValue(3)
    w.cp_popsize.setValue(4)
    assert "differential-evolution searches" in w.cp_warning.text()
    w.run_button.click()
    wait_idle(qtbot, w)
    assert w.run is not None and len(w.run.reviews) >= 2 and w.comparison_table.rowCount() == len(w.run.reviews)


def test_a_qif_scene_takes_the_cells_nests_and_the_engineers_clusters(qtbot, window, tmp_path):
    w = window
    w.source.setCurrentIndex(w.source.findText(QIF))
    assert w.qif_button.isEnabled() and not w.marginal.isEnabled() and not w.build_button.isEnabled()
    w.load_qif(SAMPLE)
    assert w.build_button.isEnabled() and w.qif_label.text() == SAMPLE.name
    nests = tmp_path / "nests.csv"
    nests.write_text("x,y,z\n-2,4,1\n-2,-4,1\n3,5,2.5\n3,-5,2.5\n")
    w.load_nests(nests)
    assert "4 nests" in w.nests_label.text() and "assumed horizontal" in w.nests_label.text()
    w.build_scene_clicked()
    wait_idle(qtbot, w)
    assert len(w.scene.scenario.target_points_m) == w.scene.n_part_targets + 4
    assert w.planned_table.rowCount() == 21 and w.skipped_table.rowCount() == 0
    priced = {w.planned_table.item(r, 4).text() for r in range(21)}
    assert "round zone, two dimensions" in priced and "one direction (profile)" in priced
    assert "reference network is assumed" not in w.scene_warning.text()       # real nests were given
    # edit two clusters into one and rebuild
    hole_rows = [r for r in range(21) if w.planned_table.item(r, 2).text() == "Position"]
    for r in hole_rows[:2]:
        w.planned_table.item(r, 5).setText("my holes")
    w.apply_clusters.click()
    wait_idle(qtbot, w)
    clusters = {w.planned_table.item(r, 5).text() for r in range(21)}
    assert "my holes" in clusters
    assert sum(w.planned_table.item(r, 5).text() == "my holes" for r in range(21)) == 2
    assert any("overridden for 2" in n for n in w.scene.notes)
    # clearing the nests returns to the placeholder network
    w.clear_nests()
    assert "placeholder" in w.nests_label.text()


def test_a_bad_nest_file_or_a_bad_plan_is_said_in_words_and_changes_nothing(qtbot, window, tmp_path):
    w = window
    w.source.setCurrentIndex(w.source.findText(QIF))
    w.load_qif(SAMPLE)
    bad = tmp_path / "bad.csv"
    bad.write_text("1,2,3\n4,five,6\n")
    w.load_nests(bad)
    assert "line 2" in w.status.text() and w._nests is None
    plan = tmp_path / "plan.json"
    plan.write_text("{not json")
    assert w.add_plan_file(plan) is False and w.plans == [] and plan.name in w.status.text()
    notqif = tmp_path / "x.qif"
    notqif.write_text("<nope/>")
    w.load_qif(notqif)
    assert "Cannot read x.qif" in w.status.text()


def test_a_log_directory_inside_the_repository_disables_the_run_and_says_why(qtbot):
    repo = Path(__file__).resolve().parent.parent
    w = MainWindow(log_dir=repo / "results" / "logs", quiet=True)
    qtbot.addWidget(w)
    build_factory(qtbot, w)
    w.demo.setChecked(True)
    choose(w)
    assert not w.run_button.isEnabled() and "log directory outside the repository" in w.status.text()
    assert "inside the repository" in w.statusBar().currentMessage()


def test_the_window_has_no_default_instrument_model_or_role(qtbot, window):
    assert window.tracker.currentIndex() == -1 and window.role.currentIndex() == -1
    assert window.source.currentText() == FACTORY


def test_closing_the_window_closes_its_figures(qtbot, window):
    import matplotlib.pyplot as plt
    w = window
    build_factory(qtbot, w)
    w.demo.setChecked(True)
    choose(w)
    w.run_button.click()
    wait_idle(qtbot, w)
    figures = list(w._figures.values())
    assert len(figures) == 2 and all(plt.fignum_exists(f.number) for f in figures)
    w.close()
    assert not any(plt.fignum_exists(f.number) for f in figures)
