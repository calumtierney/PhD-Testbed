"""`viz.review_session`: what a plan-review front end does, with no UI toolkit (so it is tested without a display)."""
import json
from pathlib import Path

import numpy as np
import pytest

from interchange.qif import read_qif
from review.demo import demo_plan
from review.log import LogError, load_log
from review.settings import ReviewSettings
from viz.review_session import (CounterpartConfig, ContextCache, SceneSpec, build_scene, characteristic_table, comparison_table,
                                missing_requirements, parse_nests_csv, record_sign_off, run_review, scene_tables)

SAMPLE = Path(__file__).resolve().parent.parent / "scenes" / "qif" / "SheetMetal_QIF_Results_6_samples.QIF"


# -- nests -------------------------------------------------------------------------------------------------
def test_nests_csv_reads_points_with_or_without_facing_directions_and_converts_units():
    points, normals = parse_nests_csv("x,y,z\n# a comment\n1000, 2000, 500\n\n-1000,2000,500\n0,-3000,1500\n", "mm")
    np.testing.assert_allclose(points, [[1, 2, 0.5], [-1, 2, 0.5], [0, -3, 1.5]])
    assert normals is None
    points, normals = parse_nests_csv("1,2,3,0,0,1\n4,5,6,1,0,0\n", "m")
    np.testing.assert_allclose(normals, [[0, 0, 1], [1, 0, 0]])
    points, _ = parse_nests_csv("5000000,0,0\n", "um")
    np.testing.assert_allclose(points, [[5.0, 0, 0]])


@pytest.mark.parametrize("text, message", [
    ("", "no nests"),
    ("1,2\n", "needs x, y, z"),
    ("1,2,3\n4,5,6,7,8,9\n", "some rows give facing"),
    ("1,2,3\n4,five,6\n", "line 2: not numbers"),
    ("1,2,3,4\n", "needs x, y, z"),
])
def test_a_bad_nest_file_is_an_error_naming_the_line_not_guessed_at(text, message):
    with pytest.raises(ValueError, match=message):
        parse_nests_csv(text)


def test_an_unknown_unit_is_refused():
    with pytest.raises(ValueError, match="unit"):
        parse_nests_csv("1,2,3\n", "furlong")


# -- scenes ------------------------------------------------------------------------------------------------
def test_a_qif_scene_with_nests_and_a_cluster_override_is_built_and_described():
    doc = read_qif(SAMPLE)
    first = next(iter(doc.characteristics.values()))
    nests = ((-2.0, 4.0, 1.0), (-2.0, -4.0, 1.0), (3.0, 5.0, 2.5), (3.0, -5.0, 2.5))
    scene = build_scene(SceneSpec("qif", qif_bytes=SAMPLE.read_bytes(), qif_name="sample", nests_m=nests, cluster_overrides=((first.id, "mine"),)))
    assert len(scene.scenario.target_points_m) == scene.n_part_targets + 4
    tables = scene_tables(scene)
    assert len(tables["planned"]) == 21 and not tables["skipped"]
    assert {r["priced_as"] for r in tables["planned"]} == {"one direction (profile)", "round zone, two dimensions"}
    assert any(r["cluster"] == "mine" for r in tables["planned"])
    assert {"id", "name", "type", "tolerance_half_um", "priced_as", "cluster"} <= set(tables["planned"][0])


def test_bad_scene_requests_are_errors_with_a_message():
    with pytest.raises(ValueError, match="no QIF file"):
        build_scene(SceneSpec("qif"))
    with pytest.raises(ValueError, match="source"):
        build_scene(SceneSpec("nowhere"))


# -- what must be chosen -------------------------------------------------------------------------------------
def test_nothing_runs_until_the_instrument_model_and_the_role_are_chosen_and_a_plan_exists():
    settings = ReviewSettings("noise_only")
    assert missing_requirements(None, None, []) == ["choose the instrument model", "choose your role", "add a plan"]
    assert missing_requirements(settings, None, [object()]) == ["choose your role"]
    assert missing_requirements(settings, "engineer", [object()]) == []
    assert missing_requirements(settings, "engineer", [object()], counterpart_objectives=[]) == ["choose at least one objective"]
    assert missing_requirements(settings, "engineer", [object()], scene_ready=False) == ["build a scene"]


# -- a run -----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def factory_run(tmp_path_factory):
    log_dir = tmp_path_factory.mktemp("logs")
    scene = build_scene(SceneSpec("factory"))
    messages = []
    run = run_review(scene, ReviewSettings("noise_only"), [demo_plan(scene)], "metrologist", None, False, cache=ContextCache(),
                     progress=lambda fraction, text: messages.append((fraction, text)), log_dir=log_dir)
    return scene, run, log_dir, messages


def test_a_run_reviews_compares_logs_and_reports_progress_to_one(factory_run):
    scene, run, log_dir, messages = factory_run
    assert [f for f, _ in messages] == sorted(f for f, _ in messages) and messages[-1][0] == 1.0
    assert len(run.reviews) == 1 and run.reviews[0].feasible and run.n_logged == 3
    records = load_log(log_dir)
    assert [r["event"] for r in records] == ["scene_loaded", "plan_reviewed", "comparison"]
    assert records[0]["reviewer_role"] == "metrologist"
    json.loads(run.bundle_json)
    assert run.labels and run.text


def test_the_tables_are_strings_ready_to_show(factory_run):
    _, run, _, _ = factory_run
    headers, rows = comparison_table(run.comparison)
    assert len(rows) == 1 and len(rows[0]) == len(headers) and rows[0][-1] == "feasible"
    headers, rows = characteristic_table(run.comparison)
    assert headers[:2] == ["Characteristic", "Tolerance ± [µm]"] and len(rows[0]) == len(headers) and len(rows) >= 1


def test_a_sign_off_is_logged_and_needs_a_reason(factory_run):
    _, run, log_dir, _ = factory_run
    plan_hash = next(iter(run.labels))
    with pytest.raises(ValueError, match="reason"):
        record_sign_off(run, plan_hash, "   ", log_dir)
    record = record_sign_off(run, plan_hash, "good enough for the demonstration", log_dir)
    assert record["event"] == "sign_off"
    assert load_log(log_dir)[-1]["event"] == "sign_off"


def test_a_log_directory_inside_the_repository_is_refused_before_anything_is_computed():
    scene = build_scene(SceneSpec("factory"))
    repo = Path(__file__).resolve().parent.parent
    messages = []
    with pytest.raises(LogError, match="inside the repository"):
        run_review(scene, ReviewSettings("noise_only"), [demo_plan(scene)], "engineer", None, False, progress=lambda f, t: messages.append(t),
                   log_dir=repo / "results" / "logs")
    assert messages == []


def test_the_context_is_built_once_per_scene_and_settings():
    scene = build_scene(SceneSpec("factory"))
    cache = ContextCache()
    a = cache.get(scene, ReviewSettings("noise_only"))
    assert cache.get(scene, ReviewSettings("noise_only")) is a
    assert cache.get(scene, ReviewSettings("noise_only", systematic_floor_um=2.0)) is not a


def test_counterparts_run_and_report_progress(tmp_path):
    scene = build_scene(SceneSpec("factory"))
    messages = []
    run = run_review(scene, ReviewSettings("noise_only"), [demo_plan(scene)], "engineer", None, False,
                     counterparts=CounterpartConfig(0, ("A1",), maxiter=3, popsize=4), progress=lambda f, t: messages.append((f, t)), log_dir=tmp_path)
    assert len(run.reviews) >= 2 and any("Searching algorithm plans" in t for _, t in messages)
    assert len(run.plans) == len(run.reviews)
