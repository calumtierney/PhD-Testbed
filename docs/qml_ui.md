# The QML interface (Qt Quick)

`python -m viz.qml` opens the plan review as a Qt Quick application. It does what the Widgets window (`viz/qt/`, `docs/plan_review.md`) and the
Streamlit tab do, with the interface written in QML so it can be opened and restyled in Qt Design Studio or Qt Creator. The Widgets window is kept;
the two share `viz/review_session.py` and neither imports the other. Install with `pip install -e ".[qt]"` (`SETUP.md`).

## Layout of the code

| | |
|---|---|
| `viz/qml/ui/*.qml` | the interface: `Main.qml` (window), one file per panel and page, `Theme.qml` (every colour, size and font), `MockBackend.qml` |
| `viz/qml/backend.py` | `ReviewBackend`: the one Python object QML reads and calls (below) |
| `viz/qml/models.py` | `TableModel` (headers and rows for `TableView`, one optionally editable column) and `FigureImageProvider` |
| `viz/qml/__main__.py` | `create_engine()` / `main()`; sets the **Basic** Qt Quick Controls style so the look comes from `Theme.qml`, not the platform |
| `viz/review_session.py` | what a run does and how results become tables (no UI toolkit); shared with the Widgets window |
| `viz/qt/worker.py` | `BackgroundTask`, the worker thread (no widget in it); shared |
| `run_qml.py` | `python -m viz.qml` for tools that run a script file (Qt Creator) |
| `tests/test_qml_window.py` | the interface loaded headless and driven through the backend |

QML contains **no behaviour**: it lays out controls and calls the backend. The rules (the instrument model and the reviewer's role have no
default and Run waits for them; a log directory inside the repository disables Run; a bad file is a message in words and changes nothing; no
Cancel, because a search cannot be interrupted part-way) are in Python, so QML cannot bypass them.

## What QML sees: the backend

| Property | Contents |
|---|---|
| `state` | the inputs (`trackerIndex`, `roleIndex`, `ruleIndex`, `floorUm`, `source`, `demo`, `cpEnabled` ...) and what is derived from them (`canRun`, `canBuild`, `canExplain`, `missing`, `sceneReady`, `hasRun` ...) |
| `texts` | provenance (rich text), result warnings, scene summary / warning / notes, explainer text, sign-off status, log message |
| `lists` | the plans, the QIF part scopes, the explainer's plans and characteristics, the sign-off choices |
| `constants` | the labels and keys for the combo boxes |
| `busy`, `progress`, `status`, `error` | the running task; `error` is a message in words (the window shows it in a dialog; `clearError()` dismisses) |
| `comparisonModel`, `characteristicsModel`, `plannedModel`, `skippedModel` | `TableModel`s for `TableView` |
| `figureRevision` | bumped when the figures are redrawn; `Image { source: "image://figures/plan_view?rev=" + figureRevision }` |

Slots: `setValue(key, value)` (typed; an unknown key or a wrong type is refused and said), `setObjective`, `loadQif`, `loadStl`, `loadNests`,
`clearNests`, `buildScene`, `applyClusterEdits`, `addPlanFiles`, `removePlan`, `runReview`, `selectExplainPlan`, `explain`, `signOff`, `exportJson`,
`exportFigure`, `clearError`. File dialogs are QML (`QtQuick.Dialogs`) and hand the chosen URL to a slot.

## Qt Design Studio and Qt Creator

Every component takes its data from a `backend` property that `Main.qml` passes down; none reads a global. `Main.qml` uses the Python object when
the app provides one (`pythonBackend`) and otherwise `MockBackend.qml`, which has the same properties and does nothing when called, so the pages
render with plausible state **without Python**.

* **Open the project:** `viz/qml/lvm-review.qmlproject` in Qt Design Studio or Qt Creator, or open `viz/qml/ui/Main.qml` directly. The restyle
  point is `Theme.qml`.
* **At design time** tables are empty (they are Python models) and the figures show their placeholder. Change values in `MockBackend.qml`
  (`canRun`, `missing`, `error` ...) to see other states.
* **Run it with Python** from Qt Creator exactly as in `docs/qt_creator.md`, with `run_qml.py` as the script.

**What has and has not been checked.** The QML loads headless with **no Qt warnings** on both the Python backend and the mock (a test fails on any
Qt message, which is where a binding or type error lands); a real mouse click goes through QML to Python; both figures load as pictures; the
tables show the model's rows and columns; the cluster column edits and rebuilds the scene; screenshots were looked at. **Not checked:** opening
it in Qt Design Studio itself (the `.qmlproject` format differs between releases and may need adjusting; opening `Main.qml` is the fallback), the
`QtQuick.Dialogs` file dialogs on a real desktop (the tests hand URLs straight to the slots), and any GKN or Windows machine.

## Differences from the Widgets window

Same features (scene from the built-in cell or a QIF with STL, reference nests CSV, editable clusters, settings, plans, counterparts, explainer,
sign-off, exports from the File menu). Differences: tables are `TableView` (a wide table scrolls sideways), exports are one File-menu entry per figure
(PNG or SVG by file name), and errors are a dialog. Figures are shown as pictures and exported from the figure as built, as in the Widgets window.

## Limits

* No Cancel (a differential-evolution search or a risk table cannot be interrupted).
* The first review of a QIF part with hole positions tabulates a risk surface (about 4 minutes on the sample); the progress bar shows it.
* Qt Quick needs a graphics stack: on Windows it uses the platform default; for a machine without one set `QT_QUICK_BACKEND=software` (the tests do).
* PySide6's licence and what may be redistributed with the tool are decided under the IP and publication protocol (`docs/plan_review.md`).
