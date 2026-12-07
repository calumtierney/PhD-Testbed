# Opening the plan-review window in Qt Creator

**What this is, and what it is not.** The window (`viz/qt/`) is a Python program using Qt Widgets, with the interface built in code
(`viz/qt/main_window.py`). There is no `.ui` or `.qml` file. So:

* **Qt Creator** can open it as a Python project, run it, debug it and edit it. This guide is for that.
* **Qt Design Studio** cannot import it. Design Studio designs QML interfaces; it has nothing to read a Widgets window from. See
  "What Design Studio can do" at the end.

Menu names below follow recent Qt Creator releases and shift a little between versions; the settings named are the ones to look for.
This guide has not been run on a GKN or a Windows machine: if a step differs on yours, the step's intent is stated.

## Before Qt Creator: the Python side (once)

Do `SETUP.md` steps 1-7 (a virtual environment, `pip install -r requirements.txt`, `pip install -e .`), then:

```bash
pip install -e ".[qt]"
```

Check it runs outside Qt Creator first, from the repository root: `python -m viz.qt`. If that works, Qt Creator only has to be pointed at
the same interpreter and folder. If it does not, fix that first (`SETUP.md`, Part 3): Qt Creator's error messages are less direct.

## In Qt Creator

**1. Tell Qt Creator which Python to use.**
*Edit > Preferences > Python > Interpreters* (on macOS, *Qt Creator > Preferences*). Press **Add** and browse to the virtual
environment's interpreter: `.venv\Scripts\python.exe` on Windows (`.venv/bin/python` elsewhere), inside the repository folder. Give it a
name such as `lvm-testbed venv` and make it the default. It must be *this* interpreter, because PySide6 and the project's packages are installed
only in that environment.

**2. Open the project.**
*File > Open File or Project...* and choose **`lvm-testbed.pyproject`** in the repository root. (That file only lists which files
appear in the project tree; it changes nothing else.) If Qt Creator asks to configure a kit, choose a Python kit using the interpreter
from step 1.

**3. Set the run configuration.** Open **Projects** (left bar) > **Run**. Check each of these:

| Setting | Value |
|---|---|
| Interpreter | the `lvm-testbed venv` interpreter from step 1 |
| Script / main file | `run_qt.py` (in the repository root) |
| Working directory | the repository root (the folder containing `viz/` and `src/`) |
| Arguments | none |

`run_qt.py` is the same as `python -m viz.qt`. Qt Creator runs a *script file*, and `viz/qt/__main__.py` run as a script cannot find the
`viz` package; that is why the launcher exists.

**4. Optional: where the log goes.** In the same Run settings, under *Environment*, add `LVM_TESTBED_LOG_DIR` with a folder
**outside** the repository (for example `C:\Users\<you>\lvm-logs`). Without it the log goes to the user data directory
(`%LOCALAPPDATA%\lvm_testbed\review_logs` on Windows). A folder inside the repository is refused, and the window says so.

**5. Run.** Press **Run** (Ctrl+R). The window opens. First look: *Build scene* on the built-in cell, tick the demonstration plan,
choose the instrument model and your role, *Review the plans* (`SETUP.md`, "Run the desktop plan-review window").

**6. Debug (optional).** Qt Creator's *Debug* button uses its Python debugger support, which may ask for the `debugpy` package:
`pip install debugpy` in the same virtual environment. A review runs on a worker thread, so a breakpoint inside `src/review` is hit on
that thread, not the interface thread; set breakpoints in `viz/review_session.py` or `src/` and let the window continue.

**7. Run the tests from inside Qt Creator (optional).** Add a second run configuration (Projects > Run > *Add* > a Python script
configuration) with the script set to the interpreter's `pytest` module: Interpreter as above, Arguments `-m pytest tests/test_qt_window.py`
(leave the Script field to a small stub if the dialog insists on one). It is simpler to run `pytest tests/test_qt_window.py` in a terminal.

## Editing the window

The whole window is `viz/qt/main_window.py`; what it does, as opposed to how it looks, is `viz/review_session.py` (no Qt in it, tested
without a display). To change a label, a layout or a default, edit the widget code; to change what a run does, edit the session module
and its tests. Qt Designer and Design Studio cannot show this window, so there is no visual editing; the offscreen test
`tests/test_qt_window.py` and a screenshot are how it is checked.

## What Design Studio can do

**Update:** option 2 below has been built: the QML interface is `viz/qml/` (`docs/qml_ui.md`), launched by `run_qml.py` (use it as the script in step 3 to run the QML version from Qt Creator). Option 1 has not been done.

Design Studio can give the tool a designed look in two ways, and neither is "importing" the existing window:

1. **Re-skin the Widgets window with a Qt style sheet** (QSS). Colours, fonts, spacing and button shapes can be set from one text file
   applied in `viz/qt/__main__.py` (`app.setStyleSheet(...)`). No Design Studio is needed, and the layout is unchanged. This is the
   cheap route to something that looks designed.
2. **Rebuild the interface in QML** in Design Studio, with Python behind it. `viz/review_session.py` was written with no UI toolkit in it
   precisely so a second front end could reuse it: a QML front end would call the same `build_scene`, `run_review`, `comparison_table`
   and `record_sign_off`, exposed to QML from Python. That is a rewrite of `viz/qt/` (the tables, the required-choice rules, the worker
   thread and the figure pictures all move), not a conversion, and the offscreen tests would be rewritten for it.

Neither has been started. Which one is wanted depends on whether the aim is "looks right at GKN" (1) or a QML product (2).

## If something goes wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'PySide6'` | Run configuration uses another Python | Step 1 and the Interpreter row of step 3 |
| `No module named 'viz'` | Working directory is not the repository root, or the script is `__main__.py` | Step 3: working directory and `run_qt.py` |
| `No module named 'interchange'` (or `review`, `planning`) | `pip install -e .` was not run in that environment | `pip install -e .` with the venv active |
| Window opens and **Review the plans** is greyed | Something is still to be chosen | The line under the button says what |
| "log directory outside the repository" | Log folder is inside the repository | Step 4 |
