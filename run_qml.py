"""Launcher for tools that run a script file rather than a module (Qt Creator): the same as `python -m viz.qml`.

Run from the repository root with the virtual environment's interpreter (SETUP.md).
"""
from viz.qml.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
